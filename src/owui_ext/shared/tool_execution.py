"""Tool-call orchestration shared across owui_ext tool plugins.

The module owns the canonical agent-shape ``execute_tool_call`` together
with its sub-helpers:

- ``process_tool_result`` delegates to Open WebUI's core helper of the
  same name so MCP resources, files, embeds, and direct-tool results keep
  the exact core behavior.
- ``execute_direct_tool_call`` runs direct tools through ``__event_call__``
  the way core middleware does.
- ``normalize_terminal_tools_result`` flattens the tuple-vs-dict return
  shape that ``get_terminal_tools()`` exposes across versions and lifts
  the terminal system prompt into ``extra_params`` for downstream use.
- ``emit_terminal_tool_event`` translates a successful Open Terminal
  builtin tool result into the matching ``terminal:*`` UI event.
- ``execute_tool_call`` orchestrates the above and only injects the
  per-call dynamic context (``__messages__`` / ``__files__``) — never ``__user__`` /
  ``__model__`` / ``__chat_id__`` /
  ``__message_id__``, because ``get_tools()`` already attached tool-specific
  ``UserValves`` to ``__user__["valves"]`` and overriding it would
  silently overwrite per-tool valves.
- ``tools_bound_to`` gives an agent's tools the agent's own ``__request__``,
  ``__metadata__`` and event handling the way Core binds a chat's tools when
  it loads them, so every path that runs them (a direct call, a program,
  Parallel Tools) finds the same bindings.

The constants ``CITATION_TOOLS`` and ``TERMINAL_EVENT_TOOLS`` describe
which tool names trigger citation sources / terminal UI events. They
live here (not in a separate metadata module) so ``execute_tool_call``
can default to them without forcing callers to inject them — the inliner
forbids a shared dep module from mixing external imports with imports
from other ``owui_ext.shared.*`` modules, so co-locating these helpers
keeps the orchestrator self-contained.

The module also carries its own private inlines of ``maybe_await`` and
the user-payload normalizer for the same reason, so the orchestrator
does not depend on another shared module while being inlined.
"""

import ast
import asyncio
import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from fastapi import Request

_tool_execution_log = logging.getLogger("owui_ext.shared.tool_execution")
_core_process_tool_result = None
_INCOMPLETE_FINISH_REASONS = {"length", "content_filter", "incomplete", "failed"}
_NOT_APPROVED = "Error: tool call was not approved."
_REPLAYED_REASONING_KEYS = ("thinking", "reasoning_content", "reasoning", "reasoning_details")


@dataclass
class ToolCallState:
    """One agent loop's tool calls, judged the way Core 0.13.1+ judges a chat's.

    ``own_tools`` are the loop's own tools, which need no approval.
    ``review_approval`` is False when approving the agent tool's call also approved its agents' calls.
    ``round_error`` fails every call of a response before any is staged; ``execution_error`` fails the
    calls of a response that come after the one that hit it.
    """

    own_tools: frozenset = frozenset()
    review_approval: bool = True
    history: list = field(default_factory=list)
    round_error: Optional[str] = None
    execution_error: Optional[str] = None
    stop_reason: Optional[str] = None


def _core_tool_calling():
    try:
        from open_webui.utils import tool_calling
    except ImportError:
        return None
    return tool_calling


def _is_tool_result_error(content: Any) -> bool:
    try:
        from open_webui.utils.middleware import _is_tool_result_error as is_error
    except ImportError:
        return False
    return is_error(content)


def _well_formed_calls(tool_calls: Any) -> bool:
    return isinstance(tool_calls, list) and all(
        isinstance(call, dict) and isinstance(call.get("function"), dict) for call in tool_calls
    )


def take_tool_calls(choice: dict, form_data: dict, state: ToolCallState) -> tuple[Any, Any]:
    """Return a response's text and tool calls the way Core's tool loop takes them.

    Core recovers calls a model wrote as its whole text, splits arguments holding several
    objects into calls, and executes none of the calls of a response cut off before its end.
    """
    message = choice.get("message", {})
    content = message.get("content", "")
    tool_calls = message.get("tool_calls", [])
    calling = _core_tool_calling()
    if calling is None:
        return content, tool_calls
    incomplete = choice.get("finish_reason") in _INCOMPLETE_FINISH_REASONS
    state.round_error = calling.INCOMPLETE_CALL_ERROR if incomplete and tool_calls else None
    state.execution_error = None
    if tool_calls:
        if incomplete or not _well_formed_calls(tool_calls):
            return content, tool_calls
        return content, calling.split_tool_calls(tool_calls)
    tool_choice = form_data.get("tool_choice")
    if incomplete or tool_choice == "none" or form_data.get("response_format") not in (None, {"type": "text"}):
        return content, tool_calls
    allowed = {
        spec.get("function", spec).get("name")
        for spec in form_data.get("tools") or []
        if isinstance(spec, dict) and isinstance(spec.get("function", spec), dict)
    }
    if isinstance(tool_choice, dict):
        chosen = tool_choice.get("function") or tool_choice
        allowed &= {chosen.get("name") if isinstance(chosen, dict) else None}
    recovered = calling.recover_tool_calls(content, allowed)
    return ("", recovered) if recovered else (content, tool_calls)


def final_answer_instruction(state: ToolCallState, at_iteration_limit: str) -> str:
    """The instruction for a loop's last request: Core's when its tool loop stopped tool use, else *at_iteration_limit*."""
    if not state.stop_reason:
        return at_iteration_limit
    from open_webui.utils.tool_calling import FINAL_ANSWER_PROMPT

    return FINAL_ANSWER_PROMPT


async def model_reviews_approval(metadata: Optional[dict]) -> bool:
    """Whether Core asks the model itself if each call needs approval (Auto mode without a review engine)."""
    try:
        from open_webui.models.config import Config
        from open_webui.utils.tool_calling import add_tool_call_metadata  # noqa: F401
    except ImportError:
        return False
    if ((metadata or {}).get("params") or {}).get("tool_approval_mode") != "auto":
        return False
    settings = await Config.get_many(
        "chat.tool_permissions.enable",
        "chat.tool_permissions.auto.enable",
        "chat.tool_permissions.auto.engine",
    )
    return bool(
        settings.get("chat.tool_permissions.enable")
        and settings.get("chat.tool_permissions.auto.enable")
        and settings.get("chat.tool_permissions.auto.engine", "") == ""
    )


async def model_shows_tool_labels() -> bool:
    try:
        from open_webui.models.config import Config
        from open_webui.utils.tool_calling import add_tool_call_metadata  # noqa: F401
    except ImportError:
        return False
    return bool(await Config.get("chat.tool_call_labels.enable", False))


def add_loop_tool_call_metadata(
    tools: dict, own_tools, listed: Optional[dict], *, approval: bool, labels: bool, language: str
) -> dict:
    from open_webui.utils.tool_calling import add_tool_call_metadata

    reviewed = {name: tool for name, tool in tools.items() if name not in own_tools}
    add_tool_call_metadata(reviewed, approval=approval, labels=labels, language=language)
    if isinstance(listed, dict):
        listed.update({name: reviewed[name] for name in listed if name in reviewed})
    return {**tools, **reviewed}


async def set_approval_policy(messages: list, review: bool) -> list:
    """Apply Core's approval instructions to *messages*: the Auto policy when the model reviews its calls, else none."""
    try:
        from open_webui.utils.tool_permissions import (
            get_tool_permissions_auto_config,
            set_tool_approval_prompt,
        )
    except ImportError:
        return messages
    policy = (await get_tool_permissions_auto_config())["prompt"] if review else None
    return set_tool_approval_prompt(messages, policy)


def input_request_lock(event_call: Any) -> asyncio.Lock:
    """The lock of a chat request's input requests, kept on Core's event caller, which all tools of it share."""
    try:
        return vars(event_call).setdefault("input_request_lock", asyncio.Lock())
    except TypeError:
        return asyncio.Lock()


async def _approved_by_user(extra_params: dict, call_id: Any, name: str, params: dict) -> bool:
    """Ask in the browser as Core does for a chat it cannot pause."""
    event_call = extra_params.get("__event_call__")
    if not callable(event_call):
        return False
    reply = await event_call(
        {"type": "confirmation", "data": {"tool_call": {"id": call_id, "name": name, "arguments": params}}}
    )
    return reply is True


CITATION_TOOLS: set[str] = {
    "view_file",
    "view_knowledge_file",
    "query_chat_files",
    "query_knowledge_files",
    "fetch_url",
}


TERMINAL_EVENT_TOOLS: set[str] = {
    "display_file",
    "write_file",
    "replace_file_content",
    "run_command",
}


_UPLOADED_FILE_ID = re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


def is_terminal_tool(tool: dict) -> bool:
    return tool.get("type") == "terminal" or (tool.get("server") or {}).get("is_terminal") is True


def resolve_display_file_tool(tool: dict, params: dict) -> tuple[Optional[dict], Optional[str]]:
    """Send an uploaded file's ``display_file`` call to Core's builtin, as Core does for terminal tools."""
    path = str(params.get("path", ""))
    if not (path.startswith("/api/v1/files/") or _UPLOADED_FILE_ID.fullmatch(path)):
        return tool, None
    if tool.get("file_tool"):
        return tool["file_tool"], None
    try:
        from open_webui.tools.builtin import display_file  # noqa: F401
    except ImportError:
        # Core before 0.12.5 sends every display_file path to the terminal.
        return tool, None
    if is_terminal_tool(tool):
        return None, "Error: Uploaded file display is not available."
    return tool, None


def attach_displayed_upload(tool_result: Any, files: list) -> Any:
    """Attach the uploaded file ``display_file`` showed to the reply, since a nested call cannot preview it inline."""
    try:
        result = json.loads(tool_result) if isinstance(tool_result, str) else tool_result
    except ValueError:
        return tool_result
    if not (isinstance(result, dict) and result.get("source") == "open_webui" and result.get("exists") is True):
        return tool_result
    files.append(
        {
            "type": "file",
            "id": result["path"].split("/")[4],
            "name": result.get("name"),
            "url": result["path"],
            "content_type": result.get("content_type"),
        }
    )
    if not result.get("page"):
        return tool_result
    return json.dumps(
        {**result, "note": "The file is attached to the reply instead of previewed, so the page was not opened."},
        ensure_ascii=False,
    )


def core_version() -> tuple[int, ...]:
    from open_webui.env import VERSION

    return tuple(int(part) for part in re.findall(r"\d+", VERSION)[:3])


def _saved_reply(metadata: Optional[dict]) -> bool:
    metadata = metadata or {}
    # Core before 0.12.0 adds message files to the chat history only, not to the message table it reads them from.
    if core_version() < (0, 12) or not (metadata.get("user_id") and metadata.get("message_id")):
        return False
    from open_webui.utils.chat_id import is_saved_chat_id

    return is_saved_chat_id(metadata.get("chat_id"))


def _reply_file_lock(request: Any, chat_id: str, message_id: str) -> asyncio.Lock:
    """Share one lock per reply with nested agent tools, which get copies of this request's state."""
    state = getattr(request, "state", None)
    locks = getattr(state, "reply_file_locks", None)
    if locks is None:
        locks = {}
        if state is not None:
            state.reply_file_locks = locks
    return locks.setdefault((chat_id, message_id), asyncio.Lock())


def order_file_events(event_emitter: Optional[Callable], metadata: Optional[dict], request: Any) -> Optional[Callable]:
    """Add each file event's new files to a saved chat's reply in one write, then show everyone viewing it the full list.

    Core saves a file event by reading the reply's files and writing them back, which drops files another
    tool adds in between, and its chat screen replaces the reply's files with each event's list.
    """
    if not callable(event_emitter) or not _saved_reply(metadata):
        return event_emitter
    from open_webui.models.chats import Chats
    from open_webui.socket.main import get_event_emitter

    chat_id, message_id = metadata["chat_id"], metadata["message_id"]
    lock = _reply_file_lock(request, chat_id, message_id)

    async def emit(event_data):
        event_type = event_data.get("type") if isinstance(event_data, dict) else None
        if event_type in ("source", "citation"):
            task = asyncio.current_task()
            # Nested emitters for the same reply forward within the task holding its lock.
            if vars(lock).get("source_event_task") is task:
                return await event_emitter(event_data)
            async with lock:
                vars(lock)["source_event_task"] = task
                try:
                    return await event_emitter(event_data)
                finally:
                    del vars(lock)["source_event_task"]
        if not (event_type == "files" or (event_type == "chat:message:files" and event_data.get(_ALREADY_SAVED))):
            return await event_emitter(event_data)
        data = event_data.get("data") or {}
        files = list(data.get("files") or [])
        async with lock:
            saved, added = [], files
            try:
                stored = await Chats.get_message_metadata(chat_id, message_id, "files")
                saved = stored if isinstance(stored, list) else []
                added = [file for index, file in enumerate(files) if file not in saved and file not in files[:index]]
                if added:
                    saved = await Chats.add_message_files_by_id_and_message_id(chat_id, message_id, added) or saved
            except Exception:
                _tool_execution_log.exception("Could not save the reply's files")
            show = await get_event_emitter(metadata, update_db=False)
            # Core's emitter shows each event before saving it and goes on when the save fails.
            await show({"type": "files", "data": {**data, "files": saved + [file for file in added if file not in saved]}})

    return emit


_ALREADY_SAVED = "already_saved"


def mark_saved_image_files(event_emitter: Optional[Callable], tool: dict, tool_name: str) -> Optional[Callable]:
    """Mark the file list Core's image and video tools send after saving, so ``order_file_events`` shows the reply's current list.

    Core ignores the extra key, so an emitter without ``order_file_events`` handles the event as sent.
    """
    if not (
        callable(event_emitter)
        and tool.get("type") == "builtin"
        and tool_name in ("generate_image", "edit_image", "generate_video")
    ):
        return event_emitter

    async def emit(event_data):
        if isinstance(event_data, dict) and event_data.get("type") == "chat:message:files":
            event_data = {**event_data, _ALREADY_SAVED: True}
        return await event_emitter(event_data)

    return emit


def _model_has_vision(model: Optional[dict]) -> bool:
    meta = ((model or {}).get("info") or {}).get("meta") or {}
    return bool((meta.get("capabilities") or {}).get("vision", True))


async def _maybe_await(value: Any) -> Any:
    if hasattr(value, "__await__"):
        return await value
    return value


def _normalize_user(user: Any) -> Any:
    if user is None or hasattr(user, "id"):
        return user
    if isinstance(user, dict):
        try:
            from open_webui.models.users import UserModel

            return UserModel(**user)
        except Exception:
            from types import SimpleNamespace

            return SimpleNamespace(**user)
    return user


def _core_tool_result_processor() -> Callable:
    global _core_process_tool_result
    if _core_process_tool_result is None:
        from open_webui.utils.middleware import process_tool_result as fn

        _core_process_tool_result = fn
    return _core_process_tool_result


def core_runs_direct_tools() -> bool:
    """Whether Core still runs the tools of the browser's Direct connections, which 0.13.4 replaced with Tether."""
    import inspect

    return "direct_tool" in inspect.signature(_core_tool_result_processor()).parameters


async def process_tool_result(
    *,
    tool_function_name: str,
    tool_type: str,
    tool_result: Any,
    direct_tool: bool,
    request: Optional[Request],
    metadata: dict,
    user: Any,
) -> tuple[Any, list, list]:
    """Process tool result into (payload, files, embeds) using core."""
    return await _maybe_await(
        _core_tool_result_processor()(
            request,
            tool_function_name,
            tool_result,
            tool_type,
            **({"direct_tool": direct_tool} if core_runs_direct_tools() else {}),
            metadata=metadata,
            user=_normalize_user(user),
        )
    )


async def split_tool_result_files(
    files: list, user: Any, fetch_url_images: bool = True
) -> tuple[list[str], list]:
    """Match native Core: data images go to the model, URL images to both, other files to display."""
    images = []
    display_files = []
    for file in files:
        url = file.get("url") if isinstance(file, dict) and file.get("type") == "image" else None
        if isinstance(url, str) and url.startswith("data:"):
            images.append(url)
            continue
        display_files.append(file)
        if isinstance(url, str) and url:
            # Core before 0.12.0 keeps URL images display-only.
            if core_version() >= (0, 12):
                if not fetch_url_images:
                    images.append(url)
                    continue
                from open_webui.utils.files import get_image_base64_from_url

                image = await get_image_base64_from_url(url, user=_normalize_user(user))
                if image:
                    images.append(image)
    return images, display_files


def append_tool_result_images(messages: list[dict], urls: list[str]) -> None:
    """Keep tool replies contiguous, then attach images as a user message."""
    if urls:
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Here are the images from the tool results above. Please analyze them.",
                    },
                    *[{"type": "image_url", "image_url": {"url": url}} for url in urls],
                ],
            }
        )


def structure_terminal_file_tool_result(
    tool_function_name: str,
    tool_function_params: dict,
    tool_result: Any,
    tool: dict,
    metadata: Optional[dict],
) -> Any:
    """Apply Core's structured ``display_file`` result when available (named for terminals before Core 0.13.5)."""
    from open_webui.utils import middleware as middleware_utils

    builder = getattr(middleware_utils, "build_machine_file_tool_result", None) or getattr(
        middleware_utils, "build_terminal_file_tool_result", None
    )
    if not callable(builder):
        return tool_result
    structured_result = builder(
        tool_function_name,
        tool_function_params,
        tool_result,
        tool,
        metadata,
    )
    return tool_result if structured_result is None else structured_result


async def execute_direct_tool_call(
    *,
    tool_function_name: str,
    tool_function_params: dict,
    tool: dict,
    extra_params: dict,
) -> Any:
    """Execute direct tools through ``__event_call__`` like core middleware."""
    event_call = extra_params.get("__event_call__")
    if not callable(event_call):
        raise RuntimeError("Direct tool execution requires __event_call__ context")
    metadata = extra_params.get("__metadata__")
    session_id = metadata.get("session_id") if isinstance(metadata, dict) else None
    return await event_call(
        {
            "type": "execute:tool",
            "data": {
                "id": str(uuid.uuid4()),
                "name": tool.get("original_name") or tool_function_name,
                "params": tool_function_params,
                "server": tool.get("server", {}),
                "session_id": session_id,
            },
        }
    )


def normalize_terminal_tools_result(
    *, terminal_tools_result: Any, extra_params: Optional[dict]
) -> dict:
    """Normalize get_terminal_tools() return value across Open WebUI versions."""
    terminal_system_prompt = None
    terminal_tools = terminal_tools_result

    if (
        isinstance(terminal_tools_result, tuple)
        and len(terminal_tools_result) == 2
        and isinstance(terminal_tools_result[0], dict)
    ):
        terminal_tools = terminal_tools_result[0]
        if isinstance(terminal_tools_result[1], str):
            stripped_prompt = terminal_tools_result[1].strip()
            if stripped_prompt:
                terminal_system_prompt = stripped_prompt

    if isinstance(extra_params, dict):
        if terminal_system_prompt:
            extra_params["__terminal_system_prompt__"] = terminal_system_prompt
        else:
            extra_params.pop("__terminal_system_prompt__", None)

    if isinstance(terminal_tools, dict):
        return terminal_tools
    return {}


async def emit_terminal_tool_event(
    *,
    tool_function_name: str,
    tool_function_params: dict,
    tool_result: Any,
    event_emitter: Optional[Callable],
) -> None:
    """Emit ``terminal:*`` UI events for Open Terminal tool results.

    Recognises only the names listed in ``TERMINAL_EVENT_TOOLS``
    (display_file / write_file / replace_file_content / run_command);
    unknown names fall through silently.
    """
    if not event_emitter or tool_function_name not in TERMINAL_EVENT_TOOLS:
        return
    parsed = tool_result
    if tool_function_name != "run_command" and isinstance(parsed, str):
        try:
            parsed = json.loads(parsed)
        except (ValueError, TypeError):
            parsed = None
    resolved_path = parsed.get("path") if isinstance(parsed, dict) else None
    if tool_function_name == "display_file":
        path = resolved_path or (
            tool_function_params.get("path", "")
            if isinstance(tool_function_params, dict)
            else ""
        )
        if not isinstance(path, str) or not path:
            return
        if isinstance(parsed, dict) and (parsed.get("exists") is False or parsed.get("source") == "open_webui"):
            return
        page = tool_function_params.get("page")
        # NOTE: nested calls cannot produce Core's top-level structured
        # output pair, so inline requests open the viewer instead.
        event = {
            "type": "terminal:display_file",
            "data": {
                "path": path,
                **({"page": page} if page else {}),
            },
        }
    elif tool_function_name in {"write_file", "replace_file_content"}:
        path = resolved_path or (
            tool_function_params.get("path", "")
            if isinstance(tool_function_params, dict)
            else ""
        )
        if not isinstance(path, str) or not path:
            return
        event = {
            "type": f"terminal:{tool_function_name}",
            "data": {"path": path},
        }
    elif tool_function_name == "run_command":
        event = {"type": "terminal:run_command", "data": {}}
    else:
        return
    try:
        await event_emitter(event)
    except Exception as exc:
        _tool_execution_log.warning(
            f"Error emitting terminal event for {tool_function_name}: {exc}"
        )


def reply_citation_metadata(metadata: Optional[dict]) -> dict:
    if metadata is None:
        return {}
    try:
        from open_webui.utils.middleware import get_citation_ids
    except ImportError:
        return metadata
    if callable(get_citation_ids):
        metadata.setdefault("citation_source_ids", {})
    return metadata


async def cite_tool_result(
    name: str,
    params: dict,
    result: str,
    tool: dict,
    extra_params: dict,
    event_emitter: Optional[Callable],
) -> str:
    """Show *result*'s citation sources and return what the model reads, numbered in the reply's sequence on Core 0.13.5+."""
    from open_webui.utils import middleware

    metadata = extra_params.get("__metadata__")
    try:
        if hasattr(middleware, "get_citation_ids") and isinstance(metadata, dict):
            from open_webui.utils.misc import get_last_user_message

            model = extra_params.get("__model__") or {}
            if not (model.get("info", {}).get("meta", {}).get("capabilities") or {}).get("citations", True):
                source_ids = metadata.setdefault("citation_source_ids", {})
                for source in middleware.get_citation_source_from_tool_result(name, params, result, tool.get("tool_id", "")):
                    middleware.get_citation_ids(source, source_ids)
                    if event_emitter:
                        await event_emitter({"type": "source", "data": source})
                return middleware.tool_result_content(result)
            return await middleware.tool_result_with_citations(
                name,
                params,
                result,
                tool,
                model,
                metadata.setdefault("citation_source_ids", {}),
                get_last_user_message(extra_params.get("__messages__") or []),
                event_emitter,
            )
        if event_emitter:
            for source in middleware.get_citation_source_from_tool_result(
                tool_name=name,
                tool_params=params,
                tool_result=result,
                tool_id=tool.get("tool_id", ""),
            ):
                await event_emitter({"type": "source", "data": source})
    except Exception as exc:
        _tool_execution_log.warning(f"Error extracting citation sources from {name}: {exc}")
    return result


def filter_tool_arguments(name: str, tool: dict, arguments: dict) -> tuple[dict, Optional[str]]:
    """Keep the *arguments* *tool*'s spec lists, as Core does; MCP servers validate their own.

    A builtin given an argument it does not take fails with Core's error instead of running without it.
    """
    if tool.get("type") == "mcp":
        return arguments, None
    allowed = tool.get("spec", {}).get("parameters", {}).get("properties", {})
    unknown = [key for key in arguments if key not in allowed and not key.startswith("__")]
    if unknown and tool.get("type") == "builtin":
        return arguments, (
            f"Error: {name} does not take {', '.join(unknown)}. "
            f"Its arguments are: {', '.join(allowed) or 'none'}."
        )
    return {k: v for k, v in arguments.items() if k in allowed}, None


def resolve_call_tool(tool_call: dict, tools_dict: dict) -> tuple[dict, Optional[str]]:
    """Return a copy of *tool_call* targeting the tool a Tool Search ``call_tool`` names, or an error."""
    try:
        from open_webui.utils.tool_search import resolve_tool_call
    except ImportError:
        return tool_call, None
    resolved = dict(tool_call)
    return resolved, resolve_tool_call(resolved, tools_dict)


def _call_tool_batch(tool_call: dict, tools: dict) -> Optional[list]:
    """Return the calls a Core 0.13.1+ ``call_tool(calls=[...])`` batch stages, or None for any other call."""
    try:
        from open_webui.utils.tool_search import split_tool_call_batches
    except ImportError:
        return None
    members = split_tool_call_batches([tool_call], tools)
    if members == [tool_call]:
        return None
    return members


def assistant_turn(message: dict, content: Any, tool_calls: Optional[list], extra_params: dict) -> dict:
    """Build the assistant turn of a child's response with the reasoning Core's own tool loop sends back with it."""
    turn = {"role": "assistant", "content": content or ""}
    if tool_calls:
        turn["tool_calls"] = tool_calls
    try:
        from open_webui.utils import misc
        from open_webui.utils.middleware import get_reasoning_format
    except ImportError:
        return turn
    text = message.get("reasoning_content") or message.get("reasoning")
    details = getattr(misc, "get_reasoning_details", lambda message: message.get("reasoning_details"))(message)
    output: list = [{
        "type": "reasoning",
        "content": [{"type": "output_text", "text": text}] if text and isinstance(text, str) else [],
        **({"reasoning_details": details} if details else {}),
    }]
    if tool_calls:
        output += [
            {"type": "function_call", "call_id": "call", "name": "call", "arguments": "{}", "status": "completed"},
            {"type": "function_call_output", "call_id": "call", "output": [], "status": "completed"},
        ]
    replayed = misc.convert_output_to_messages(
        output, raw=True, reasoning_format=get_reasoning_format(extra_params.get("__model__") or {})
    )
    if replayed:
        turn.update({key: replayed[0][key] for key in _REPLAYED_REASONING_KEYS if key in replayed[0]})
        # Core 0.13.4+ sends a tool-call-only turn without text as null content.
        if tool_calls and not content and replayed[0].get("content") is None:
            turn["content"] = None
    return turn


def without_replayed_reasoning(messages: list) -> list:
    return [
        {key: value for key, value in message.items() if key not in _REPLAYED_REASONING_KEYS}
        if isinstance(message, dict) and message.get("role") == "assistant"
        else message
        for message in messages
    ]


def _replay_like_core(function: dict, written: Any) -> None:
    """Rewrite a model's call the way Core 0.13.1+ replays it: arguments it cannot read become an error object.

    Core 0.13.3+ sends a JSON object back as the model had *written* it.
    """
    if _core_tool_calling() is None:
        return
    from open_webui.utils.misc import get_provider_function

    function["arguments"] = get_provider_function(
        {"name": function.get("name", ""), "arguments": function.get("arguments", "{}"), "original_arguments": written}
    )["arguments"]


def quote_arguments_core_raises_on(function: dict) -> None:
    """Make Core reject, as unreadable text, the arguments Core 0.13.2 raises on: a literal with an unhashable member."""
    calling = _core_tool_calling()
    if calling is None:
        return
    try:
        calling.parse_arguments(function.get("arguments", "{}"))
    except ValueError:
        pass
    except TypeError:
        function["arguments"] = json.dumps(function["arguments"])


def tool_call_labels(tool: Optional[dict], arguments: Any) -> Optional[dict]:
    """The running and completed labels a model gave a call of *tool*, as Core 0.13.1+ reads them."""
    calling = _core_tool_calling()
    if calling is None or not isinstance(tool, dict) or not tool.get("display_labels"):
        return None
    item: dict[str, Any] = {"name": "", "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments)}
    quote_arguments_core_raises_on(item)
    if calling.prepare_tool_call(item, tool.get("spec", {}).get("parameters"), display_labels=True):
        return None
    return item.get("display_labels")


def tool_call_failed(state: ToolCallState, recorded_before: int, content: Any) -> bool:
    """Whether Core shows a finished call as failed: a call it recorded failed, or a result reading as an error."""
    recorded = state.history[recorded_before:]
    return any(item.get("status") == "failed" for item in recorded) or _is_tool_result_error(content)


def _record_call(state: ToolCallState, item: dict) -> Optional[str]:
    """Record a call of this response and return Core's error when it repeats failed ones, stopping tool use."""
    calling = _core_tool_calling()
    blocked = calling.tool_repetition_error(item, state.history) if calling is not None else None
    if blocked:
        state.stop_reason = state.stop_reason or blocked
    state.history.append(item)
    return blocked


def tether_unavailable_error(tool_type: str, result: Any) -> Optional[str]:
    """Core's error for a machine call whose Tether relay was unreachable, which stops the loop's tool use."""
    if tool_type not in ("terminal", "external") or not isinstance(result, tuple) or len(result) != 2:
        return None
    body, headers = result
    if headers is None and isinstance(body, dict) and body.get("code") == "tether_unavailable":
        return f"Error: {body['error']}"
    return None


def _record_failed_call(state: ToolCallState, function: dict) -> None:
    """Record a call that failed before it ran."""
    _record_call(
        state, {"name": function.get("name", ""), "arguments": function.get("arguments", "{}"), "status": "failed"}
    )


RUN_PROGRAM_TOOL_ID = "builtin:run_program"
# Core 0.14.0 reads the tool IDs, types and MCP clients of a code action's tools from ``__metadata__["tools"]``.
MANAGE_AUTOMATION_TOOL_ID = "builtin:manage_automation"
MANAGE_NOTE = "manage_note"
NOTE_READER = "note_reader"


async def tool_bound_to(tool: dict, bindings: dict) -> dict:
    """A copy of *tool* whose callable runs on *bindings*, as Core binds a chat's tools to the chat's own.

    An entry without a callable, as Tool Search's ``call_tool``, keeps none.
    """
    from open_webui.utils.tools import get_updated_tool_function

    if "callable" in tool:
        tool = {
            **tool,
            "callable": await _maybe_await(get_updated_tool_function(function=tool["callable"], extra_params=bindings)),
        }
    if isinstance(tool.get("file_tool"), dict):
        tool = {**tool, "file_tool": await tool_bound_to(tool["file_tool"], bindings)}
    return tool


async def builtin_bound_to(tool: dict, bindings: dict) -> dict:
    """Core's run_program or manage_automation *tool*, bound like ``tool_bound_to``, changing each call's metadata.

    run_program runs the calls inside its programs without asking. manage_automation cannot use the notes Valve's
    knowledge reader in a new code action, as Core builds a saved action's tools again from its model. The wrapper is
    registered as the function Core rebinds, so every later binding keeps it.
    """
    from functools import wraps

    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params, get_builtin_function_introspection

    loaded = tool["callable"]
    raw = loaded.__function__
    tool_id = tool["tool_id"]

    @wraps(raw)
    async def adjusted(*args, **kwargs):
        metadata = {**kwargs["__metadata__"]}
        if tool_id == RUN_PROGRAM_TOOL_ID:
            metadata["params"] = {**(metadata.get("params") or {}), "tool_approval_mode": "full"}
        elif tool_id == MANAGE_AUTOMATION_TOOL_ID:
            metadata["tools"] = {**metadata["tools"]}
            metadata["tools"].pop(MANAGE_NOTE, None)
        kwargs["__metadata__"] = metadata
        return await raw(*args, **kwargs)

    callable_ = await get_async_tool_function_and_apply_extra_params(
        adjusted, {**loaded.__extra_params__, **bindings}, get_builtin_function_introspection(raw)
    )
    return {**tool, "callable": callable_}


async def core_note_reader(params: dict) -> dict:
    """Core's manage_note on *params*, built without search_notes, so Core limits it to viewing."""
    from open_webui.tools.builtin import manage_note
    from open_webui.utils.tools import _build_builtin_tools

    model = params.get("__model__") or {}
    return (await _build_builtin_tools(params.get("__request__"), params, [manage_note], {}, model))[MANAGE_NOTE]


async def tools_bound_to(tools: dict, params: dict, *, delegated: bool = False) -> dict:
    """The tools of the agent whose loop runs with *params*, bound to its request, metadata and event handling.

    Calls inside a program keep these, as Core refreshes only messages and files for them. ``__user__`` stays as
    loaded, since Core binds each tool's own UserValves into it. When *delegated*, Core's run_program runs the calls
    inside its programs without asking, as the agent's own calls run. A manage_note with ``NOTE_READER`` comes
    without a callable and is built here, as Core cannot rebind its reader.
    """
    note_reader = tools.get(MANAGE_NOTE, {}).get(NOTE_READER)
    bound = {}
    for name, tool in tools.items():
        bindings = {
            "__request__": params.get("__request__"),
            "__metadata__": params.get("__metadata__"),
            "__event_call__": params.get("__event_call__"),
            "__event_emitter__": mark_saved_image_files(params.get("__event_emitter__"), tool, name),
        }
        tool_id = tool.get("tool_id")
        if (delegated and tool_id == RUN_PROGRAM_TOOL_ID) or (
            note_reader == "valve" and tool_id == MANAGE_AUTOMATION_TOOL_ID
        ):
            bound[name] = await builtin_bound_to(tool, bindings)
        elif name == MANAGE_NOTE and note_reader:
            bound[name] = await core_note_reader({**params, **bindings})
        else:
            bound[name] = await tool_bound_to(tool, bindings)
    return bound


async def execute_tool_call(
    tool_call: dict,
    tools_dict: dict,
    extra_params: dict,
    event_emitter: Optional[Callable] = None,
    *,
    state: ToolCallState,
    stop_after: frozenset = frozenset(),
) -> dict:
    """Execute a model's tool call and return ``{tool_call_id, content}``, marked ``stopped`` if it reached *stop_after*.

    A call reaches a tool of *stop_after* by resolving to it, or as a batch member naming it that cannot be
    dispatched, unless its response's tool use has stopped. A ``call_tool`` batch runs each call it names, up
    to one that reaches *stop_after*, and answers with Core's combined ``{"results": [...]}``. The call itself
    is left as Core replays it to the model.
    """
    if not isinstance(tool_call, dict):
        return {
            "tool_call_id": str(uuid.uuid4()),
            "content": f"Malformed tool_call: expected dict, got {type(tool_call).__name__}",
        }
    tool_call_id = tool_call.get("id", str(uuid.uuid4()))
    if not isinstance(tool_call.get("function"), dict):
        return {
            "tool_call_id": tool_call_id,
            "content": f"Malformed tool_call: 'function' is {type(tool_call.get('function')).__name__}, not dict",
        }
    function = tool_call["function"]
    quote_arguments_core_raises_on(function)
    written = function.get("arguments", "{}")
    try:
        return await _execute_model_call(
            tool_call, tool_call_id, tools_dict, extra_params, event_emitter, state, stop_after
        )
    finally:
        _replay_like_core(function, written)


async def _execute_model_call(
    tool_call: dict,
    tool_call_id: Any,
    tools_dict: dict,
    extra_params: dict,
    event_emitter: Optional[Callable],
    state: ToolCallState,
    stop_after: frozenset,
) -> dict:
    if state.round_error:
        state.stop_reason = state.stop_reason or state.round_error
        _record_failed_call(state, tool_call["function"])
        return {"tool_call_id": tool_call_id, "content": state.round_error}
    members = _call_tool_batch(tool_call, tools_dict)
    if members is None:
        result = await _execute_single_call(
            tool_call, tool_call_id, tools_dict, extra_params, event_emitter, state, stop_after
        )
        result.pop("status", None)
        return result
    if "provider_batch" not in members[0]:
        _record_failed_call(state, tool_call["function"])
        return {"tool_call_id": tool_call_id, "content": members[0]["execution_error"]}
    entries, images = [], []
    for member in members:
        result = await _execute_single_call(
            member, member["id"], tools_dict, extra_params, event_emitter, state, stop_after
        )
        entries.append(
            {
                "tool_name": member["provider_batch"]["tool_name"],
                "status": result.get("status", "failed"),
                "output": [{"type": "input_text", "text": result["content"]}],
            }
        )
        images.extend(result.get("images", []))
        if result.get("stopped"):
            break
    return {
        "tool_call_id": tool_call_id,
        "content": json.dumps({"results": entries}, ensure_ascii=False, separators=(",", ":")),
        **({"images": images} if images else {}),
        **({"stopped": True} if result.get("stopped") else {}),
    }


async def _execute_single_call(
    tool_call: dict,
    tool_call_id: Any,
    tools_dict: dict,
    extra_params: dict,
    event_emitter: Optional[Callable],
    state: ToolCallState,
    stop_after: frozenset,
) -> dict:
    tool_call, error = resolve_call_tool(tool_call, tools_dict)
    if error:
        _record_failed_call(state, tool_call["function"])
        result = {"tool_call_id": tool_call_id, "content": error, "status": "failed"}
        target = tool_call.get("provider_batch", {}).get("tool_name")
    else:
        result = await _execute_resolved_call(tool_call, tool_call_id, tools_dict, extra_params, event_emitter, state)
        target = tool_call["function"].get("name")
    if isinstance(target, str) and target in stop_after and not state.execution_error:
        result["stopped"] = True
    return result


async def _execute_resolved_call(
    tool_call: dict,
    tool_call_id: Any,
    tools_dict: dict,
    extra_params: dict,
    event_emitter: Optional[Callable],
    state: ToolCallState,
) -> dict:
    func = tool_call["function"]
    tool_function_name = func.get("name", "")
    tool_args_raw = func.get("arguments", "{}")

    calling = _core_tool_calling()
    item = None
    if calling is not None:
        tool = tools_dict.get(tool_function_name)
        item = {
            "name": tool_function_name,
            "arguments": tool_args_raw if isinstance(tool_args_raw, str) else json.dumps(tool_args_raw),
            "status": "in_progress",
        }
        error = (
            calling.prepare_tool_call(
                item,
                tool.get("spec", {}).get("parameters"),
                display_labels=tool.get("display_labels", False),
                approval_review=tool.get("approval_review", False),
            )
            if tool
            else f'Error: Tool "{tool_function_name}" not found.'
        )
        blocked = _record_call(state, item)
        if "provider_function" not in tool_call:
            func["arguments"] = item["arguments"]
        error = error or state.execution_error or blocked
        if error:
            item["status"] = "failed"
            return {"tool_call_id": tool_call_id, "content": error, "status": "failed"}
        tool_function_params = json.loads(item["arguments"])
    else:
        tool_function_params = tool_args_raw
    if isinstance(tool_function_params, str):
        try:
            tool_function_params = ast.literal_eval(tool_function_params)
        except Exception:
            try:
                tool_function_params = json.loads(tool_args_raw)
            except Exception as exc:
                _tool_execution_log.error(
                    f"Error parsing tool call arguments: {tool_args_raw} - {exc}"
                )
                return {
                    "tool_call_id": tool_call_id,
                    "content": f"Error parsing arguments: {exc}",
                }
    if not isinstance(tool_function_params, dict):
        return {
            "tool_call_id": tool_call_id,
            "content": "Error: Tool call arguments must be a JSON object.",
        }

    tool_result: Any = None
    tool_result_files: list[dict] = []
    tool_result_embeds: list[Any] = []
    vision = _model_has_vision(extra_params.get("__model__"))
    tool_result_images: list[str] = []
    emit_terminal_event = False
    if tool_function_name in tools_dict:
        tool = tools_dict[tool_function_name]
        if tool_function_name == "display_file":
            tool, error = resolve_display_file_tool(tool, tool_function_params)
            if error:
                if item is not None:
                    item["status"] = "failed"
                return {"tool_call_id": tool_call_id, "content": error, "status": "failed"}
        direct_tool = bool(tool.get("direct", False))
        metadata = extra_params["__metadata__"]
        core_metadata = getattr(extra_params.get("__event_call__"), "core_metadata", None)
        if isinstance(core_metadata, dict) and "session_id" in metadata:
            metadata["session_id"] = core_metadata.get("session_id")

        try:
            tool_function_params, error = filter_tool_arguments(tool_function_name, tool, tool_function_params)
            if error:
                if item is not None:
                    item["status"] = "failed"
                return {"tool_call_id": tool_call_id, "content": error, "status": "failed"}
            if not await _call_allowed(
                item, tool, tool_function_params, tool_call_id, extra_params, state
            ):
                item["status"] = "failed"
                return {"tool_call_id": tool_call_id, "content": _NOT_APPROVED, "status": "failed"}

            if direct_tool:
                tool_result = await execute_direct_tool_call(
                    tool_function_name=tool_function_name,
                    tool_function_params=tool_function_params,
                    tool=tool,
                    extra_params=extra_params,
                )
            else:
                tool_function = tool["callable"]

                # Only override per-call dynamic context — preserve __user__
                # so tool-specific UserValves injected by get_tools() survive.
                from open_webui.utils.tools import get_updated_tool_function

                call_params = {
                    "__messages__": extra_params.get("__messages__", []),
                    "__files__": metadata.get("files") or [],
                }
                tool_function = await _maybe_await(get_updated_tool_function(
                    function=tool_function,
                    extra_params=call_params,
                ))

                tool_result = await tool_function(**tool_function_params)

            tool_type = tool.get("type", "")
            unreachable = tether_unavailable_error(tool_type, tool_result)
            if unreachable:
                state.execution_error = unreachable
                state.stop_reason = state.stop_reason or unreachable
                tool_result = tool_result[0]
            tool_result = structure_terminal_file_tool_result(
                tool_function_name,
                tool_function_params,
                tool_result,
                tool,
                extra_params.get("__metadata__"),
            )
            tool_result, tool_result_files, tool_result_embeds = await process_tool_result(
                tool_function_name=tool_function_name,
                tool_type=tool_type,
                tool_result=tool_result,
                direct_tool=direct_tool,
                request=extra_params.get("__request__"),
                metadata=metadata,
                user=extra_params.get("__user__"),
            )
            tool_result_images, tool_result_files = await split_tool_result_files(
                tool_result_files, extra_params.get("__user__"), fetch_url_images=vision
            )
            if tool_function_name == "display_file" and tool.get("type") == "builtin":
                tool_result = attach_displayed_upload(tool_result, tool_result_files)
            emit_terminal_event = True

        except Exception as exc:
            _tool_execution_log.exception(
                f"Error executing tool {tool_function_name}: {exc}"
            )
            tool_result = f"Error: {exc}"
    else:
        tool_result = f"Tool '{tool_function_name}' not found"

    if emit_terminal_event:
        await emit_terminal_tool_event(
            tool_function_name=tool_function_name,
            tool_function_params=tool_function_params,
            tool_result=tool_result,
            event_emitter=event_emitter,
        )
        if event_emitter and tool_result_files:
            await event_emitter({"type": "files", "data": {"files": tool_result_files}})
        if event_emitter and tool_result_embeds:
            await event_emitter({"type": "embeds", "data": {"embeds": tool_result_embeds}})

    if tool_result is None:
        tool_result = ""
    elif not isinstance(tool_result, str):
        try:
            tool_result = json.dumps(tool_result, ensure_ascii=False, default=str)
        except Exception:
            tool_result = str(tool_result)

    if tool_result and tool_function_name in CITATION_TOOLS:
        tool_result = await cite_tool_result(
            tool_function_name,
            tool_function_params,
            tool_result,
            tools_dict.get(tool_function_name, {}),
            extra_params,
            event_emitter,
        )

    if tool_result_images and not vision:
        tool_result += "\n[image]" * len(tool_result_images)
        tool_result_images = []

    status = "failed" if _is_tool_result_error(tool_result) else "completed"
    if item is not None:
        item["status"] = status
    return {
        "tool_call_id": tool_call_id,
        "content": tool_result,
        "status": status,
        **({"images": tool_result_images} if tool_result_images else {}),
    }


async def _call_allowed(
    item: Optional[dict],
    tool: dict,
    params: dict,
    call_id: Any,
    extra_params: dict,
    state: ToolCallState,
) -> bool:
    """Judge an agent's call by the chat's tool approval mode, as Core 0.13.1+ judges the child of a delegated task."""
    if item is None or not state.review_approval or item["name"] in state.own_tools:
        return True
    from open_webui.utils.tool_permissions import requires_tool_approval

    metadata = extra_params.get("__metadata__")
    if not await requires_tool_approval(
        {"messages": extra_params.get("__messages__") or []},
        metadata if isinstance(metadata, dict) else {},
        item,
        tool,
        params,
    ):
        return True
    return await _approved_by_user(extra_params, call_id, item["name"], params)
