"""
title: Parallel Tools
author: skyzi000
version: 0.2.19
license: MIT
required_open_webui_version: 0.11.0
description: Execute multiple independent tool calls in parallel for faster results.

Open WebUI executes tool calls sequentially, which can be slow when multiple
independent tools need to run. This tool allows you to batch independent tool
calls and execute them concurrently using asyncio.gather.

Limitations:
- Requires a high-capability model (e.g., GPT-5.2, Claude Opus 4.6) to correctly
  invoke this tool. Smaller/mid-tier models may fail to pass the tool_calls
  parameter in the expected format.

Requirements:
- Must run in the Open WebUI server process: it does not load with the Tool Sandbox on
  (Admin Settings > Features > Tool Sandbox)
"""

# === GENERATED FILE - DO NOT EDIT ===
# Source: src/owui_ext/tools/parallel_tools.py
# Regenerate with: uv run python scripts/build_release.py --target parallel_tools
# Future imports: (none)
# See release.toml for target definitions.

import asyncio
import ast
import importlib.util
import json
import logging
from typing import Any, Callable, List, Optional
from fastapi import Request
from pydantic import BaseModel, Field

# --- inlined from src/owui_ext/shared/tool_execution.py (owui_ext.shared.tool_execution) ---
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

# --- inlined from src/owui_ext/shared/builtin_tools.py (owui_ext.shared.builtin_tools) ---
BUILTIN_TOOL_CATEGORIES: dict[str, set[str]] = {
    "time": {"get_current_timestamp", "calculate_timestamp"},
    "user_input": {"ask_user"},
    "web": {"search_web", "fetch_url"},
    "image": {"generate_image", "edit_image"},
    "video": {"generate_video"},
    "files": {
        "list_chat_files",
        "query_chat_files",
        "grep_chat_files",
        "view_file",
        "display_file",
    },
    "knowledge": {
        "list_knowledge",
        "list_knowledge_bases",
        "search_knowledge_bases",
        "query_knowledge_bases",
        "search_knowledge_files",
        "query_knowledge_files",
        "grep_knowledge_files",
        "kb_exec",
        "view_file",
        "view_knowledge_file",
        "display_file",
    },
    "chat": {"search_chats", "view_chat"},
    "users": {"search_users"},
    "memory": {
        "search_memories",
        "list_memory_paths",
        "read_memory_path",
        "list_memories",
        "update_memory",
        "add_memory",
        "replace_memory_content",
        "delete_memory",
    },
    "notes": {
        "search_notes",
        "view_note",
        "write_note",
        "replace_note_content",
        "manage_note",
    },
    "canvas": {"search_canvases", "manage_canvas"},
    "artifacts": {"search_artifacts", "manage_artifact"},
    "channels": {
        "search_channels",
        "search_channel_messages",
        "view_channel_thread",
        "view_channel_message",
    },
    "code_interpreter": {"execute_code"},
    "program": {"run_program"},
    "skills": {"view_skill", "read_skill_file", "grep_skill_files"},
    "skills_write": {"update_skill_files", "create_skill"},
    "tool_creation": {"create_tool", "manage_tool"},
    "models": {"manage_model"},
    "subagents": {"delegate_task", "timer", "send_message"},
    "todos": {"create_tasks", "update_task", "write_todos"},
    "tasks": {"search_tasks", "manage_task"},
    "automations": {
        "create_automation",
        "update_automation",
        "list_automations",
        "toggle_automation",
        "delete_automation",
        "manage_automation",
    },
    "calendar": {
        "search_calendar_events",
        "create_calendar_event",
        "update_calendar_event",
        "delete_calendar_event",
        "list_calendars",
        "manage_calendar_event",
    },
    "notifications": {"notify"},
}


NESTED_EXCLUDED_BUILTIN_IDS: frozenset[str] = frozenset({"builtin:render_visualization"})


VALVE_TO_CATEGORY: dict[str, str] = {
    "ENABLE_TIME_TOOLS": "time",
    "ENABLE_WEB_TOOLS": "web",
    "ENABLE_IMAGE_TOOLS": "image",
    "ENABLE_VIDEO_TOOLS": "video",
    "ENABLE_FILE_TOOLS": "files",
    "ENABLE_KNOWLEDGE_TOOLS": "knowledge",
    "ENABLE_CHAT_TOOLS": "chat",
    "ENABLE_USERS_TOOLS": "users",
    "ENABLE_MEMORY_TOOLS": "memory",
    "ENABLE_NOTES_TOOLS": "notes",
    "ENABLE_CANVAS_TOOLS": "canvas",
    "ENABLE_ARTIFACT_TOOLS": "artifacts",
    "ENABLE_CHANNELS_TOOLS": "channels",
    "ENABLE_CODE_INTERPRETER_TOOLS": "code_interpreter",
    "ENABLE_PROGRAM_TOOLS": "program",
    "ENABLE_SKILLS_TOOLS": "skills",
    "ENABLE_SKILLS_WRITE_TOOLS": "skills_write",
    "ENABLE_TOOL_CREATION_TOOLS": "tool_creation",
    "ENABLE_MODEL_TOOLS": "models",
    "ENABLE_SUBAGENT_TOOLS": "subagents",
    "ENABLE_TODO_TOOLS": "todos",
    "ENABLE_FOLDER_TASK_TOOLS": "tasks",
    "ENABLE_AUTOMATION_TOOLS": "automations",
    "ENABLE_CALENDAR_TOOLS": "calendar",
    "ENABLE_NOTIFICATION_TOOLS": "notifications",
}

log = logging.getLogger(__name__)


class ToolCallItem(BaseModel):
    """A single tool call specification."""

    name: str = Field(description="Tool function name to call")
    args: dict = Field(default_factory=dict, description="Arguments to pass to the tool")


# ============================================================================
# Helper functions (outside class - AI cannot invoke these)
# ============================================================================


def is_machine_ref(value: Any) -> bool:
    """A ``machine:`` (or former ``terminal:``) tool or skill ID, as Core 0.13.5 reads them."""
    return isinstance(value, str) and value.startswith(("machine:", "terminal:"))


def same_tool_id(saved_id: Any, tool_id: Any) -> bool:
    """Whether *saved_id* names *tool_id*: the same ID, or the ``machine:`` and former ``terminal:`` IDs of one machine."""
    return saved_id == tool_id or (
        is_machine_ref(saved_id)
        and is_machine_ref(tool_id)
        and saved_id.split(":", 1)[1] == tool_id.split(":", 1)[1]
    )


def select_caller_tools(
    caller_tools: dict, mcp_clients: dict, valves: Any, excluded_ids: set, available_ids: set
) -> dict:
    """Return the caller's tools that Parallel Tools may run, under the names the caller offered them."""
    # Core's MCP entries carry their client instead of a tool ID.
    mcp_tool_ids = {
        id(client): f"server:mcp:{server_id}" for server_id, client in (mcp_clients or {}).items()
    }
    disabled_builtins: set = set()
    # Core before 0.12.0 keeps a single browser event callback and no call
    # timeout, so concurrent ask_user prompts can wait forever.
    if core_version() < (0, 12):
        disabled_builtins.update(BUILTIN_TOOL_CATEGORIES["user_input"])
    for valve_field, category in VALVE_TO_CATEGORY.items():
        if not getattr(valves, valve_field, True):
            disabled_builtins.update(BUILTIN_TOOL_CATEGORIES.get(category, set()))

    selected = {}
    for name, tool in caller_tools.items():
        if not isinstance(tool, dict):
            continue
        if is_terminal_tool(tool) and not valves.ENABLE_TERMINAL_TOOLS:
            tool = tool.get("file_tool") if name == "display_file" else None
            if not isinstance(tool, dict):
                continue
        tool_id = tool.get("tool_id") or mcp_tool_ids.get(id(tool.get("client")), "")
        if (
            any(same_tool_id(excluded_id, tool_id) for excluded_id in excluded_ids)
            or tool_id in NESTED_EXCLUDED_BUILTIN_IDS
        ):
            continue
        if tool.get("type") == "builtin":
            if name in disabled_builtins:
                continue
        elif (
            available_ids
            and not tool.get("direct")
            and not is_terminal_tool(tool)
            and tool_id not in available_ids
        ):
            continue
        selected[name] = tool
    return selected


def prepare_caller_arguments(tool_name: str, tool_args: Any, tool: dict) -> tuple[Any, Optional[str]]:
    """Normalize a call's arguments as Core 0.13.1+ does before it runs the caller's tool.

    Core also removes the arguments it added to the caller's tools for its own labels and approvals.
    """
    try:
        from open_webui.utils.tool_calling import prepare_tool_call
    except ImportError:
        return tool_args, None
    call = {"name": tool_name, "arguments": tool_args if isinstance(tool_args, str) else json.dumps(tool_args)}
    quote_arguments_core_raises_on(call)
    error = prepare_tool_call(
        call,
        tool.get("spec", {}).get("parameters"),
        display_labels=tool.get("display_labels", False),
        approval_review=tool.get("approval_review", False),
    )
    return (None, error) if error else (json.loads(call["arguments"]), None)


def expand_call_tool_batches(calls: list[dict], tools_dict: dict) -> list[dict]:
    """Split each Core 0.13.1+ ``call_tool(calls=[...])`` batch into one ``call_tool`` call per tool it names."""
    try:
        from open_webui.utils.tool_search import split_tool_call_batches
    except ImportError:
        return calls
    expanded = []
    for call in calls:
        if call.get("name") not in ("call_tool", "functions.call_tool"):
            expanded.append(call)
            continue
        arguments = call.get("arguments")
        members = split_tool_call_batches(
            [
                {
                    "id": "call_tool",
                    "function": {
                        "name": "call_tool",
                        "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
                    },
                }
            ],
            tools_dict,
        )
        for member in members:
            if member.get("execution_error"):
                expanded.append({"name": "call_tool", "error": member["execution_error"]})
            elif "provider_batch" in member:
                expanded.append({"name": "call_tool", "arguments": json.loads(member["function"]["arguments"])})
            else:
                expanded.append(call)
    return expanded


def call_bindings(extra_params: dict, tool: dict, tool_name: str) -> dict:
    """What a call through Parallel Tools passes on its own.

    Core binds a chat's tools to the chat's request and metadata when it loads them, and a
    call adds only the messages and files; Parallel Tools also adds the emitter it orders
    file events by, and the caller's event caller.
    """
    return {
        "__messages__": extra_params.get("__messages__", []),
        "__files__": extra_params.get("__files__", []),
        "__event_emitter__": mark_saved_image_files(extra_params.get("__event_emitter__"), tool, tool_name),
        "__event_call__": extra_params.get("__event_call__"),
    }


async def program_tools(selected_metadata: dict, extra_params: dict) -> dict:
    """The selected tools for a program, bound to the event handling of the call through Parallel Tools.

    Core refreshes only messages and files for the calls inside a program, so each tool keeps the request, metadata
    and UserValves it was loaded with; manage_automation gets the selected catalog.
    """
    tools = {}
    for name, tool in selected_metadata["tools"].items():
        bindings = {
            "__event_emitter__": mark_saved_image_files(extra_params.get("__event_emitter__"), tool, name),
            "__event_call__": extra_params.get("__event_call__"),
        }
        if tool.get("tool_id") == MANAGE_AUTOMATION_TOOL_ID:
            bindings["__metadata__"] = selected_metadata
        tools[name] = await tool_bound_to(tool, bindings)
    return tools


async def execute_single_tool(
    tool_name: str,
    tool_args: dict,
    tools_dict: dict,
    extra_params: dict,
    event_emitter: Optional[Callable] = None,
) -> dict:
    """Execute a single tool and return the result.

    Args:
        tool_name: Name of the tool to execute
        tool_args: Arguments to pass to the tool
        tools_dict: Dict of available tools {name: {callable, spec, ...}}
        extra_params: Extra parameters to pass to tool functions
        event_emitter: Optional event emitter for status updates

    Returns:
        Dict with tool_name and result (any JSON-serializable value)
    """
    # Strip "functions." prefix if present (OpenAI models sometimes add this)
    if tool_name.startswith("functions."):
        tool_name = tool_name[len("functions.") :]

    arguments = tool_args if isinstance(tool_args, str) else json.dumps(tool_args)
    resolved, error = resolve_call_tool({"function": {"name": tool_name, "arguments": arguments}}, tools_dict)
    if error:
        return {"tool_name": tool_name, "result": error}
    if "provider_function" in resolved:
        tool_name = resolved["function"]["name"]
        tool_args = json.loads(resolved["function"]["arguments"])

    if tool_name not in tools_dict:
        return {
            "tool_name": tool_name,
            "result": f"Error: Tool '{tool_name}' not found. Check the tool name.",
        }

    tool = tools_dict[tool_name]
    tool_args, error = prepare_caller_arguments(tool_name, tool_args, tool)
    if error:
        return {"tool_name": tool_name, "result": error}
    if tool_name == "display_file":
        tool, error = resolve_display_file_tool(tool, tool_args)
        if error:
            return {"tool_name": tool_name, "result": error}

    try:
        filtered_args, error = filter_tool_arguments(tool_name, tool, tool_args)
        if error:
            return {"tool_name": tool_name, "result": error}
        direct_tool = bool(tool.get("direct", False))
        tool_result_files: list[dict] = []
        tool_result_embeds: list[Any] = []

        if direct_tool:
            result = await execute_direct_tool_call(
                tool_function_name=tool_name,
                tool_function_params=filtered_args,
                tool=tool,
                extra_params=extra_params,
            )
        else:
            tool_function = tool["callable"]

            # Update function with current messages/files context
            from open_webui.utils.tools import get_updated_tool_function

            params = call_bindings(extra_params, tool, tool_name)
            if tool.get("tool_id") in (RUN_PROGRAM_TOOL_ID, MANAGE_AUTOMATION_TOOL_ID):
                selected_metadata = {**extra_params["__metadata__"], "tools": tools_dict}
                params["__metadata__"] = (
                    {**selected_metadata, "tools": await program_tools(selected_metadata, extra_params)}
                    if tool.get("tool_id") == RUN_PROGRAM_TOOL_ID
                    else selected_metadata
                )
            tool_function = await get_updated_tool_function(function=tool_function, extra_params=params)

            result = await tool_function(**filtered_args)

        # Handle OpenAPI/external/direct tool results that return (data, headers)
        tool_type = tool.get("type", "")
        result = structure_terminal_file_tool_result(
            tool_name,
            filtered_args,
            result,
            tool,
            extra_params.get("__metadata__"),
        )
        result, tool_result_files, tool_result_embeds = await process_tool_result(
            tool_function_name=tool_name,
            tool_type=tool_type,
            tool_result=result,
            direct_tool=direct_tool,
            request=extra_params.get("__request__"),
            metadata=extra_params["__metadata__"],
            user=extra_params.get("__user__"),
        )
        tool_result_images = []
        if tool_result_files:
            from open_webui.utils import middleware

            # Only Parallel needs Core to extract images from its return container.
            if callable(getattr(middleware, "extract_base64_images", None)):
                tool_result_images, tool_result_files = await split_tool_result_files(
                    tool_result_files, extra_params.get("__user__")
                )
        if tool_name == "display_file" and tool.get("type") == "builtin":
            result = attach_displayed_upload(result, tool_result_files)

        # Emit terminal:* events for display/refresh behavior in UI
        await emit_terminal_tool_event(
            tool_function_name=tool_name,
            tool_function_params=filtered_args,
            tool_result=result,
            event_emitter=event_emitter,
        )
        # Try to parse JSON string results to avoid double-encoding
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except json.JSONDecodeError:
                pass  # Keep as string if not valid JSON

        citation_context = None
        # Extract and emit citation sources for tools that generate them
        if result and tool_name in CITATION_TOOLS:
            # For citation extraction, we need a string representation
            result_str = (
                result
                if isinstance(result, str)
                else json.dumps(result, ensure_ascii=False, default=str)
            )
            metadata = extra_params.get("__metadata__") or {}
            model_id = metadata.get("model_id")
            chat_model = metadata.get("model") or {}
            if chat_model.get("id") != model_id:
                state = getattr(getattr(extra_params.get("__request__"), "app", None), "state", None)
                chat_model = getattr(state, "MODELS", {}).get(model_id) or {}
            cited = await cite_tool_result(
                tool_name,
                filtered_args,
                result_str,
                tools_dict.get(tool_name, {}),
                {**extra_params, "__model__": chat_model},
                event_emitter,
            )
            prefix = f"{result_str}\n\n"
            if cited.startswith(prefix):
                citation_context = cited[len(prefix):]
            elif cited != result_str:
                # Core 0.14.0 writes [N#P] markers into a file tool's result JSON.
                try:
                    rewritten, end = json.JSONDecoder().raw_decode(cited)
                except ValueError:
                    rewritten, end = None, 0
                if isinstance(rewritten, (dict, list)) and (
                    end == len(cited) or cited.startswith("\n\n", end)
                ):
                    result = rewritten
                    if end < len(cited):
                        citation_context = cited[end + 2:]

        return {
            "tool_name": tool_name,
            "result": result,
            **({"citation_context": citation_context} if citation_context is not None else {}),
            **({"images": tool_result_images} if tool_result_images else {}),
            **({"files": tool_result_files} if tool_result_files else {}),
            **({"embeds": tool_result_embeds} if tool_result_embeds else {}),
        }

    except Exception as e:
        log.exception(f"Error executing tool {tool_name}: {e}")
        return {
            "tool_name": tool_name,
            "result": f"Error: {e}",
        }


# ============================================================================
# Tools class
# ============================================================================


class Tools:
    """Parallel tool execution for independent operations."""

    class Valves(BaseModel):
        AVAILABLE_TOOL_IDS: str = Field(
            default="",
            description=(
                "[Advanced] Comma-separated list of regular or MCP tool IDs to allow for parallel execution, "
                "among the tools the current chat offers; it never adds others. "
                "Leave empty (recommended) to allow every regular and MCP tool the chat offers. "
                "Tool server IDs require their full prefix (e.g., 'server:mcp:context7' or 'server:context7'). "
                "Terminal tools are controlled by ENABLE_TERMINAL_TOOLS, and builtin/direct tools follow the current chat."
            ),
        )
        EXCLUDED_TOOL_IDS: str = Field(
            default="",
            description=(
                "Comma-separated list of regular or MCP tool IDs to exclude from parallel execution. "
                "This is not a security boundary for tools the main AI can call directly."
            ),
        )
        ENABLE_SUBAGENT_TOOLS: bool = Field(
            default=True,
            description=(
                "Enable Core subagent tools (delegate_task, timer, send_message) when available in the current chat. "
                "Disable this only to prevent Parallel Tools from executing delegation, timer, and send_message calls."
            ),
        )
        ENABLE_TERMINAL_TOOLS: bool = Field(
            default=True,
            description=(
                "Enable the Open Terminal tools the current chat offers "
                "(e.g., run_command, list_files, read_file, write_file, display_file)."
            ),
        )
        DEBUG: bool = Field(
            default=False,
            description="Enable debug logging.",
        )
        pass

    def __init__(self):
        self.valves = self.Valves()

    async def run_tools_parallel(
        self,
        tool_calls: list[ToolCallItem],
        __user__: dict = None,
        __request__: Request = None,
        __model__: dict = None,
        __metadata__: dict = None,
        __id__: str = None,
        __event_emitter__: Callable[[dict], Any] = None,
        __event_call__: Callable[[dict], Any] = None,
        __chat_id__: str = None,
        __message_id__: str = None,
        __oauth_token__: Optional[dict] = None,
        __messages__: Optional[List[dict]] = None,
    ) -> str | dict:
        """
        Execute multiple independent tool calls in parallel.

        IMPORTANT - Read carefully:
        Open WebUI executes tool calls sequentially by default. When you call multiple
        tools separately, each one waits for the previous to complete, causing significant
        delays. Even if you use multi_tool_use.parallel or return multiple tool calls at
        once, Open WebUI will process them one by one - NOT in parallel.

        The user has enabled this tool specifically to solve this problem. Use this tool
        when you need to call 2+ independent tools. Batch them together in a single call
        to run concurrently. This dramatically reduces wait time.

        Example scenario:
        - BAD: Call search_web("Python"), wait, call search_web("FastAPI"), wait → slow
        - BAD: Use multi_tool_use.parallel → still sequential in Open WebUI
        - GOOD: Call run_tools_parallel with both searches → true parallel execution

        :param tool_calls: List of tool calls. Each item has "name" (tool name) and "args" (arguments dict). Example: [{"name": "search_web", "args": {"query": "Python"}}]
        :return: JSON object with results for each tool call
        """
        if __request__ is None:
            return json.dumps({"error": "Request context not available."})

        if __user__ is None:
            return json.dumps({"error": "User context not available."})

        # Convert ToolCallItem instances to dicts for uniform processing
        if isinstance(tool_calls, list):
            calls = [
                c.model_dump() if isinstance(c, ToolCallItem) else c
                for c in tool_calls
            ]
        elif isinstance(tool_calls, str):
            try:
                calls = ast.literal_eval(tool_calls)
            except Exception:
                try:
                    calls = json.loads(tool_calls)
                except Exception as e:
                    return json.dumps(
                        {
                            "error": f"Failed to parse tool_calls: {e}",
                            "expected_format": '[{"name": "tool_name", "arguments": {"arg1": "value1"}}]',
                        }
                    )
        else:
            return json.dumps(
                {
                    "error": f"tool_calls must be a list or JSON string, got {type(tool_calls).__name__}",
                }
            )

        if not isinstance(calls, list):
            return json.dumps(
                {
                    "error": "tool_calls must be a JSON array",
                    "expected_format": '[{"name": "tool_name", "arguments": {"arg1": "value1"}}]',
                }
            )

        if not calls:
            return json.dumps({"error": "tool_calls array is empty"})

        core_parses_arguments = importlib.util.find_spec("open_webui.utils.tool_calling") is not None
        # Validate each call
        for i, call in enumerate(calls):
            # Fallback: parse JSON strings (some LLMs pass stringified objects
            # when the schema advertises items as strings).
            if isinstance(call, str):
                try:
                    call = json.loads(call)
                    calls[i] = call
                except (json.JSONDecodeError, TypeError):
                    return json.dumps(
                        {"error": f"tool_calls[{i}] must be an object, got unparseable string"},
                        ensure_ascii=False,
                    )
            if not isinstance(call, dict):
                return json.dumps({"error": f"tool_calls[{i}] must be an object"})
            if "name" not in call:
                return json.dumps({"error": f"tool_calls[{i}] missing 'name' field"})
            # Accept "args", "arguments", and "parameters" keys
            if "args" in call:
                calls[i]["arguments"] = call["args"]
            elif "arguments" not in call:
                if "parameters" in call:
                    calls[i]["arguments"] = call["parameters"]
                else:
                    calls[i]["arguments"] = {}

            # Parse arguments if it's a JSON string
            if isinstance(calls[i].get("arguments"), str):
                try:
                    calls[i]["arguments"] = json.loads(calls[i]["arguments"])
                except json.JSONDecodeError:
                    pass  # Keep as-is if not valid JSON

            # Ensure arguments is a dict (handle null/None and other invalid types);
            # Core 0.13.1+ parses the strings left (code fences, double encoding).
            arguments = calls[i].get("arguments")
            if not isinstance(arguments, dict) and not (isinstance(arguments, str) and core_parses_arguments):
                calls[i]["arguments"] = {}

        __metadata__ = __metadata__ or {}
        __event_emitter__ = order_file_events(__event_emitter__, __metadata__, __request__)

        extra_params = {
            "__user__": __user__,
            "__event_emitter__": __event_emitter__,
            "__event_call__": __event_call__,
            "__request__": __request__,
            "__model__": __model__,
            "__metadata__": __metadata__,
            "__chat_id__": __chat_id__,
            "__message_id__": __message_id__,
            "__oauth_token__": __oauth_token__,
            "__files__": __metadata__.get("files") or [],
        }

        available = {
            tid.strip() for tid in self.valves.AVAILABLE_TOOL_IDS.split(",") if tid.strip()
        }
        excluded = {
            tid.strip() for tid in self.valves.EXCLUDED_TOOL_IDS.split(",") if tid.strip()
        }
        # Exclude this tool itself
        if __id__:
            excluded.add(__id__)

        if self.valves.DEBUG:
            if available:
                log.info(f"[ParallelTools] Allowed tool IDs: {sorted(available)}")
            if excluded:
                log.info(f"[ParallelTools] Excluded tool IDs: {sorted(excluded)}")

        # Core resolved the caller's tools under its own names and gates, for the
        # model that runs the chat (an Arena's pick, which tools cannot identify).
        caller_tools = __metadata__.get("tools")
        tools_dict = select_caller_tools(
            caller_tools if isinstance(caller_tools, dict) else {},
            __metadata__.get("mcp_clients") or {},
            self.valves,
            excluded,
            available,
        )

        if self.valves.DEBUG:
            log.info(f"[ParallelTools] Total tools available: {len(tools_dict)}")

        exec_extra_params = {
            **extra_params,
            "__messages__": __messages__ or [],
        }

        calls = expand_call_tool_batches(calls, tools_dict)

        async def run_call(call: dict) -> dict:
            if "error" in call:
                return {"tool_name": call["name"], "result": call["error"]}
            return await execute_single_tool(
                tool_name=call.get("name", ""),
                tool_args=call.get("arguments", {}),
                tools_dict=tools_dict,
                extra_params=exec_extra_params,
                event_emitter=__event_emitter__,
            )

        # Execute all tools in parallel
        tasks = [run_call(call) for call in calls]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Process results
        processed_results = []
        aggregated_files = []
        aggregated_embeds = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append(
                    {
                        "tool_name": calls[i].get("name", "unknown"),
                        "result": f"Error: {result}",
                    }
                )
            else:
                if isinstance(result, dict):
                    files = result.get("files", [])
                    embeds = result.get("embeds", [])
                    if isinstance(files, list):
                        aggregated_files.extend(files)
                        if __event_emitter__:
                            result = {k: v for k, v in result.items() if k != "files"}
                    if isinstance(embeds, list):
                        aggregated_embeds.extend(embeds)
                        if __event_emitter__:
                            result = {k: v for k, v in result.items() if k != "embeds"}
                processed_results.append(result)

        if __event_emitter__ and aggregated_files:
            await __event_emitter__(
                {"type": "files", "data": {"files": aggregated_files}}
            )
        if __event_emitter__ and aggregated_embeds:
            await __event_emitter__(
                {"type": "embeds", "data": {"embeds": aggregated_embeds}}
            )

        payload = {"results": processed_results}
        # Core extracts data-image values from containers, not JSON strings.
        if any(result.get("images") for result in processed_results if isinstance(result, dict)):
            from open_webui.utils.middleware import extract_base64_images

            for result in processed_results:
                if not isinstance(result, dict):
                    continue
                embedded_images = []
                extract_base64_images(result.get("result"), embedded_images)
                if embedded_images:
                    # JSON parsing must not promote another tool's text
                    # into extra images when Core processes this batch.
                    result["result"] = json.dumps(result["result"], ensure_ascii=False)
            return payload
        return json.dumps(payload, ensure_ascii=False)
