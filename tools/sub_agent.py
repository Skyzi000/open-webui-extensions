"""
title: Sub Agent
author: skyzi000
version: 0.6.19
license: MIT
required_open_webui_version: 0.9.6
description: Run autonomous, tool-heavy tasks in a sub-agent and keep the main chat context clean.

Open WebUI v0.7 introduced powerful builtin tools (web search, memory, notes,
knowledge bases, etc.), making complex multi-step tasks possible. However,
heavy tool usage can hit context window limits, causing conversations to fail
silently without returning a response.

This tool solves that problem by delegating tool-heavy tasks to sub-agents
running in isolated contexts. The sub-agent executes tools autonomously,
then returns only the final result - keeping your main conversation clean
and efficient.

Requirements:
- Native Function Calling must be enabled for the model
  (Model settings > Advanced Params> Function Calling: native)
- Must run in the Open WebUI server process: it does not load with the Tool Sandbox on
  (Admin Settings > Features > Tool Sandbox)

Inspired by VS Code's runSubagent functionality, this tool was developed from scratch specifically for Open WebUI to ensure seamless integration and optimal performance.
"""

# === GENERATED FILE - DO NOT EDIT ===
# Source: src/owui_ext/tools/sub_agent.py
# Regenerate with: uv run python scripts/build_release.py --target sub_agent
# Future imports: (none)
# See release.toml for target definitions.

import asyncio
import copy
import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable, List, Literal, Optional, Type
from fastapi import Request
from pydantic import BaseModel, Field

# --- inlined from src/owui_ext/shared/inlet_filters.py (owui_ext.shared.inlet_filters) ---
import copy
import inspect
import logging
import random
from typing import Any, Iterable
from fastapi import Request
from starlette.datastructures import State
_inlet_filters_log = logging.getLogger("owui_ext.shared.inlet_filters")
# The injected parameters Core's process_chat_payload gives filters.
_CORE_FILTER_PARAMS = (
    "__event_emitter__",
    "__event_call__",
    "__user__",
    "__metadata__",
    "__oauth_token__",
    "__request__",
    "__model__",
    "__chat_id__",
    "__message_id__",
)


async def _inlet_filters_maybe_await(value: Any) -> Any:
    if hasattr(value, "__await__"):
        return await value
    return value


def task_route_messages(task_text: str, outputs: Iterable[str] = ()) -> list[dict]:
    """The messages a router reads for one task, in Core's task-body shape: the user text, then each model response the request carries."""
    return [
        {"role": "user", "content": task_text},
        *({"role": "assistant", "content": output} for output in outputs if output),
    ]


async def route_router_model(request: Request, router: dict, user: Any, messages: list | None) -> tuple[str, dict]:
    """Pick a router model's target once, on the loop's own request."""
    from fastapi import HTTPException
    from open_webui.utils.router_models import resolve_router_model

    form_data = {"messages": list(messages or [])}
    # Core 0.14.0 added the request as the first parameter.
    if "request" in inspect.signature(resolve_router_model).parameters:
        selected_id, _strategy = await resolve_router_model(request, router["id"], form_data, user)
    else:
        selected_id, _strategy = await resolve_router_model(router["id"], form_data, user)
    selected = request.app.state.MODELS.get(selected_id)
    if not selected:
        raise HTTPException(status_code=404, detail="Model not found")
    return selected_id, selected


async def _user_model(request: Request, user: Any, model_id: str) -> dict:
    """The user's own model reached through their Tether (Core 0.13.4+), which shared models win over."""
    try:
        from open_webui.routers.openai import get_tether_model
    except ImportError:
        return {}
    return await get_tether_model(request, user, model_id) or {}


async def resolve_model_filter_pipeline(
    apply_filters: bool,
    request: Request,
    model_id: str,
    enabled_filter_ids: list[str] | None,
    user: Any,
    route_messages: list,
) -> dict[str, Any]:
    """Resolve one nested model route and isolate its cached filter Valves."""
    request_state = getattr(request, "state", None)
    direct_model: Any = getattr(request_state, "model", None)
    server_models = request.app.state.MODELS
    is_direct_target = bool(
        getattr(request_state, "direct", False)
        and isinstance(direct_model, dict)
        and direct_model.get("id") == model_id
    )

    # Core gives the request-scoped Direct model precedence over a server
    # model with the same ID. Otherwise resolve Arena before filters so one
    # logical agent loop keeps the same child for every provider call.
    model = direct_model if is_direct_target else server_models.get(model_id) or await _user_model(
        request, user, model_id
    )
    if not is_direct_target and model.get("owned_by") == "router":
        model_id, model = await route_router_model(request, model, user, route_messages)
    elif not is_direct_target and model.get("owned_by") == "arena":
        candidate_ids = model.get("info", {}).get("meta", {}).get("model_ids")
        filter_mode = model.get("info", {}).get("meta", {}).get("filter_mode")
        if candidate_ids and filter_mode == "exclude":
            candidate_ids = [
                candidate["id"]
                for candidate in server_models.values()
                if candidate.get("owned_by") != "arena"
                and candidate["id"] not in candidate_ids
            ]

        if not isinstance(candidate_ids, list) or not candidate_ids:
            candidate_ids = [
                candidate["id"]
                for candidate in server_models.values()
                if candidate.get("owned_by") != "arena"
            ]

        selected_model_id = random.choice(candidate_ids)
        selected_model = (
            direct_model
            if getattr(request_state, "direct", False)
            and isinstance(direct_model, dict)
            and direct_model.get("id") == selected_model_id
            else server_models.get(selected_model_id)
        )
        if selected_model:
            model_id = selected_model_id
            model = selected_model

    route = {
        "model": model,
        "model_id": model.get("id", model_id),
        "process": None,
        "functions": [],
        "context": None,
        "supports_context": False,
        "supports_request": False,
    }
    if not apply_filters:
        return route

    request_filters_supported = False
    try:
        from open_webui.utils import filter as filter_utils

        process_filter_functions = filter_utils.process_filter_functions
        supports_context = (
            "filter_context"
            in inspect.signature(process_filter_functions).parameters
        )
        context_factory = getattr(filter_utils, "FilterContext", None)
        # FilterContext exists in v0.11.0, but request filters and
        # get_filter_context were introduced together in v0.11.2.
        request_filters_supported = bool(
            supports_context
            and callable(context_factory)
            and callable(getattr(filter_utils, "get_filter_context", None))
        )

        enabled_filter_ids = list(enabled_filter_ids or [])
        if hasattr(filter_utils, "get_filter_functions"):
            filter_functions = await filter_utils.get_filter_functions(request, model, enabled_filter_ids)
        else:
            from open_webui.models.functions import Functions

            filter_ids = await _inlet_filters_maybe_await(
                filter_utils.get_sorted_filter_ids(
                    request,
                    model,
                    enabled_filter_ids,
                )
            )
            filter_functions = []
            for filter_id in filter_ids:
                function = await _inlet_filters_maybe_await(
                    Functions.get_function_by_id(filter_id)
                )
                if function:
                    filter_functions.append(function)

        return route | {
            "process": process_filter_functions,
            "functions": filter_functions,
            "context": context_factory() if request_filters_supported else None,
            "supports_context": supports_context,
            "supports_request": request_filters_supported,
        }
    except Exception as exc:
        _inlet_filters_log.warning(f"Error resolving model filters: {exc}")
        if request_filters_supported:
            raise
        return route


async def _apply_filter_pipeline(
    filter_pipeline: dict[str, Any],
    request: Request,
    form_data: dict,
    extra_params: dict,
    filter_type: str,
) -> dict:
    if filter_type == "inlet":
        form_data["model"] = filter_pipeline["model_id"]

    if filter_pipeline["process"] is None or (
        filter_type == "request" and not filter_pipeline["supports_request"]
    ):
        return form_data

    try:
        process_filter_functions = filter_pipeline["process"]

        # Isolate __user__ so filter UserValves injection doesn't leak out
        # and pollute subsequent tool calls under a different tool id.
        local_extra_params = {
            key: value
            for key, value in (extra_params or {}).items()
            if key in _CORE_FILTER_PARAMS
        }
        local_extra_params["__request__"] = request
        local_extra_params["__model__"] = filter_pipeline["model"]
        if isinstance(local_extra_params.get("__user__"), dict):
            local_extra_params["__user__"] = dict(local_extra_params["__user__"])

        process_kwargs: dict[str, Any] = {
            "request": request,
            "filter_functions": filter_pipeline["functions"],
            "filter_type": filter_type,
            "form_data": form_data,
            "extra_params": local_extra_params,
        }
        if filter_pipeline["supports_context"]:
            process_kwargs["filter_context"] = filter_pipeline["context"]
        form_data, _ = await process_filter_functions(
            **process_kwargs,
        )
    except Exception as exc:
        _inlet_filters_log.warning(f"Error applying {filter_type} filters: {exc}")
        if filter_type == "request":
            raise
    return form_data


async def apply_inlet_filters_if_enabled(
    filter_pipeline: dict[str, Any],
    request: Request,
    form_data: dict,
    extra_params: dict,
) -> dict:
    return await _apply_filter_pipeline(
        filter_pipeline, request, form_data, extra_params, "inlet"
    )


async def finalize_model_request(
    filter_pipeline: dict[str, Any],
    request: Request,
    form_data: dict,
    extra_params: dict,
) -> dict:
    """Apply request filters immediately before model dispatch."""
    return await _apply_filter_pipeline(
        filter_pipeline, request, form_data, extra_params, "request"
    )


def isolate_request_state(request: Request, metadata: dict) -> Request:
    """Copy *request* with its own ``state``, whose ``metadata`` is *metadata*.

    Core's ``generate_chat_completion`` writes per-call flags there, so
    concurrent nested completions sharing one request would race on them.
    It also merges ``state.metadata`` over the payload metadata, as Core's
    chat request shares one metadata dict between its body and its state.
    """
    return _copy_request_state(request, metadata=metadata)


def isolate_tool_request(request: Request) -> Request:
    """Copy *request* with its own note read records, as Core runs each sub-agent on a new request."""
    return _copy_request_state(request, note_page_revisions={})


def _copy_request_state(request: Request, **values: Any) -> Request:
    scope = getattr(request, "scope", None)
    if not isinstance(scope, dict):
        return request
    state = {**(scope.get("state") or {}), **values}
    isolated = copy.copy(request)
    isolated.scope = {**scope, "state": state}
    isolated._state = State(state)
    return isolated

# --- inlined from src/owui_ext/shared/prompt_utils.py (owui_ext.shared.prompt_utils) ---
import copy
import inspect
from typing import Any, Iterable, Optional
def merge_prompt_sections(*sections: Optional[str]) -> str:
    """Join non-empty prompt sections with blank lines."""
    merged_sections = []
    for section in sections:
        if not isinstance(section, str):
            continue
        stripped = section.strip()
        if stripped:
            merged_sections.append(stripped)
    return "\n\n".join(merged_sections)


def truncate_text(value: str, limit: int) -> str:
    if not value:
        return ""
    if len(value) <= limit:
        return value
    return value[: limit - 3] + "..."


def _append_tool_server_prompts(form_data: dict, extra_params: dict) -> dict:
    """Add terminal instructions and tool-server prompts to a request snapshot.

    Open WebUI core injects these prompts AFTER inlet filters so they survive
    filters that rewrite the system message.  We replicate the same ordering by
    calling this helper after ``apply_inlet_filters_if_enabled``.
    """
    prompts: list[str] = []
    terminal_prompt = (extra_params or {}).get("__terminal_system_prompt__")
    if isinstance(terminal_prompt, str) and terminal_prompt.strip():
        prompts.append(terminal_prompt)
    direct_prompts = (extra_params or {}).get(
        "__direct_tool_server_system_prompts__", []
    )
    if isinstance(direct_prompts, list):
        prompts.extend(p for p in direct_prompts if isinstance(p, str) and p.strip())
    agents_md = (extra_params or {}).get("__terminal_agents_md__")
    if not isinstance(agents_md, str):
        agents_md = ""
    if not prompts and not agents_md:
        return form_data
    messages = list(form_data.get("messages", []))
    combined = "\n\n".join(prompts)
    if combined and messages and messages[0].get("role") == "system":
        msg = {**messages[0]}
        content = msg.get("content", "")
        if isinstance(content, list):
            msg["content"] = parts = content.copy()
            for index in range(len(parts) - 1, -1, -1):
                item = parts[index]
                if item.get("type") == "text":
                    parts[index] = {**item, "text": f"{item['text']}\n{combined}"}
                    break
        else:
            msg["content"] = f"{content}\n\n{combined}" if content else combined
        messages[0] = msg
    elif combined:
        messages.insert(0, {"role": "system", "content": combined})
    if agents_md and not any(
        message.get("role") == "user" and message.get("content") == agents_md
        for message in messages
    ):
        try:
            from open_webui.utils.machines import add_machine_agents_md as add_terminal_agents_md
        except ImportError:
            try:
                from open_webui.utils.terminals import add_terminal_agents_md
            except ImportError:
                add_terminal_agents_md = None  # Older Core versions do not support terminal AGENTS.md.
        if add_terminal_agents_md is not None:
            messages = add_terminal_agents_md(messages, agents_md)
    form_data["messages"] = messages
    return form_data


async def saved_model_info(request: Any, model_id: str) -> Any:
    """The saved model Core reads for *model_id*; Core 0.14.2+ skips a preset hidden by a base model with its id."""
    try:
        from open_webui.utils.access_control import get_model_info
    except ImportError:
        from open_webui.models.models import Models

        return await Models.get_model_by_id(model_id)
    return await get_model_info(request, model_id)


async def model_custom_tools(request: Any, filter_pipeline: dict) -> list:
    """Return the model's custom ``tools`` param, which Core 0.12.3+ sends after the loaded tools."""
    try:
        from open_webui.models.config import Config
        from open_webui.utils.misc import merge_model_params
        from open_webui.utils.payload import apply_params_to_form_data
    except ImportError:
        return []
    model = filter_pipeline["model"]
    model_info = (
        None
        if model.get("direct")
        else await saved_model_info(request, filter_pipeline["model_id"])
    )
    params = merge_model_params(
        copy.deepcopy(await Config.get("models.default_params", {}) or {}),
        model_info.params.model_dump() if model_info and model_info.params else {},
    )
    tools = apply_params_to_form_data({}, model, params).get("tools")
    return tools if isinstance(tools, list) else []


def build_agent_tools_param(
    tools_dict: dict, deferred_tools: set, custom_tools: list
) -> Optional[list]:
    tools_param = [
        {"type": "function", "function": tool.get("spec", {})}
        for name, tool in tools_dict.items()
        if name not in deferred_tools
    ]
    return tools_param + custom_tools or None


async def apply_agent_tool_search(
    tools_dict: dict,
    extra_params: dict,
    always_loaded: Iterable[str],
    extra_tools: Iterable[dict],
) -> tuple[dict, dict, set]:
    """Apply Core's Tool Search to one agent loop.

    Returns the loop's tools (with ``search_tools``), extra_params carrying the
    manifest, and the names to leave out of the request's ``tools``. The search
    state lives in ``extra_params["__metadata__"]``, which must belong to this agent.
    """
    if extra_params.get("__note_chat_without_tool_search__"):
        return tools_dict, extra_params, set()
    try:
        from open_webui.utils.tool_search import SEARCH_TOOL_NAME, apply_tool_search
    except ImportError:
        return tools_dict, extra_params, set()

    kept = {name: tools_dict[name] for name in always_loaded if name in tools_dict}
    loop_tools = {name: tool for name, tool in tools_dict.items() if name not in kept}
    metadata = extra_params["__metadata__"]
    form_data: dict = {"messages": []}
    parameters = inspect.signature(apply_tool_search).parameters
    if "extra_tools" in parameters:
        # Core 0.13.1+ binds the request and user its embeddings search needs.
        deferred = await apply_tool_search(
            form_data,
            metadata,
            loop_tools,
            list(extra_tools),
            **({"extra_params": extra_params} if "extra_params" in parameters else {}),
        )
    elif any(
        (tool.get("function") or tool).get("name") == SEARCH_TOOL_NAME
        for tool in extra_tools
    ):
        return tools_dict, extra_params, set()
    else:
        deferred = await apply_tool_search(form_data, metadata, loop_tools)
    if not deferred:
        return tools_dict, extra_params, set()
    metadata["tools"] = loop_tools
    prompts = extra_params.get("__direct_tool_server_system_prompts__") or []
    return (
        {**loop_tools, **kept},
        {
            **extra_params,
            "__metadata__": metadata,
            "__direct_tool_server_system_prompts__": [
                *prompts,
                form_data["messages"][0]["content"],
            ],
        },
        deferred,
    )

# --- inlined from src/owui_ext/shared/skills.py (owui_ext.shared.skills) ---
import copy
import logging
import re
from typing import Any, Optional
from urllib.parse import quote
from fastapi import Request
_skills_log = logging.getLogger("owui_ext.shared.skills")

_SKILL_READ_TOOLS = ("view_skill", "read_skill_file", "grep_skill_files")
_SKILLS_MANIFEST_START = "<available_skills>"
_SKILLS_MANIFEST_END = "</available_skills>"
_SKILL_TAG_PATTERN = re.compile(
    r"<skill [^\n]*?name=.*?>\n.*?\n</skill>", re.DOTALL
)


async def _skills_maybe_await(value: Any) -> Any:
    if hasattr(value, "__await__"):
        return await value
    return value


def _find_manifest_in_text(text: str) -> str:
    """Return the <available_skills>…</available_skills> substring, or ""."""
    start = text.find(_SKILLS_MANIFEST_START)
    if start == -1:
        return ""
    end = text.find(_SKILLS_MANIFEST_END, start)
    if end == -1:
        return ""
    return text[start : end + len(_SKILLS_MANIFEST_END)]


def _find_skill_tags_in_text(text: str) -> list[str]:
    """Return all ``<skill ... name="...">…</skill>`` blocks found in *text*."""
    return _SKILL_TAG_PATTERN.findall(text)


def _extract_from_system_messages(
    messages: Optional[list],
    extractor,
):
    """Walk system messages and apply *extractor* to each text chunk.

    ``extractor`` is called with a single ``str`` argument and should return a
    list of results (or a single truthy result).  The function handles both
    plain-string content and list-of-parts content
    (``[{"type": "text", "text": "..."}]``).
    """
    results: list = []
    if not messages:
        return results
    for msg in messages:
        if msg.get("role") != "system":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            found = extractor(content)
            if found:
                results.append(found) if isinstance(found, str) else results.extend(
                    found
                )
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    found = extractor(part.get("text") or "")
                    if found:
                        results.append(found) if isinstance(
                            found, str
                        ) else results.extend(found)
    return results


def _hidden_tool_results(messages: Optional[list], name: str) -> list[str]:
    """Return the text results of the *name* calls in *messages*, which Core 0.13.1+ adds as hidden tool history."""
    call_ids = {
        call.get("id")
        for message in messages or []
        if isinstance(message, dict) and message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
        if isinstance(call, dict) and (call.get("function") or {}).get("name") == name
    }
    return [
        message["content"]
        for message in messages or []
        if isinstance(message, dict)
        and message.get("role") == "tool"
        and message.get("tool_call_id") in call_ids
        and isinstance(message.get("content"), str)
    ]


def extract_skill_manifest(messages: Optional[list]) -> str:
    """Extract the ``<available_skills>`` manifest from the parent conversation.

    Core lists it in a system message, or for a model with skill tools (0.13.1+)
    as the result of a hidden ``list_available_skills`` call; the latest one is
    current. Core can list model-attached, accessible workspace, and terminal
    skills. Inline skills may also appear as ``<skill>`` tags
    (see :func:`extract_user_skill_tags`).

    Args:
        messages: The parent conversation messages (``__messages__``).

    Returns:
        The manifest XML string, or empty string if not found.
    """
    results = _extract_from_system_messages(messages, _find_manifest_in_text)
    if results:
        return results[0]
    listed = [
        manifest
        for manifest in map(_find_manifest_in_text, _hidden_tool_results(messages, "list_available_skills"))
        if manifest
    ]
    return listed[-1] if listed else ""


def extract_user_skill_tags(messages: Optional[list]) -> list[str]:
    """Extract ``<skill name="...">content</skill>`` tags from the parent
    conversation's system messages.

    Args:
        messages: The parent conversation messages (``__messages__``).

    Returns:
        A list of ``<skill …>…</skill>`` strings, possibly empty.
    """
    return _extract_from_system_messages(messages, _find_skill_tags_in_text)


_MACHINE_SKILL_PREFIXES = ("machine:", "terminal:")


def _machine_skill_prefix() -> str:
    """The prefix of machine skill IDs: ``machine:`` from Core 0.13.5, ``terminal:`` before."""
    try:
        from open_webui.utils.machines import MACHINE_PREFIX
    except ImportError:
        return "terminal:"
    return MACHINE_PREFIX


def _skill_ids_in(skills: list[str]) -> set[str]:
    ids = set()
    for skill in skills:
        if skill.startswith(_SKILLS_MANIFEST_START):
            ids.update(re.findall(r"<id>(.*?)</id>", skill))
            continue
        match = re.match(r'<skill (?:id="([^"]+)"|name="([^"]*)")', skill)
        if match:
            # Core inlines terminal skills without an id attribute.
            ids.add(match.group(1) or f'{_machine_skill_prefix()}{quote(match.group(2), safe="")}')
    return ids


def extract_skill_ids(messages: Optional[list]) -> list[str]:
    """Return the IDs of the skills the parent lists or inlines, as Core's ``__skill_ids__``."""
    return sorted(_skill_ids_in([extract_skill_manifest(messages), *extract_user_skill_tags(messages)]))


async def _core_inline_skill_tags(
    skill_ids: list[str], request: Request, extra_params: dict
) -> Optional[list[str]]:
    """Render *skill_ids* as Core inlines them for a model without skill tools; None if Core cannot."""
    try:
        from fastapi import HTTPException
        from open_webui.models.skills import Skills, get_skill_snapshot
        from open_webui.utils.skill_files import format_skill_content, skill_overview
    except ImportError:
        return None
    try:
        from open_webui.utils.machines import (
            format_machine_skill_context as format_terminal_skill_context,
            get_machine_skill as get_terminal_skill,
        )
    except ImportError:
        from open_webui.utils.terminals import (
            format_terminal_skill_context,
            get_terminal_skill,
        )
    from urllib.parse import unquote

    user = extra_params.get("__user__") or {}
    metadata = extra_params.get("__metadata__") or {}
    context = metadata.get("chat_context") or {}
    metadata["chat_context"] = context
    skill_versions = context.setdefault("skill_versions", {})
    db_ids = [sid for sid in skill_ids if not sid.startswith(_MACHINE_SKILL_PREFIXES)]
    skills = (
        {skill.id: skill for skill in await Skills.get_skills(user_id=user.get("id"), ids=db_ids)}
        if db_ids
        else {}
    )
    tags = []
    for sid in db_ids:
        skill = skills.get(sid)
        if not skill or not skill.is_active:
            continue
        version_id = skill_versions.get(sid) or skill.version_id
        try:
            snapshot = await get_skill_snapshot(skill, version_id)
        except HTTPException as error:
            if error.status_code != 404:
                raise
            continue
        skill_versions[sid] = version_id
        # Core 0.12.1 and 0.12.2 define skill_overview synchronously.
        overview = await _skills_maybe_await(
            skill_overview(
                snapshot["content"],
                [f["path"] for f in snapshot["data"]["files"] if f["path"] != "SKILL.md"],
                tools_enabled=False,
            )
        )
        hint = (
            "\nSupporting files require a model with skill tools enabled."
            if overview.get("files")
            else ""
        )
        if overview.get("notice"):
            hint += "\n" + overview["notice"]
        tags.append(
            f'<skill id="{skill.id}" name="{skill.name}">\n'
            f"{format_skill_content(overview, skill.id, False)}{hint}\n</skill>"
        )
    if metadata.get("machine_id") or metadata.get("terminal_id"):
        for sid in skill_ids:
            prefix = next((prefix for prefix in _MACHINE_SKILL_PREFIXES if sid.startswith(prefix)), None)
            if prefix is None:
                continue
            loaded = await get_terminal_skill(
                request,
                user,
                metadata,
                unquote(sid[len(prefix):]),
                extra_params,
                overview=True,
                tools_enabled=False,
            )
            if loaded:
                tags.append(format_terminal_skill_context(loaded, sid, False))
    return tags


async def add_skills(
    messages: list,
    skills: list[str],
    tools_dict: Optional[dict],
    request: Request,
    extra_params: dict,
) -> list:
    """Append the parent's *skills* to the system message, as Core adds them after the inlet filters.

    A child without Core's skill reading tools gets the chat's skills (``metadata["skill_ids"]``) as Core inlines
    them for a model without skill tools. When Core cannot render them, it keeps the parent's skills and drops
    the ``<available_skills>`` list unless a ``view_skill`` tool can load it. A child with them on Core 0.13.1+,
    of a parent Core gave the skills only as a list, gets what Core gives the child of a delegated task: the list
    as a hidden tool result after the messages, and the skills the chat activated loaded by hidden ``view_skill``
    calls. A parent's inlined ``<skill>`` blocks reach the child as they are.
    """
    if not skills:
        return messages
    tools_dict = tools_dict or {}
    view_skill = tools_dict.get("view_skill") or {}
    if view_skill.get("type") == "builtin" and all(skill.startswith(_SKILLS_MANIFEST_START) for skill in skills):
        hidden = await _add_hidden_skills(messages, skills, view_skill, request, extra_params)
        if hidden is not None:
            return hidden
    if not any(tools_dict.get(name, {}).get("type") == "builtin" for name in _SKILL_READ_TOOLS):
        skill_ids = (extra_params.get("__metadata__") or {}).get("skill_ids") or []
        rendered = await _core_inline_skill_tags(skill_ids, request, extra_params)
        if rendered is not None:
            skills = rendered
        elif "view_skill" not in tools_dict:
            skills = [skill for skill in skills if not skill.startswith(_SKILLS_MANIFEST_START)]
    from open_webui.utils.misc import add_or_update_system_message

    for skill in skills:
        messages = add_or_update_system_message(skill, messages, append=True)
    return messages


async def _add_hidden_skills(
    messages: list, skills: list[str], view_skill: dict, request: Request, extra_params: dict
) -> Optional[list]:
    try:
        from open_webui.models.config import Config
        from open_webui.utils.middleware import get_reasoning_format, hidden_tool_result, preload_skills
        from open_webui.utils.misc import convert_output_to_messages
        from open_webui.utils.tools import get_updated_tool_function
    except ImportError:
        return None
    metadata = extra_params.get("__metadata__") or {}
    # view_skill records the version it loaded in the chat_context its read_skill_file reads later.
    bound = {"__metadata__": metadata, "__request__": request}
    view_skill = {**view_skill, "callable": await get_updated_tool_function(view_skill["callable"], bound)}
    mentioned = set((metadata.get("chat_context") or {}).get("mentioned_skill_ids") or [])
    activated = (
        mentioned
        if await Config.get("skills.lazy_loading.enable", False)
        else set(metadata.get("skill_ids") or []) | mentioned
    )
    manifest = next((skill for skill in skills if skill.startswith(_SKILLS_MANIFEST_START)), "")
    if manifest and _last_tool_result(messages, "list_available_skills") == manifest:
        manifest = ""
    output = hidden_tool_result("list_available_skills", manifest) if manifest else []
    output += await preload_skills(messages, activated & _skill_ids_in(skills), view_skill)
    if not output:
        return messages
    reasoning_format = get_reasoning_format(extra_params.get("__model__") or {})
    return [*messages, *convert_output_to_messages(output, raw=True, reasoning_format=reasoning_format)]


def _last_tool_result(messages: list, name: str) -> Optional[str]:
    try:
        from open_webui.utils.misc import get_last_tool_result
    except ImportError:
        return None
    return get_last_tool_result(messages, name)


def isolate_chat_context(metadata: Optional[dict]) -> dict:
    """Copy *metadata* with its own ``chat_context``, as Core does for sub-agent runs."""
    metadata = metadata or {}
    return {
        **metadata,
        "chat_context": copy.deepcopy(metadata.get("chat_context") or {}),
    }


async def register_view_skill(
    tools_dict: dict,
    request: Request,
    extra_params: dict,
) -> None:
    """Manually register the view_skill builtin tool in tools_dict.

    This is needed for available skills whose content is not injected
    inline. The agent loop can call ``view_skill`` to lazily load their
    content from the ``<available_skills>`` manifest.

    Skills already supplied as full ``<skill>`` tags do not require
    ``view_skill``; they are passed directly in the system message.

    Args:
        tools_dict: The tools dict to add view_skill to (modified in-place).
        request: FastAPI request object.
        extra_params: Extra parameters for tool binding.
    """
    if "view_skill" in tools_dict:
        return

    try:
        from open_webui.tools import builtin

        # Core 0.12.0+ registers skill tools in get_builtin_tools per model.
        if hasattr(builtin, "read_skill_file") or not extra_params["__nested_builtin_tools_enabled__"]:
            return
        view_skill = builtin.view_skill
        from open_webui.utils.tools import (
            get_async_tool_function_and_apply_extra_params,
            convert_function_to_pydantic_model,
            convert_pydantic_model_to_openai_function_spec,
        )

        callable_fn = await _skills_maybe_await(get_async_tool_function_and_apply_extra_params(
            view_skill,
            {
                "__request__": request,
                "__user__": extra_params.get("__user__", {}),
                "__event_emitter__": extra_params.get("__event_emitter__"),
                "__event_call__": extra_params.get("__event_call__"),
                "__metadata__": extra_params.get("__metadata__"),
                "__chat_id__": extra_params.get("__chat_id__"),
                "__message_id__": extra_params.get("__message_id__"),
            },
        ))

        pydantic_model = convert_function_to_pydantic_model(view_skill)
        spec = convert_pydantic_model_to_openai_function_spec(pydantic_model)

        tools_dict["view_skill"] = {
            "tool_id": "builtin:view_skill",
            "callable": callable_fn,
            "spec": spec,
            "type": "builtin",
        }
    except Exception as e:
        _skills_log.warning(f"Failed to register view_skill: {e}")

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

# --- inlined from src/owui_ext/shared/agent_requests.py (owui_ext.shared.agent_requests) ---
APPROVE_ONCE_PARAM = "__approve_agent_tool_calls_once__"
_INPUT_REQUESTS = frozenset({"confirmation", "input", "request:user_input", "request:elicitation"})


def strip_tool_search_manifest(messages: list) -> list:
    """Drop Core's Tool Search manifest from system messages, for requests sent without its tools."""
    try:
        from open_webui.utils.tool_search import strip_deferred_tools_manifest
    except ImportError:
        return messages

    def without_manifest(message):
        if not isinstance(message, dict) or message.get("role") != "system":
            return message
        content = message.get("content")
        if isinstance(content, str):
            return {**message, "content": strip_deferred_tools_manifest(content)}
        if isinstance(content, list):
            return {
                **message,
                "content": [
                    {**part, "text": strip_deferred_tools_manifest(part["text"])}
                    if isinstance(part, dict) and isinstance(part.get("text"), str)
                    else part
                    for part in content
                ],
            }
        return message

    return [without_manifest(message) for message in messages]


TOOL_REQUEST_KEYS = (
    "tools",
    "tool_choice",
    "functions",
    "function_call",
    "parallel_tool_calls",
)


def strip_tool_request_keys(body: dict) -> dict:
    """Copy *body* without its tools, tool selection or Tool Search manifest."""
    body = {key: value for key, value in body.items() if key not in TOOL_REQUEST_KEYS}
    if isinstance(body.get("messages"), list):
        body["messages"] = strip_tool_search_manifest(body["messages"])
    return body


def follow_core_session(event_call, core_metadata):
    """Return *event_call* sending with the browser session Core holds in *core_metadata*.

    Core 0.12.4+ points its chat metadata at the browser's new session when it
    reconnects during an input request; nested agents send from their own copies.
    Agents of a request send input requests in turn: Core 0.12.0+ times each from when it is sent, while the
    browser shows one at a time.
    """
    if (
        not callable(event_call)
        or not isinstance(core_metadata, dict)
        or isinstance(getattr(event_call, "core_metadata", None), dict)
    ):
        return event_call
    lock = input_request_lock(event_call)

    async def send(event_data):
        data = event_data.get("data") if isinstance(event_data, dict) else None
        # Core resumes an input request only when its data has no session_id.
        if isinstance(data, dict) and "session_id" in data:
            event_data = {**event_data, "data": {**data, "session_id": core_metadata.get("session_id")}}
        return await event_call(event_data)

    async def call(event_data):
        if isinstance(event_data, dict) and event_data.get("type") in _INPUT_REQUESTS:
            async with lock:
                return await send(event_data)
        return await send(event_data)

    call.core_metadata = core_metadata
    return call


def core_chat_completion(extra_params: dict):
    """Core's ``generate_chat_completion``, sent with the browser session Core holds now.

    Core calls a direct connection model through the session in the request's metadata.
    """
    from open_webui.utils.chat import generate_chat_completion

    core_metadata = getattr((extra_params or {}).get("__event_call__"), "core_metadata", None)
    if not isinstance(core_metadata, dict):
        return generate_chat_completion

    async def send(request, form_data, *args, **kwargs):
        state = getattr(request, "state", None)
        for metadata in (form_data.get("metadata"), getattr(state, "metadata", None)):
            if isinstance(metadata, dict) and "session_id" in metadata:
                metadata["session_id"] = core_metadata.get("session_id")
        return await generate_chat_completion(request, form_data, *args, **kwargs)

    return send


def core_final_answer_payload():
    """Core's ``final_answer_payload`` where it keeps the request's tools and turns their calls off (0.13.4+), or None."""
    try:
        from open_webui.utils.tool_calling import final_answer_payload
    except ImportError:
        return None
    probe = [{"type": "function", "function": {"name": "probe"}}]
    if final_answer_payload({"tools": probe, "messages": []}).get("tools") != probe:
        return None
    return final_answer_payload


def _is_forced_function_call(value) -> bool:
    if isinstance(value, dict):
        return bool(value.get("name"))
    if isinstance(value, str):
        return value not in {"auto", "none"}
    return False


def final_answer_form(final_answer_payload, form_data: dict, instruction: str) -> dict:
    """Shape *form_data* with Core's *final_answer_payload*, asking with *instruction* as the last user message."""
    if form_data.get("tools"):
        shaped = final_answer_payload(form_data)
        form_data = {key: value for key, value in form_data.items() if key not in ("tools", "tool_choice")}
        form_data.update({key: shaped[key] for key in ("tools", "tool_choice") if key in shaped})
        if not form_data.get("functions"):
            form_data.pop("function_call", None)
        elif _is_forced_function_call(form_data.get("function_call")):
            form_data["function_call"] = "none"
    else:
        form_data = strip_tool_request_keys(form_data)
        form_data["tool_choice"] = final_answer_payload(form_data)["tool_choice"]
    form_data["messages"] = [*form_data["messages"], {"role": "user", "content": instruction}]
    return form_data


def strip_empty_tool_request(form_data: dict, *, final_answer: bool) -> dict:
    if (
        not form_data.get("tools")
        and (final_answer or not form_data.get("functions"))
        and core_final_answer_payload() is not None
    ):
        return strip_tool_request_keys(form_data)
    return form_data


def own_metadata(metadata: dict) -> dict:
    """Copy inherited metadata so a nested request can change it without touching its parent."""
    import copy

    owned = {}
    for key, value in metadata.items():
        # Core keeps live objects (tool callables, MCP clients) in metadata.
        if key in ("tools", "mcp_clients"):
            owned[key] = dict(value) if isinstance(value, dict) else value
            continue
        if key == "citation_source_ids":
            owned[key] = value
            continue
        try:
            owned[key] = copy.deepcopy(value)
        except Exception:
            owned[key] = value
    return owned


class AgentRequests:
    """One agent loop's requests, assembled the way Core assembles a chat request.

    The loop's tools run on its own request and metadata: ``prepare`` binds them to
    both once, as Core binds a chat's tools when it loads them, so a direct call, a
    program and Parallel Tools all find the same bindings.

    ``prepare`` runs the inlet filters once with only the model's custom tools and no
    skills in the request, then adds the skills, Tool Search with the tools the filters
    left, and the tool prompts. Every
    request of the loop starts from that form and runs the request filters. Body,
    ``__metadata__`` and request state share one dict, and ``chat_request`` carries
    that state through the filters and every send.
    """

    def __init__(
        self,
        tools_dict: dict,
        extra_params: dict,
        custom_tools: list,
        always_loaded=(),
        *,
        display_labels: bool = False,
    ):
        metadata = extra_params.get("__metadata__")
        metadata = own_metadata(metadata) if isinstance(metadata, dict) else {}
        tool_request = isolate_tool_request(extra_params.get("__request__"))
        extra_params = {**extra_params, "__metadata__": metadata, "__request__": tool_request}
        self.tools_dict = tools_dict
        self.extra_params = extra_params
        self.metadata = metadata
        self.custom_tools = list(custom_tools)
        self.always_loaded = tuple(always_loaded)
        self.display_labels = display_labels
        self.base: dict = {}
        self.chat_request = None
        self.tool_state = ToolCallState(
            own_tools=frozenset(self.always_loaded),
            review_approval=not extra_params.get(APPROVE_ONCE_PARAM),
        )

    @property
    def tools_param(self) -> list | None:
        return self.base.get("tools")

    async def prepare(self, filter_pipeline, request, form_data: dict, skills: list[str]) -> list:
        """Run the loop's inlet filters once, add the parent's *skills*, and return the messages the loop starts from."""
        import copy

        self.chat_request = isolate_request_state(request, self.metadata)
        request = self.chat_request
        filter_params = self._filter_params()
        self.metadata.update(own_metadata(form_data.get("metadata") or {}))
        # Core's delegate_task accepts the sub-agent models of metadata["model"], the model the tools were loaded for.
        if (filter_pipeline or {}).get("model"):
            self.metadata.update(own_metadata({"model": filter_pipeline["model"]}))
        form_data["metadata"] = self.metadata
        if self.custom_tools:
            form_data["tools"] = self.custom_tools
        form_data = await apply_inlet_filters_if_enabled(
            filter_pipeline, request, form_data, filter_params
        )
        form_data["metadata"] = self.metadata
        form_data["messages"] = await add_skills(
            form_data["messages"], list(skills), self.tools_dict, request, self.extra_params
        )
        self.tools_dict = await tools_bound_to(
            self.tools_dict, self.extra_params, delegated=not self.tool_state.review_approval
        )
        self._sync_model_id(form_data)
        filter_tools = form_data.get("tools") or []
        (
            self.tools_dict,
            self.extra_params,
            deferred,
        ) = await apply_agent_tool_search(
            self.tools_dict, self.extra_params, self.always_loaded, filter_tools
        )
        review = self.tool_state.review_approval and await model_reviews_approval(self.metadata)
        labels = self.display_labels and await model_shows_tool_labels()
        if review or labels:
            self.tools_dict = add_loop_tool_call_metadata(
                self.tools_dict,
                self.always_loaded,
                self.metadata.get("tools") if deferred else None,
                approval=review,
                labels=labels,
                language=(self.metadata.get("variables") or {}).get("{{USER_LANGUAGE}}") or "English",
            )
        if not deferred:
            # As with Tool Search, leave out the tools the loop handles itself (a submission ends it).
            listed = {
                name: tool
                for name, tool in self.tools_dict.items()
                if name not in self.always_loaded
            }
            if listed:
                self.metadata["tools"] = listed
            else:
                self.metadata.pop("tools", None)
        tools = build_agent_tools_param(self.tools_dict, deferred, filter_tools)
        if tools:
            form_data["tools"] = tools
        else:
            form_data.pop("tools", None)
        form_data = _append_tool_server_prompts(form_data, self.extra_params)
        form_data["messages"] = await set_approval_policy(form_data["messages"], review)
        self.base = {
            key: value
            for key, value in form_data.items()
            if key not in ("messages", "metadata")
        }
        return copy.deepcopy(form_data["messages"])

    async def next_form(
        self,
        filter_pipeline,
        messages: list,
        tools: Any = ...,
        *,
        final_answer: bool = False,
    ) -> dict:
        """Return the loop's next request; ``tools`` replaces the loop's tools when given."""
        import copy

        form_data = {
            **copy.deepcopy(self.base),
            "messages": messages,
            "stream": False,
            "metadata": self.metadata,
        }
        if tools is not ...:
            choice = form_data.get("tool_choice")
            parallel = form_data.get("parallel_tool_calls")
            form_data = strip_tool_request_keys(form_data)
            if tools:
                form_data["tools"] = tools
                if parallel is not None:
                    form_data["parallel_tool_calls"] = parallel
                names = {(tool.get("function") or {}).get("name") for tool in tools}
                if isinstance(choice, str) or (
                    isinstance(choice, dict)
                    and ((choice.get("function") or {}).get("name") or choice.get("name"))
                    in names
                ):
                    form_data["tool_choice"] = choice
        form_data = await finalize_model_request(
            filter_pipeline,
            self.chat_request,
            form_data,
            self._filter_params(),
        )
        self._sync_model_id(form_data)
        return strip_empty_tool_request(form_data, final_answer=final_answer)

    async def final_form(self, filter_pipeline, messages: list, instruction: str) -> dict:
        """Return the loop's request for its final answer, without the loop's tools where Core's ``final_answer_payload`` drops them."""
        final_answer_payload = core_final_answer_payload()
        if final_answer_payload is None:
            return await self.next_form(
                filter_pipeline, [*messages, {"role": "user", "content": instruction}], tools=None
            )
        form_data = await self.next_form(
            filter_pipeline, messages, tools=... if self.tools_param else None, final_answer=True
        )
        return final_answer_form(final_answer_payload, form_data, instruction)

    def _filter_params(self) -> dict:
        return {
            **self.extra_params,
            "__metadata__": self.metadata,
        }

    def _sync_model_id(self, form_data: dict) -> None:
        if form_data.get("model"):
            self.metadata["model_id"] = form_data["model"]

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

# --- inlined from src/owui_ext/shared/completion_response.py (owui_ext.shared.completion_response) ---
import json
from typing import Any, Optional
from starlette.responses import JSONResponse, Response
_RESPONSE_BODY_PREVIEW_CHARS = 1024


def _truncate_preview(text: str) -> str:
    if len(text) > _RESPONSE_BODY_PREVIEW_CHARS:
        return text[:_RESPONSE_BODY_PREVIEW_CHARS] + "...[truncated]"
    return text


def _decode_response_body(response: Response) -> str:
    body = getattr(response, "body", None)
    if body is None:
        return ""
    if isinstance(body, (bytes, bytearray)):
        try:
            text = bytes(body).decode("utf-8", errors="replace")
        except Exception:
            text = repr(body)
    else:
        text = str(body)
    return _truncate_preview(text.strip())


def _extract_json_response_error(response: JSONResponse) -> str:
    status = getattr(response, "status_code", "unknown")
    try:
        error_data = json.loads(bytes(response.body).decode("utf-8"))
    except Exception:
        return f"API error (status {status}): Failed to parse response"
    if isinstance(error_data, dict):
        error_field = error_data.get("error")
        if isinstance(error_field, dict):
            msg = error_field.get("message")
            if isinstance(msg, str) and msg:
                return f"API error: {_truncate_preview(msg)}"
            return f"API error: {_truncate_preview(str(error_data))}"
        if isinstance(error_field, str) and error_field:
            return f"API error: {_truncate_preview(error_field)}"
        msg = error_data.get("message")
        if isinstance(msg, str) and msg:
            return f"API error: {_truncate_preview(msg)}"
        return f"API error: {_truncate_preview(str(error_data))}"
    return f"API error: {_truncate_preview(str(error_data))}"


def _provider_error(response: dict) -> Optional[str]:
    choices = response.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else None
    error = response.get("error")
    if (
        error is None
        and isinstance(choice, dict)
        and choice.get("finish_reason") == "error"
    ):
        error = choice.get("error") or "Provider returned an error"
    if error is None:
        return None
    if isinstance(error, dict):
        error = error.get("detail") or error.get("message") or error
    return f"API error: {_truncate_preview(str(error))}"


def format_chat_completion_error(response: Any) -> Optional[str]:
    """Classify a ``generate_chat_completion`` response.

    Returns:
        ``None`` when ``response`` is a ``dict`` without a provider
        error (success path); the caller should proceed to read
        ``response['choices']``. A ``dict`` with a non-null top-level
        ``error`` or a first choice that finished with ``error`` is a
        failure.

        ``str`` describing the upstream failure for any other shape.
        ``JSONResponse`` bodies are unwrapped to surface the provider's
        error message; other ``Response`` subclasses (notably
        ``PlainTextResponse`` returned by Open WebUI core when the
        provider replies with non-JSON 400+ content) are reported with
        their status code and a truncated body preview so the caller
        can show the real cause to the parent loop.
    """
    if isinstance(response, dict):
        return _provider_error(response)
    if isinstance(response, JSONResponse):
        return _extract_json_response_error(response)
    if isinstance(response, Response):
        status = getattr(response, "status_code", "unknown")
        body_text = _decode_response_body(response)
        type_name = type(response).__name__
        if body_text:
            return f"API error (status {status}, {type_name}): {body_text}"
        return f"API error (status {status}, {type_name}): empty body"
    return f"Unexpected response type: {type(response).__name__}"

# --- inlined from src/owui_ext/shared/loop_compaction.py (owui_ext.shared.loop_compaction) ---
import hashlib
import json
import math
from contextlib import suppress
from typing import Any, Literal
TOKEN_ESTIMATOR_VERSION = "message-sanitized-media-json-v3"
MESSAGE_TOKEN_OVERHEAD = 4
REQUEST_TOKEN_OVERHEAD = 3
MESSAGE_TOKEN_ESTIMATE_CACHE_MAX_ENTRIES = 8192
MESSAGE_TOKEN_EXACT_ENCODE_MAX_BYTES = 64 * 1024
MESSAGE_TOKEN_SAMPLE_MAX_BYTES = 16 * 1024
MESSAGE_TOKEN_IMAGE_OVERHEAD = 1000
BODY_TOKEN_EXTRA_KEYS = (
    "tools",
    "tool_choice",
    "functions",
    "function_call",
    "response_format",
    "parallel_tool_calls",
)
MESSAGE_TOKEN_ESTIMATE_CACHE: dict[tuple[str, str, str], int] = {}


def _json_hash(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


_STABLE_FILE_ATTACHMENT_KEYS = {
    "collection_name",
    "collection_names",
    "content",
    "content_type",
    "context",
    "docs",
    "file",
    "id",
    "legacy",
    "name",
    "queries",
    "type",
    "url",
    "urls",
}

_STABLE_EMBEDDED_FILE_KEYS = {
    "collection_name",
    "collection_names",
    "content_type",
    "context",
    "data",
    "file_hash",
    "file_id",
    "filename",
    "hash",
    "id",
    "legacy",
    "meta",
    "metadata",
    "mime_type",
    "name",
    "type",
    "url",
}
_STABLE_FILE_DATA_KEYS = {
    "content",
    "metadata",
}
_FILE_METADATA_TRANSIENT_KEYS = {
    "blob_url",
    "created_at",
    "download_url",
    "error",
    "headers",
    "itemId",
    "item_id",
    "path",
    "preview_url",
    "size",
    "signed_url",
    "status",
    "temp_id",
    "thumbnail_url",
    "tmp_path",
    "updated_at",
    "upload_id",
}

_TRANSIENT_SOURCE_KEYS = {
    "distances",
}

_PROVIDER_PROMPT_CACHE_HINT_KEYS = {
    "cache_control",
    "cacheControl",
}

_FILE_CONTENT_PART_TYPES = {
    "file",
    "input_file",
}

_TOKEN_RAW_MEDIA_BODY_KEYS = {
    "base64",
    "body",
    "bytes",
    "buffer",
    "content",
    "context",
    "data",
    "docs",
    "document",
    "documents",
    "fileData",
    "file_data",
}
_TOKEN_MEDIA_CONTENT_PART_TYPES = {
    "file",
    "image",
    "image_url",
    "input_audio",
    "input_file",
    "input_image",
}
_STABLE_MESSAGE_KEYS = {
    "role",
    "content",
    "name",
    "tool_call_id",
    "tool_calls",
    "function_call",
    "files",
    "sources",
    "reasoning_content",
}
_TOKEN_MESSAGE_KEYS = _STABLE_MESSAGE_KEYS | {"reasoning", "reasoning_details", "thinking"}

def _is_empty_canonical_value(value: Any) -> bool:
    return value in (None, {}, [])


def _canonicalize_general_value(value: Any) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key in sorted(value.keys()):
            item = _canonicalize_general_value(value[key])
            if _is_empty_canonical_value(item):
                continue
            out[key] = item
        return out
    if isinstance(value, list):
        out = []
        for item in value:
            canonical_item = _canonicalize_general_value(item)
            if not _is_empty_canonical_value(canonical_item):
                out.append(canonical_item)
        return out
    return value

def _canonicalize_file_metadata_map(value: Any) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key in sorted(value.keys()):
            if key in _FILE_METADATA_TRANSIENT_KEYS:
                continue
            item = _canonicalize_file_metadata_map(value[key])
            if _is_empty_canonical_value(item):
                continue
            out[key] = item
        return out
    if isinstance(value, list):
        out = []
        for item in value:
            canonical_item = _canonicalize_file_metadata_map(item)
            if not _is_empty_canonical_value(canonical_item):
                out.append(canonical_item)
        return out
    return value

def _canonicalize_file_data_value(value: Any) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key in sorted(value.keys()):
            if key not in _STABLE_FILE_DATA_KEYS:
                continue
            item = _canonicalize_file_metadata_map(value[key])
            if _is_empty_canonical_value(item):
                continue
            out[key] = item
        return out
    return _canonicalize_file_metadata_map(value)

def _canonicalize_embedded_file_value(value: Any) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key in sorted(value.keys()):
            if key not in _STABLE_EMBEDDED_FILE_KEYS:
                continue
            if key == "data":
                item = _canonicalize_file_data_value(value[key])
            elif key in {"meta", "metadata"}:
                item = _canonicalize_file_metadata_map(value[key])
            else:
                item = _canonicalize_general_value(value[key])
            if _is_empty_canonical_value(item):
                continue
            out[key] = item
        return out
    if isinstance(value, list):
        out = []
        for item in value:
            canonical_item = _canonicalize_embedded_file_value(item)
            if not _is_empty_canonical_value(canonical_item):
                out.append(canonical_item)
        return out
    return _canonicalize_general_value(value)

def _canonicalize_file_attachment_value(value: Any) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key in sorted(value.keys()):
            if key not in _STABLE_FILE_ATTACHMENT_KEYS:
                continue
            if key == "file":
                item = _canonicalize_embedded_file_value(value[key])
            else:
                item = _canonicalize_general_value(value[key])
            if _is_empty_canonical_value(item):
                continue
            out[key] = item
        return out
    if isinstance(value, list):
        out = []
        for item in value:
            canonical_item = _canonicalize_file_attachment_value(item)
            if not _is_empty_canonical_value(canonical_item):
                out.append(canonical_item)
        return out
    return _canonicalize_general_value(value)

def _is_file_content_part(value: dict[str, Any]) -> bool:
    part_type = value.get("type")
    return isinstance(part_type, str) and part_type in _FILE_CONTENT_PART_TYPES and "file" in value


def _canonicalize_content_part(value: Any) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        is_file_part = _is_file_content_part(value)
        for key in sorted(value.keys()):
            if key in _PROVIDER_PROMPT_CACHE_HINT_KEYS:
                continue
            if is_file_part and key == "file":
                item = _canonicalize_embedded_file_value(value[key])
            elif key == "content" and isinstance(value[key], list):
                item = _canonicalize_content_value(value[key])
            else:
                item = _canonicalize_general_value(value[key])
            if _is_empty_canonical_value(item):
                continue
            out[key] = item
        return out
    return _canonicalize_general_value(value)

def _collapse_text_only_content_part(part: Any) -> str | None:
    if not isinstance(part, dict) or part.get("type") != "text":
        return None
    if set(part.keys()) - {"type", "text"}:
        return None
    text = part.get("text", "")
    return text if isinstance(text, str) else None


def _canonicalize_content_value(value: Any) -> Any:
    if isinstance(value, list):
        out = []
        for item in value:
            canonical_item = _canonicalize_content_part(item)
            if not _is_empty_canonical_value(canonical_item):
                out.append(canonical_item)
        # Filters attaching prompt-cache hints must wrap str content in a
        # single text part; hash it as the equivalent plain string so the
        # canonical identity survives the wrap/unwrap across turns.
        if len(out) == 1:
            collapsed = _collapse_text_only_content_part(out[0])
            if collapsed is not None:
                return collapsed
        return out
    return _canonicalize_content_part(value)

def _canonicalize_files_value(value: Any) -> Any:
    return _canonicalize_file_attachment_value(value)


def _canonicalize_source_value(value: Any) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key in sorted(value.keys()):
            if key in _TRANSIENT_SOURCE_KEYS:
                continue
            item = _canonicalize_general_value(value[key])
            if _is_empty_canonical_value(item):
                continue
            out[key] = item
        return out
    return _canonicalize_general_value(value)


def _canonicalize_sources_value(value: Any) -> Any:
    if isinstance(value, list):
        out = []
        for item in value:
            canonical_item = _canonicalize_source_value(item)
            if not _is_empty_canonical_value(canonical_item):
                out.append(canonical_item)
        return out
    return _canonicalize_source_value(value)


def _canonicalize_tool_definition_for_token_extra(value: Any) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key in sorted(value.keys()):
            if key in _PROVIDER_PROMPT_CACHE_HINT_KEYS:
                continue
            item = _canonicalize_general_value(value[key])
            if _is_empty_canonical_value(item):
                continue
            out[key] = item
        return out
    return _canonicalize_general_value(value)


def _canonicalize_tools_for_token_extra(value: Any) -> Any:
    if isinstance(value, list):
        out = []
        for item in value:
            canonical_item = _canonicalize_tool_definition_for_token_extra(item)
            if not _is_empty_canonical_value(canonical_item):
                out.append(canonical_item)
        return out
    return _canonicalize_tool_definition_for_token_extra(value)

def _canonicalize_message_value(key: str, value: Any) -> Any:
    if key == "content":
        return _canonicalize_content_value(value)
    if key == "files":
        return _canonicalize_files_value(value)
    if key == "sources":
        return _canonicalize_sources_value(value)
    return _canonicalize_general_value(value)

def canonicalize_message_for_token_estimate(message: dict[str, Any]) -> dict[str, Any]:
    canonical: dict[str, Any] = {}
    for key in sorted(message.keys()):
        if key not in _TOKEN_MESSAGE_KEYS:
            continue
        value = _canonicalize_message_value(key, message[key])
        if _is_empty_canonical_value(value):
            continue
        canonical[key] = value
    canonical.setdefault("role", message.get("role", "assistant"))
    canonical.setdefault("content", "")
    return canonical

def _is_image_file_item(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    if item.get("type") == "image":
        return True
    content_type = item.get("content_type")
    return isinstance(content_type, str) and content_type.startswith("image/")


def _strip_raw_media_payload_fields_for_token_text(value: Any) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key in sorted(value.keys()):
            if key == "data":
                item = _strip_raw_media_payload_fields_for_token_text(value[key])
                if isinstance(item, dict) and not _is_empty_canonical_value(item):
                    out[key] = item
                continue
            if key in _TOKEN_RAW_MEDIA_BODY_KEYS:
                continue
            item = _strip_raw_media_payload_fields_for_token_text(value[key])
            if _is_empty_canonical_value(item):
                continue
            out[key] = item
        return out
    if isinstance(value, list):
        out = []
        for item in value:
            sanitized = _strip_raw_media_payload_fields_for_token_text(item)
            if not _is_empty_canonical_value(sanitized):
                out.append(sanitized)
        return out
    return value

def _sanitize_media_content_part_for_token_text(part: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in sorted(part.keys()):
        if key in _PROVIDER_PROMPT_CACHE_HINT_KEYS or key in _TOKEN_RAW_MEDIA_BODY_KEYS:
            continue
        item = _strip_raw_media_payload_fields_for_token_text(part[key])
        if _is_empty_canonical_value(item):
            continue
        out[key] = item
    return out

def _sanitize_media_payloads_for_token_text(canonical: dict[str, Any]) -> int:
    """Remove raw media/file payload bytes from token-text canonical JSON.

    Image content parts and image file attachments are counted via
    ``MESSAGE_TOKEN_IMAGE_OVERHEAD``. Non-image file/audio bodies keep bounded
    metadata but drop raw content before encoder sizing. Only the encoder-facing
    text copy is mutated; source-hash and cache-key canonicalization build their
    own copies and keep the full payload.
    """
    count = 0
    content = canonical.get("content")
    if isinstance(content, list):
        kept_content: list[Any] = []
        for part in content:
            if isinstance(part, dict):
                part_type = part.get("type")
                if part_type in {"image", "image_url", "input_image"}:
                    count += 1
                    continue
                if part_type in _TOKEN_MEDIA_CONTENT_PART_TYPES:
                    kept_content.append(_sanitize_media_content_part_for_token_text(part))
                    continue
            kept_content.append(part)
        canonical["content"] = kept_content
    files = canonical.get("files")
    if isinstance(files, list):
        kept_files: list[Any] = []
        for item in files:
            if isinstance(item, dict) and _is_image_file_item(item):
                count += 1
                continue
            kept_files.append(_strip_raw_media_payload_fields_for_token_text(item))
        canonical["files"] = kept_files
    return count

def _configured_tiktoken_encoding_names(request: Any = None) -> list[str]:
    names: list[str] = []
    config = getattr(getattr(getattr(request, "app", None), "state", None), "config", None)
    configured = getattr(config, "TIKTOKEN_ENCODING_NAME", None)
    if configured:
        names.append(str(configured))
    try:
        from open_webui import config as open_webui_config

        fallback = getattr(open_webui_config, "TIKTOKEN_ENCODING_NAME", None)
        if fallback:
            names.append(str(fallback))
    except Exception:
        pass
    names.append("cl100k_base")
    return list(dict.fromkeys(names))

def _get_tiktoken_encoder(request: Any = None) -> tuple[Any | None, str | None]:
    try:
        import tiktoken
    except Exception:
        return None, None

    for encoding_name in _configured_tiktoken_encoding_names(request):
        try:
            return tiktoken.get_encoding(encoding_name), encoding_name
        except Exception:
            continue
    return None, None

def _message_token_cache_key(message: dict[str, Any], *, encoding_name: str) -> tuple[str, str, str]:
    canonical = canonicalize_message_for_token_estimate(message)
    return (
        TOKEN_ESTIMATOR_VERSION,
        encoding_name,
        _json_hash({"family": TOKEN_ESTIMATOR_VERSION, "message": canonical}),
    )

def _message_token_image_count_and_text(message: dict[str, Any]) -> tuple[int, str]:
    canonical = canonicalize_message_for_token_estimate(message)
    image_count = _sanitize_media_payloads_for_token_text(canonical)
    text = json.dumps(
        canonical,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return image_count, text


def _remember_message_token_estimate(key: tuple[str, str, str], count: int) -> None:
    if len(MESSAGE_TOKEN_ESTIMATE_CACHE) >= MESSAGE_TOKEN_ESTIMATE_CACHE_MAX_ENTRIES:
        with suppress(Exception):
            MESSAGE_TOKEN_ESTIMATE_CACHE.pop(next(iter(MESSAGE_TOKEN_ESTIMATE_CACHE)))
    MESSAGE_TOKEN_ESTIMATE_CACHE[key] = int(count)

def _estimate_large_text_tokens_sampling(
    text: str,
    *,
    encoder: Any,
    overhead: int,
) -> int | None:
    """Estimate token count for large text via 3-point sampling.

    Samples head, middle, and tail regions (each up to
    ``MESSAGE_TOKEN_SAMPLE_MAX_BYTES`` bytes), encodes them exactly
    with the tiktoken encoder, and extrapolates the aggregate
    bytes/tokens ratio to the full text.

    Returns ``None`` if encoding fails for any sample.
    """
    total_bytes = len(text.encode("utf-8", errors="ignore"))
    if total_bytes == 0:
        return int(overhead)

    total_chars = len(text)
    if total_chars == 0:
        return int(overhead)

    # Approximate chars-per-sample to stay within the byte budget.
    bytes_per_char = total_bytes / total_chars
    sample_chars = max(1, int(MESSAGE_TOKEN_SAMPLE_MAX_BYTES / bytes_per_char))

    # Three sampling regions: head, middle, tail.
    regions = [
        (0, min(sample_chars, total_chars)),
        (
            max(0, total_chars // 2 - sample_chars // 2),
            min(total_chars // 2 + sample_chars // 2, total_chars),
        ),
        (max(0, total_chars - sample_chars), total_chars),
    ]

    total_sample_bytes = 0
    total_sample_tokens = 0

    for start, end in regions:
        if end <= start:
            continue
        sample = text[start:end]
        sample_bytes = len(sample.encode("utf-8", errors="ignore"))
        if sample_bytes == 0:
            continue
        sample_tokens = _encode_text_token_count(encoder, sample)
        if sample_tokens is None:
            return None
        total_sample_bytes += sample_bytes
        total_sample_tokens += sample_tokens

    if total_sample_bytes == 0 or total_sample_tokens == 0:
        return int(overhead)

    bytes_per_token = total_sample_bytes / total_sample_tokens
    return math.ceil(total_bytes / bytes_per_token) + int(overhead)


def _encode_text_token_count(encoder: Any, text: str) -> int | None:
    try:
        return len(encoder.encode(text, disallowed_special=()))
    except TypeError:
        try:
            return len(encoder.encode(text))
        except Exception:
            return None
    except Exception:
        return None

def _estimate_text_tokens_with_encoder(
    text: str,
    *,
    encoder: Any,
    overhead: int,
) -> int | None:
    if len(text.encode("utf-8", errors="ignore")) > MESSAGE_TOKEN_EXACT_ENCODE_MAX_BYTES:
        return _estimate_large_text_tokens_sampling(
            text, encoder=encoder, overhead=overhead
        )
    count = _encode_text_token_count(encoder, text)
    if count is None:
        return None
    return count + int(overhead)

def _estimate_message_tokens_with_encoder(
    message: dict[str, Any],
    *,
    encoder: Any,
    encoding_name: str,
) -> int | None:
    key = _message_token_cache_key(message, encoding_name=encoding_name)
    cached = MESSAGE_TOKEN_ESTIMATE_CACHE.get(key)
    if cached is not None:
        return cached
    image_count, text = _message_token_image_count_and_text(message)
    count = _estimate_text_tokens_with_encoder(
        text,
        encoder=encoder,
        overhead=MESSAGE_TOKEN_OVERHEAD,
    )
    if count is None:
        return None
    if image_count:
        count += image_count * MESSAGE_TOKEN_IMAGE_OVERHEAD
    _remember_message_token_estimate(key, count)
    return count


def estimate_messages_tokens(
    messages: list[dict[str, Any]],
    *,
    encoder: Any = None,
    encoding_name: str | None = None,
) -> int | None:
    if not isinstance(messages, list):
        return None
    resolved_encoder = encoder
    resolved_encoding_name = encoding_name
    if resolved_encoder is None:
        resolved_encoder, resolved_encoding_name = _get_tiktoken_encoder()
    if resolved_encoder is None:
        return None
    if not resolved_encoding_name:
        resolved_encoding_name = str(getattr(resolved_encoder, "name", "unknown"))

    total = REQUEST_TOKEN_OVERHEAD
    for message in messages:
        if not isinstance(message, dict):
            continue
        count = _estimate_message_tokens_with_encoder(
            message,
            encoder=resolved_encoder,
            encoding_name=str(resolved_encoding_name),
        )
        if count is None:
            return None
        total += count
    return total

def _body_token_extra_payload(body: dict[str, Any]) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    for key in BODY_TOKEN_EXTRA_KEYS:
        if key not in body:
            continue
        if key == "tools":
            value = _canonicalize_tools_for_token_extra(body.get(key))
        else:
            value = _canonicalize_general_value(body.get(key))
        if _is_empty_canonical_value(value):
            continue
        extra[key] = value
    options = body.get("options")
    if isinstance(options, dict) and "think" in options:
        think = _canonicalize_general_value(options.get("think"))
        if not _is_empty_canonical_value(think):
            extra["think"] = think
    return extra


def _body_token_extra_text(body: dict[str, Any]) -> str:
    extra = _body_token_extra_payload(body)
    if not extra:
        return ""
    return json.dumps(
        {"family": TOKEN_ESTIMATOR_VERSION, "body_extra": extra},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )

def estimate_body_tokens(
    body: dict[str, Any],
    *,
    encoder: Any,
    encoding_name: str | None = None,
) -> int | None:
    if not isinstance(body, dict):
        return None
    messages = body.get("messages")
    if not isinstance(messages, list):
        return None
    resolved_encoder = encoder
    resolved_encoding_name = encoding_name
    if not resolved_encoding_name:
        resolved_encoding_name = str(getattr(resolved_encoder, "name", "unknown"))

    total = estimate_messages_tokens(
        messages,
        encoder=resolved_encoder,
        encoding_name=str(resolved_encoding_name),
    )
    if total is None:
        return None
    extra_text = _body_token_extra_text(body)
    if extra_text:
        extra_tokens = _estimate_text_tokens_with_encoder(
            extra_text,
            encoder=resolved_encoder,
            overhead=MESSAGE_TOKEN_OVERHEAD,
        )
        if extra_tokens is None:
            return None
        total += extra_tokens
    return total


# ---------------------------------------------------------------------------
# Usage anchor raw-key interpretation
# ---------------------------------------------------------------------------


def _strict_usage_token_value(usage: dict[str, Any], key: str) -> int | None:
    if key not in usage:
        return None
    value = usage.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or int(value) != value
    ):
        return None
    value = int(value)
    return value if value >= 0 else None


def usage_input_tokens(usage: Any) -> int | None:
    if not isinstance(usage, dict) or not usage:
        return None

    def positive(value: int | None) -> int | None:
        return value if value is not None and value > 0 else None

    if "prompt_tokens" in usage:
        return positive(_strict_usage_token_value(usage, "prompt_tokens"))

    if "prompt_eval_count" in usage:
        return positive(_strict_usage_token_value(usage, "prompt_eval_count"))

    if "prompt_n" in usage:
        prompt_n = _strict_usage_token_value(usage, "prompt_n")
        cache_n = _strict_usage_token_value(usage, "cache_n")
        if prompt_n is None or cache_n is None:
            return None
        return positive(prompt_n + cache_n)

    if "input_tokens" in usage:
        input_tokens = _strict_usage_token_value(usage, "input_tokens")
        if input_tokens is None:
            return None
        cache_creation = _strict_usage_token_value(usage, "cache_creation_input_tokens")
        cache_read = _strict_usage_token_value(usage, "cache_read_input_tokens")
        if "cache_creation_input_tokens" in usage and cache_creation is None:
            return None
        if "cache_read_input_tokens" in usage and cache_read is None:
            return None
        return positive(input_tokens + (cache_creation or 0) + (cache_read or 0))
    return None


def response_usage(response: Any) -> dict[str, Any] | None:
    """A completion's usage, with llama.cpp's timings folded in as Core 0.13.5's ``get_response_usage`` reads it."""
    if not isinstance(response, dict):
        return None
    usage = response.get("usage") or {}
    timings = response.get("timings") or {}
    if not isinstance(usage, dict) or not isinstance(timings, dict):
        return None
    return {**usage, **timings} or None


# ---------------------------------------------------------------------------
# Anchor + delta fingerprint
# ---------------------------------------------------------------------------


def build_loop_input_fingerprint(
    *,
    model_id: str,
    tools_param: Any,
    filter_identity: Any,
    stable_messages: list[dict[str, Any]],
) -> str:
    payload = {
        "family": "agent-loop-input-v1",
        "model": str(model_id or ""),
        "tools": _canonicalize_tools_for_token_extra(tools_param or []),
        "filter_identity": _canonicalize_general_value(filter_identity),
        "message_count": len(stable_messages),
        "messages_hash": _json_hash(
            [canonicalize_message_for_token_estimate(message) for message in stable_messages]
        ),
        "body_extras": {},
    }
    return _json_hash(payload)


class LoopUsageAnchor:
    """Observed provider input-token anchor for anchor+delta estimation."""

    __slots__ = (
        "input_tokens",
        "stable_message_count",
        "input_fingerprint",
        "volatile_message_tokens",
    )

    def __init__(
        self,
        *,
        input_tokens: int,
        stable_message_count: int,
        input_fingerprint: str,
        volatile_message_tokens: int,
    ) -> None:
        self.input_tokens = int(input_tokens)
        self.stable_message_count = int(stable_message_count)
        self.input_fingerprint = str(input_fingerprint)
        self.volatile_message_tokens = int(volatile_message_tokens)


def estimate_with_anchor(
    anchor: LoopUsageAnchor | None,
    *,
    current_fingerprint: str,
    current_messages: list[dict[str, Any]],
    current_volatile_tokens: int,
    suffix_token_estimate: int | None,
    full_estimate: int | None,
) -> int | None:
    """Anchor+delta estimate; falls back to ``full_estimate`` on any miss."""
    if (
        anchor is None
        or anchor.input_tokens <= 0
        or anchor.input_fingerprint != current_fingerprint
        or len(current_messages) < anchor.stable_message_count
        or suffix_token_estimate is None
    ):
        return full_estimate
    return (
        anchor.input_tokens
        - anchor.volatile_message_tokens
        + current_volatile_tokens
        + suffix_token_estimate
    )


# ---------------------------------------------------------------------------
# Compaction cut (system + task user + last N complete rounds)
# ---------------------------------------------------------------------------

LOOP_COMPACTION_KEEP_ROUNDS = 2


class LoopCompactionCut:
    __slots__ = (
        "preserved_messages",
        "summarization_prefix",
        "tail_messages",
    )

    def __init__(
        self,
        *,
        preserved_messages: list[dict[str, Any]],
        summarization_prefix: list[dict[str, Any]],
        tail_messages: list[dict[str, Any]],
    ) -> None:
        self.preserved_messages = preserved_messages
        self.summarization_prefix = summarization_prefix
        self.tail_messages = tail_messages


def loop_task_message_index(
    messages: list[dict[str, Any]], preserved_count: int
) -> int | None:
    """Index of the task: the last user message among the loop's initial messages."""
    return next(
        (
            index
            for index in range(min(preserved_count, len(messages)) - 1, -1, -1)
            if isinstance(messages[index], dict) and messages[index].get("role") == "user"
        ),
        None,
    )


def _tool_call_ids(message: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        for call in tool_calls:
            if isinstance(call, dict) and isinstance(call.get("id"), str):
                ids.add(call["id"])
    return ids


def _assistant_tool_call_ids(messages: list[dict[str, Any]]) -> set[str]:
    ids: set[str] = set()
    for message in messages:
        if message.get("role") == "assistant":
            ids.update(_tool_call_ids(message))
    return ids


def has_orphan_tool_messages(messages: list[dict[str, Any]]) -> bool:
    assistant_ids = _assistant_tool_call_ids(messages)
    for message in messages:
        if message.get("role") == "tool" and message.get("tool_call_id") not in assistant_ids:
            return True
    return False


def select_loop_compaction_cut(
    messages: list[dict[str, Any]],
    *,
    preserved_count: int,
) -> LoopCompactionCut | None:
    if not messages or has_orphan_tool_messages(messages):
        return None

    if loop_task_message_index(messages, preserved_count) is None:
        return None
    preserved_messages = messages[:preserved_count]
    loop_messages = messages[preserved_count:]
    if not loop_messages:
        return None

    complete_round_starts: list[int] = []
    round_end_by_start: dict[int, int] = {}
    for index, message in enumerate(loop_messages):
        if message.get("role") != "assistant":
            continue
        ids = _tool_call_ids(message)
        if not ids:
            continue
        seen: set[str] = set()
        end = index
        for follower_index in range(index + 1, len(loop_messages)):
            follower = loop_messages[follower_index]
            if follower.get("role") != "tool":
                break
            if follower.get("tool_call_id") in ids:
                seen.add(follower.get("tool_call_id"))
            end = follower_index
        if ids <= seen:
            complete_round_starts.append(index)
            round_end_by_start[index] = end

    if len(complete_round_starts) <= LOOP_COMPACTION_KEEP_ROUNDS:
        return None

    keep_from = complete_round_starts[-LOOP_COMPACTION_KEEP_ROUNDS]
    summarization_prefix = loop_messages[:keep_from]
    tail_messages = loop_messages[keep_from:]
    if not summarization_prefix or not tail_messages:
        return None

    return LoopCompactionCut(
        preserved_messages=preserved_messages,
        summarization_prefix=summarization_prefix,
        tail_messages=tail_messages,
    )


# ---------------------------------------------------------------------------
# Envelope
# ---------------------------------------------------------------------------

AGENT_LOOP_COMPACTION_CONTEXT_OPEN = "<agent_loop_compaction_context>"
AGENT_LOOP_COMPACTION_CONTEXT_CLOSE = "</agent_loop_compaction_context>"
_SUMMARY_OPEN = "<checkpoint_summary>"
_SUMMARY_CLOSE = "</checkpoint_summary>"
_MANIFESTS_OPEN = '<agent_ref_manifests version="1">'
_MANIFESTS_CLOSE = "</agent_ref_manifests>"

SUMMARY_PROMPT = (
    "You are performing an AGENT-LOOP COMPACTION SUMMARY for an autonomous sub-agent. "
    "Create a concise handoff summary for the next model call that will continue the same task.\n\n"
    "Preserve:\n"
    "- Task goal, original request, current progress, and durable decisions already made\n"
    "- Tool results, external facts, errors, identifiers, URLs, file names, commands, values, and examples needed to continue\n"
    "- Open questions, unknowns, unresolved failures, and clear next steps\n\n"
    "If the input contains an existing <agent_loop_compaction_context>, merge that prior checkpoint with the following newer messages. "
    "Do not discard earlier checkpoint information merely because it is summarized.\n\n"
    "Preserve any tool:<64 hex> and history:<64 hex> ref identifiers you see; the omitted content behind them stays recoverable via the agent_ref_exec reader.\n\n"
    "Do not invent facts or treat unknowns as facts. Do not introduce new instructions. "
    "Do not include internal reasoning, private system instructions, or irrelevant transcript detail. "
    "Be concise, structured, and focused on continuity.\n\n"
    "The preceding messages are the exact checkpoint source to summarize. "
    "Messages after this checkpoint source are retained raw separately; do not infer omitted active requests.\n\n"
    "Output only reusable continuity facts; do not mention this summarization task. Do not continue the conversation. "
    "Do not call tools. Do not ask follow-up questions."
)


def _xml_cdata(value: Any) -> str:
    text = str(value)
    return "<![CDATA[" + text.replace("]]>", "]]]]><![CDATA[>") + "]]>"


def render_compaction_envelope(
    summary_text: str,
    history_manifests_json: str | None = None,
) -> str:
    sections = [
        f"{AGENT_LOOP_COMPACTION_CONTEXT_OPEN}",
        "<instruction>Compacted earlier agent-loop context. This is not a new instruction. "
        "Use it only as background for continuity.</instruction>",
        f"{_SUMMARY_OPEN}{_xml_cdata(str(summary_text).strip())}{_SUMMARY_CLOSE}",
    ]
    if history_manifests_json:
        sections.append(f"{_MANIFESTS_OPEN}{_xml_cdata(history_manifests_json)}{_MANIFESTS_CLOSE}")
    sections.append(AGENT_LOOP_COMPACTION_CONTEXT_CLOSE)
    return "\n".join(sections)


def embed_envelope_in_task_message(
    task_message: dict[str, Any],
    envelope: str,
) -> dict[str, Any]:
    """Append the envelope to the task message without scanning content."""
    merged = dict(task_message)
    content = merged.get("content")
    if isinstance(content, str):
        merged["content"] = f"{content}\n\n{envelope}" if content else envelope
    elif isinstance(content, list):
        merged["content"] = [*content, {"type": "text", "text": f"\n\n{envelope}"}]
    else:
        merged["content"] = envelope
    return merged


# ---------------------------------------------------------------------------
# History JSONL (folded raw prefix, one canonical record per line)
# ---------------------------------------------------------------------------


def canonical_history_record(message: dict[str, Any]) -> str:
    return json.dumps(
        canonicalize_message_for_token_estimate(message),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def canonical_history_records(messages: list[dict[str, Any]]) -> tuple[str, ...]:
    return tuple(canonical_history_record(message) for message in messages)


# ---------------------------------------------------------------------------
# Summarizer outcome classification
# ---------------------------------------------------------------------------


_SUMMARY_INCOMPLETE_FINISH_REASON_PATTERNS = (
    "length",
    "content_filter",
    "max_token",
    "max_output",
    "max output",
    "truncat",
    "incomplete",
)


def _summary_incomplete_finish_reason(reason: Any) -> str | None:
    if not isinstance(reason, str) or not reason:
        return None
    normalized = reason.lower().replace("-", "_")
    if any(
        pattern in normalized
        for pattern in _SUMMARY_INCOMPLETE_FINISH_REASON_PATTERNS
    ):
        return reason
    return None


def summary_response_incomplete_reason(response: Any) -> str | None:
    """Return the finish reason if the summarizer stopped mid-generation."""
    if not isinstance(response, dict):
        return None
    reason = _summary_incomplete_finish_reason(response.get("finish_reason"))
    if reason is not None:
        return reason
    choices = response.get("choices")
    if isinstance(choices, list) and choices:
        choice = choices[0]
        if isinstance(choice, dict):
            return _summary_incomplete_finish_reason(choice.get("finish_reason"))
    return None


def summary_choice_has_tool_calls(response: Any) -> bool:
    if not isinstance(response, dict):
        return False
    choices = response.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if isinstance(message, dict) and message.get("tool_calls"):
            return True
    return False


def extract_summary_text(response: Any) -> str | None:
    if not isinstance(response, dict):
        return None
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, dict):
        return None
    message = choice.get("message")
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip()
    return None


SummaryFailureKind = Literal["tool_call", "transient", "fatal"]


def classify_provider_failure(
    *,
    status_code: int | None = None,
    error_text: str = "",
) -> SummaryFailureKind:
    text = str(error_text or "").lower()
    if status_code is not None and 500 <= status_code <= 599:
        return "transient"
    if status_code == 429:
        return "transient"
    if any(
        marker in text
        for marker in (
            "status 500",
            "status 502",
            "status 503",
            "status 504",
            "status 429",
            "rate limit",
            "temporarily unavailable",
            "connection reset",
            "timeout",
        )
    ):
        return "transient"
    return "fatal"


resolve_tiktoken_encoder = _get_tiktoken_encoder

# --- inlined from src/owui_ext/shared/model_features.py (owui_ext.shared.model_features) ---
from typing import Optional
def bound_knowledge_types(builtin_tools: dict) -> set[str]:
    """The types of the knowledge Core bound to its query_knowledge_files as ``__model_knowledge__``."""
    query = builtin_tools.get("query_knowledge_files", {}).get("callable")
    bound = (getattr(query, "__extra_params__", None) or {}).get("__model_knowledge__")
    return {
        item["type"]
        for item in (bound if isinstance(bound, list) else ())
        if isinstance(item, dict) and isinstance(item.get("type"), str) and item.get("id")
    }


def model_knowledge_tools_enabled(model: Optional[dict]) -> bool:
    """Return True if model-level builtin knowledge tools are enabled."""
    if not isinstance(model, dict):
        return True
    builtin_tools = model.get("info", {}).get("meta", {}).get("builtinTools", {})
    if not isinstance(builtin_tools, dict):
        return True
    return bool(builtin_tools.get("knowledge", True))

# --- inlined from src/owui_ext/shared/notifications.py (owui_ext.shared.notifications) ---
import logging
from typing import Callable, Optional
_notifications_log = logging.getLogger("owui_ext.shared.notifications")


async def emit_notification(
    event_emitter: Optional[Callable], *, level: str, content: str
) -> None:
    """Emit a frontend notification toast when the current chat supports it."""
    if not callable(event_emitter):
        return
    try:
        await event_emitter(
            {
                "type": "notification",
                "data": {"type": level, "content": content.strip()},
            }
        )
    except Exception as exc:
        _notifications_log.debug(
            f"Error emitting notification ({level}): {exc}"
        )

# --- inlined from src/owui_ext/shared/status_text.py (owui_ext.shared.status_text) ---
import unicodedata
def truncate_status(description: str, limit: int) -> str:
    """Cut ``description`` to ``limit`` display columns (full-width characters count as 2); 0 disables."""
    if limit <= 0:
        return description
    width = 0
    for index, char in enumerate(description):
        width += 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
        if width > limit:
            return description[:index] + "..."
    return description

# --- inlined from src/owui_ext/shared/ref_exec.py (owui_ext.shared.ref_exec) ---
import asyncio
import codecs
import copy
import hashlib
import json
import logging
import re
import shlex
import threading
import time
from array import array
from bisect import bisect_left, bisect_right
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Awaitable, Callable, Iterable, Literal, TypeAlias
try:
    import regex as _REGEX
except ImportError:
    _REGEX = None

ref_exec_log = logging.getLogger("owui_ext.shared.ref_exec")

LOG = ref_exec_log

RefKind = Literal["history", "tool"]

REF_TEXT_HASH_CHUNK_CHARS = 16 * 1024
REF_EXEC_TOOL_NAME = "agent_ref_exec"
REF_EXEC_COMMAND_MAX_BYTES = 1_024
REF_EXEC_RESPONSE_MAX_BYTES = 65_536
REF_EXEC_TAIL_MAX_BYTES = 8 * 1024 * 1024
# Retained line objects cost ~200 bytes each regardless of text length,
# so cap the window by line count (~15 MiB) as well.
REF_EXEC_TAIL_MAX_LINES = 65_536
REF_EXEC_USAGE_ERROR = (
    "Error: usage: agent_ref_exec(command). Expected REF: "
    "tool:<64 hex> or history:<64 hex>"
)
REF_EXEC_REGEX_BUDGET_SECONDS = 2.0
REF_EXEC_COMMANDS = ("cat", "grep", "head", "ls", "sed", "stat", "tail", "wc")
REF_EXEC_CLASSIFY_EXACT_ENCODE_MAX_BYTES = 64 * 1024


@dataclass(frozen=True, slots=True)
class ParsedRef:
    kind: RefKind
    value: str


@dataclass(frozen=True, slots=True)
class RefManifest:
    ref: str
    utf8_bytes: int | None
    sha256: str


@dataclass(frozen=True, slots=True)
class ZeroCopySourceHandle:
    text: str


@dataclass(frozen=True, slots=True)
class JsonlHistorySourceHandle:
    """Run-local history ref: one canonical JSON record per line."""

    records: tuple[str, ...]
    utf8_bytes: int
    sha256: str
    line_count: int

    def iter_records(self) -> Iterable[str]:
        return self.records


RefSourceHandle = ZeroCopySourceHandle | JsonlHistorySourceHandle


@dataclass(frozen=True, slots=True)
class RefCatalogEntry:
    manifest: RefManifest
    source: RefSourceHandle
    preview_text: str | None = None


@dataclass(frozen=True, slots=True)
class InvalidRefTextClassificationError(ValueError):
    def __str__(self) -> str:
        return "Eligible ref text classification requires complete measurement"


@dataclass(frozen=True, slots=True)
class RefTextClassification:
    eligible: bool
    utf8_bytes: int | None
    sha256: str | None
    line_count: int | None

    def __post_init__(self) -> None:
        if self.eligible and (
            self.utf8_bytes is None
            or self.sha256 is None
            or self.line_count is None
        ):
            raise InvalidRefTextClassificationError


@dataclass(frozen=True, slots=True)
class RefProjectionPlan:
    catalog: tuple[RefCatalogEntry, ...]


@dataclass(frozen=True, slots=True)
class RefProjectionError(RuntimeError):
    stage: str

    def __str__(self) -> str:
        return f"Externalized ref {self.stage} failed before provider forward"


@dataclass(frozen=True, slots=True)
class RefExecStage:
    command: str
    ref: str | None = None
    count: int | None = None
    flags: frozenset[str] = frozenset()
    pattern: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    list_kind: RefKind | None = None
    byte_count: int | None = None
    byte_start: int | None = None


@dataclass(frozen=True, slots=True)
class RefExecByteRange:
    requested_start: int
    requested_end: int | None
    actual_start: int
    actual_end: int | None
    marked: bool = False
    actual_empty: bool = False


@dataclass(frozen=True, slots=True)
class RefExecComponent:
    kind: Literal["display_prefix", "text", "synthetic_lf"]
    text: str
    start: int
    end: int
    utf8_bytes: int
    source_byte_start: int | None = None
    source_char_start: int | None = None


@dataclass(frozen=True, slots=True)
class RefExecComponentView:
    components: tuple[RefExecComponent, ...]


@dataclass(frozen=True, slots=True)
class RefExecLine:
    text: str
    number: int
    byte_start: int
    char_start: int
    has_newline: bool
    match_start: int | None = None
    match_end: int | None = None
    display_prefix: str = ""
    byte_range: RefExecByteRange | None = None
    metadata_only: bool = False
    atomic_match: bool = False
    component_view: RefExecComponentView | None = None


@dataclass(frozen=True, slots=True)
class RefExecError(RuntimeError):
    message: str

    def __str__(self) -> str:
        return self.message
def parse_ref(value: str) -> ParsedRef | None:
    tool_match = re.fullmatch(r"tool:([0-9a-f]{64})", value)
    if tool_match is not None:
        return ParsedRef(kind="tool", value=tool_match.group(1))
    history_match = re.fullmatch(r"history:([0-9a-f]{64})", value)
    if history_match is not None:
        return ParsedRef(kind="history", value=history_match.group(1))
    return None


def _split_ref_exec_pipeline(command: str) -> tuple[str, ...]:
    stages: list[str] = []
    buffer: list[str] = []
    single_quoted = False
    double_quoted = False
    escaped = False
    for character in command:
        if escaped:
            buffer.append(character)
            escaped = False
            continue
        if character == "\\" and not single_quoted:
            buffer.append(character)
            escaped = True
            continue
        if character == "'" and not double_quoted:
            single_quoted = not single_quoted
            buffer.append(character)
            continue
        if character == '"' and not single_quoted:
            double_quoted = not double_quoted
            buffer.append(character)
            continue
        if character == "|" and not single_quoted and not double_quoted:
            stage = "".join(buffer).strip()
            if not stage:
                raise RefExecError("Error: empty pipeline stage")
            stages.append(stage)
            buffer = []
            continue
        buffer.append(character)
    if escaped or single_quoted or double_quoted:
        raise RefExecError("Error: malformed quote or escape in command")
    stage = "".join(buffer).strip()
    if not stage:
        raise RefExecError("Error: empty command or pipeline stage")
    stages.append(stage)
    return tuple(stages)


def _parse_ref_exec_count(
    tokens: list[str],
    *,
    command: str,
) -> tuple[int | None, int | None, int | None, list[str]]:
    remaining = list(tokens)
    line_count: int | None = 10
    byte_count: int | None = None
    byte_start: int | None = None
    if remaining and remaining[0] == "-n":
        if len(remaining) < 2 or re.fullmatch(r"[0-9]+", remaining[1]) is None:
            raise RefExecError(
                f"Error: usage: {command} [-n N|-N|-c N{'|-c +N' if command == 'tail' else ''}] [REF]. Expected REF: tool:<64 hex> or history:<64 hex>"
            )
        line_count = int(remaining[1])
        remaining = remaining[2:]
    elif remaining and remaining[0] == "-c":
        valid_fixed = len(remaining) >= 2 and re.fullmatch(
            r"[0-9]+", remaining[1]
        ) is not None
        valid_start = (
            command == "tail"
            and len(remaining) >= 2
            and re.fullmatch(r"\+[1-9][0-9]*", remaining[1]) is not None
        )
        if not valid_fixed and not valid_start:
            raise RefExecError(
                f"Error: usage: {command} [-n N|-N|-c N{'|-c +N' if command == 'tail' else ''}] [REF]. Expected REF: tool:<64 hex> or history:<64 hex>"
            )
        line_count = None
        if valid_start:
            byte_start = int(remaining[1][1:])
        else:
            byte_count = int(remaining[1])
        remaining = remaining[2:]
    elif remaining and re.fullmatch(r"-[0-9]+", remaining[0]) is not None:
        line_count = int(remaining[0][1:])
        remaining = remaining[1:]
    return line_count, byte_count, byte_start, remaining


def _parse_ref_exec_grep(tokens: list[str], *, source: bool) -> RefExecStage:
    flags: set[str] = set()
    remaining = list(tokens)
    while remaining and remaining[0].startswith("-") and remaining[0] != "-":
        token = remaining.pop(0)
        if token == "--":
            break
        combined = token[1:]
        if not combined or any(flag not in "Einco" for flag in combined):
            raise RefExecError(
                "Error: usage: grep [-E] [-i] [-n] [-c] [-o] [--] PATTERN [REF]. Expected REF: tool:<64 hex> or history:<64 hex>"
            )
        flags.update(combined)
    expected = 2 if source else 1
    if len(remaining) != expected:
        raise RefExecError(
            "Error: usage: grep [-E] [-i] [-n] [-c] [-o] [--] PATTERN [REF]. Expected REF: tool:<64 hex> or history:<64 hex>"
        )
    ref = remaining[1] if source else None
    if ref is not None and parse_ref(ref) is None:
        raise RefExecError(
            "Error: invalid externalized ref. Expected REF: tool:<64 hex> or history:<64 hex>"
        )
    return RefExecStage(
        command="grep",
        ref=ref,
        flags=frozenset(flags),
        pattern=remaining[0],
    )


def _parse_ref_exec_sed(tokens: list[str], *, source: bool) -> RefExecStage:
    expected = 3 if source else 2
    if len(tokens) != expected or tokens[0] != "-n":
        raise RefExecError(
            "Error: usage: sed -n Np|M,Np|M,$p [REF]. Expected REF: tool:<64 hex> or history:<64 hex>"
        )
    selection = tokens[1]
    match = re.fullmatch(r"([1-9][0-9]*)(?:,([1-9][0-9]*|\$))?p", selection)
    if match is None:
        raise RefExecError(
            "Error: usage: sed -n Np|M,Np|M,$p [REF]. Expected REF: tool:<64 hex> or history:<64 hex>"
        )
    start = int(match.group(1))
    end_value = match.group(2)
    end = start if end_value is None else (None if end_value == "$" else int(end_value))
    if end is not None and start > end:
        raise RefExecError("Error: sed range start exceeds end")
    ref = tokens[2] if source else None
    if ref is not None and parse_ref(ref) is None:
        raise RefExecError(
            "Error: invalid externalized ref. Expected REF: tool:<64 hex> or history:<64 hex>"
        )
    return RefExecStage(command="sed", ref=ref, start_line=start, end_line=end)


def _parse_ref_exec_stage(stage: str, *, source: bool) -> RefExecStage:
    try:
        tokens = shlex.split(stage, posix=True)
    except ValueError as exc:
        raise RefExecError("Error: malformed quote in command") from exc
    if not tokens:
        raise RefExecError("Error: empty pipeline stage")
    command = tokens[0]
    arguments = tokens[1:]
    if command not in REF_EXEC_COMMANDS:
        available = ", ".join(REF_EXEC_COMMANDS)
        raise RefExecError(
            f"Error: unknown command. Available: {available}. Expected REF: tool:<64 hex> or history:<64 hex>"
        )
    if not source and command not in {"grep", "head", "sed", "tail", "wc"}:
        raise RefExecError("Error: command is not a valid piped consumer")
    if command == "ls":
        if len(arguments) > 1 or (arguments and arguments[0] not in {"history", "tool"}):
            raise RefExecError(
                "Error: usage: ls [history|tool]. Expected REF: tool:<64 hex> or history:<64 hex>"
            )
        kind: RefKind | None = arguments[0] if arguments else None
        return RefExecStage(command=command, list_kind=kind)
    if command == "grep":
        return _parse_ref_exec_grep(arguments, source=source)
    if command == "sed":
        return _parse_ref_exec_sed(arguments, source=source)
    if command in {"head", "tail"}:
        count, byte_count, byte_start, remaining = _parse_ref_exec_count(
            arguments, command=command
        )
        expected = 1 if source else 0
        if len(remaining) != expected:
            raise RefExecError(
                f"Error: usage: {command} [-n N|-N|-c N{'|-c +N' if command == 'tail' else ''}] [REF]. Expected REF: tool:<64 hex> or history:<64 hex>"
            )
        ref = remaining[0] if source else None
        if ref is not None and parse_ref(ref) is None:
            raise RefExecError(
                "Error: invalid externalized ref. Expected REF: tool:<64 hex> or history:<64 hex>"
            )
        return RefExecStage(
            command=command,
            ref=ref,
            count=count,
            byte_count=byte_count,
            byte_start=byte_start,
        )
    if command == "wc":
        if not arguments or arguments[0] not in {"-l", "-w", "-c"}:
            raise RefExecError(
                "Error: usage: wc [-l|-w|-c] [REF]. Expected REF: tool:<64 hex> or history:<64 hex>"
            )
        expected = 2 if source else 1
        if len(arguments) != expected:
            raise RefExecError(
                "Error: usage: wc [-l|-w|-c] [REF]. Expected REF: tool:<64 hex> or history:<64 hex>"
            )
        ref = arguments[1] if source else None
        if ref is not None and parse_ref(ref) is None:
            raise RefExecError(
                "Error: invalid externalized ref. Expected REF: tool:<64 hex> or history:<64 hex>"
            )
        return RefExecStage(command=command, ref=ref, flags=frozenset({arguments[0][1:]}))
    if len(arguments) != 1 or parse_ref(arguments[0]) is None:
        raise RefExecError(
            f"Error: usage: {command} REF. Expected REF: tool:<64 hex> or history:<64 hex>"
        )
    return RefExecStage(command=command, ref=arguments[0])


def _parse_ref_exec_command(command: str) -> tuple[RefExecStage, ...]:
    if not command.strip():
        raise RefExecError(REF_EXEC_USAGE_ERROR)
    try:
        encoded_command = command.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise RefExecError(REF_EXEC_USAGE_ERROR) from exc
    if len(encoded_command) > REF_EXEC_COMMAND_MAX_BYTES:
        raise RefExecError("Error: command exceeds the 1,024 UTF-8 byte parser limit")
    return tuple(
        _parse_ref_exec_stage(stage, source=index == 0)
        for index, stage in enumerate(_split_ref_exec_pipeline(command))
    )


def _check_ref_exec_cancelled(cancelled: threading.Event) -> None:
    if cancelled.is_set():
        raise RefExecError("Error: reader command was cancelled")


def _encode_ref_text_checked(text: str, cancelled: threading.Event) -> bytes:
    _check_ref_exec_cancelled(cancelled)
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise RefExecError(
            "Error: externalized ref source is not valid UTF-8"
        ) from exc


def _measure_ref_text_checked(text: str, cancelled: threading.Event) -> tuple[int, str]:
    digest = hashlib.sha256()
    utf8_bytes = 0
    for offset in range(0, len(text), REF_TEXT_HASH_CHUNK_CHARS):
        encoded = _encode_ref_text_checked(
            text[offset : offset + REF_TEXT_HASH_CHUNK_CHARS], cancelled
        )
        utf8_bytes += len(encoded)
        digest.update(encoded)
    return utf8_bytes, digest.hexdigest()


def _measure_ref_text_parts_checked(
    parts: tuple[str, ...],
    cancelled: threading.Event,
) -> tuple[int, str]:
    digest = hashlib.sha256()
    utf8_bytes = 0
    for part in parts:
        for offset in range(0, len(part), REF_TEXT_HASH_CHUNK_CHARS):
            encoded = _encode_ref_text_checked(
                part[offset : offset + REF_TEXT_HASH_CHUNK_CHARS], cancelled
            )
            utf8_bytes += len(encoded)
            digest.update(encoded)
    return utf8_bytes, digest.hexdigest()


def _ref_exec_utf8_range_bytes(
    text: str,
    start: int,
    end: int,
    cancelled: threading.Event,
) -> int:
    utf8_bytes = 0
    for offset in range(start, end, REF_TEXT_HASH_CHUNK_CHARS):
        chunk_end = min(end, offset + REF_TEXT_HASH_CHUNK_CHARS)
        utf8_bytes += len(_encode_ref_text_checked(text[offset:chunk_end], cancelled))
    return utf8_bytes


def _ref_exec_utf8_prefix_index(
    text: str,
    max_bytes: int,
    cancelled: threading.Event,
) -> tuple[int, int]:
    offset = 0
    retained_bytes = 0
    while offset < len(text) and retained_bytes < max_bytes:
        chunk_end = min(len(text), offset + REF_TEXT_HASH_CHUNK_CHARS)
        chunk = text[offset:chunk_end]
        chunk_bytes = len(_encode_ref_text_checked(chunk, cancelled))
        if retained_bytes + chunk_bytes <= max_bytes:
            retained_bytes += chunk_bytes
            offset = chunk_end
            continue
        low = offset
        high = chunk_end
        while low < high:
            midpoint = (low + high + 1) // 2
            candidate_bytes = _ref_exec_utf8_range_bytes(text, offset, midpoint, cancelled)
            if retained_bytes + candidate_bytes <= max_bytes:
                low = midpoint
            else:
                high = midpoint - 1
        retained_bytes += _ref_exec_utf8_range_bytes(text, offset, low, cancelled)
        offset = low
        break
    return offset, retained_bytes


def _ref_exec_utf8_prefix(
    text: str,
    max_bytes: int,
    cancelled: threading.Event,
) -> str:
    offset, _ = _ref_exec_utf8_prefix_index(text, max_bytes, cancelled)
    return text[:offset]


def _iter_ref_text_lines(text: str, cancelled: threading.Event) -> Iterable[RefExecLine]:
    offset = 0
    line_number = 1
    byte_start = 0
    while offset < len(text):
        _check_ref_exec_cancelled(cancelled)
        newline = text.find("\n", offset)
        end = len(text) if newline < 0 else newline
        line = text[offset:end]
        yield RefExecLine(
            text=line,
            number=line_number,
            byte_start=byte_start,
            char_start=offset,
            has_newline=newline >= 0,
        )
        encoded_bytes, _ = _measure_ref_text_checked(line, cancelled)
        byte_start += encoded_bytes + (1 if newline >= 0 else 0)
        offset = end + (1 if newline >= 0 else 0)
        line_number += 1


def _measure_ref_source_checked(
    source: RefSourceHandle,
    cancelled: threading.Event,
) -> tuple[int, str]:
    if isinstance(source, ZeroCopySourceHandle):
        return _measure_ref_text_checked(source.text, cancelled)
    digest = hashlib.sha256()
    utf8_bytes = 0
    emitted = 0
    for record in source.iter_records():
        _check_ref_exec_cancelled(cancelled)
        if emitted > 0:
            digest.update(b"\n")
            utf8_bytes += 1
        for offset in range(0, len(record), REF_TEXT_HASH_CHUNK_CHARS):
            encoded = _encode_ref_text_checked(
                record[offset : offset + REF_TEXT_HASH_CHUNK_CHARS], cancelled
            )
            digest.update(encoded)
            utf8_bytes += len(encoded)
        emitted += 1
    if emitted != source.line_count:
        raise RefExecError("Error: externalized ref integrity verification failed")
    return utf8_bytes, digest.hexdigest()


def _iter_ref_source_lines(
    source: RefSourceHandle,
    cancelled: threading.Event,
) -> Iterable[RefExecLine]:
    if isinstance(source, ZeroCopySourceHandle):
        yield from _iter_ref_text_lines(source.text, cancelled)
        return
    byte_start = 0
    char_start = 0
    for line_number, record in enumerate(source.iter_records(), 1):
        _check_ref_exec_cancelled(cancelled)
        has_newline = line_number < source.line_count
        yield RefExecLine(
            text=record,
            number=line_number,
            byte_start=byte_start,
            char_start=char_start,
            has_newline=has_newline,
        )
        record_bytes, _ = _measure_ref_text_checked(record, cancelled)
        byte_start += record_bytes + int(has_newline)
        char_start += len(record) + int(has_newline)


def _iter_verified_ref_source_lines(
    entry: RefCatalogEntry,
    cancelled: threading.Event,
) -> Iterable[RefExecLine]:
    digest = hashlib.sha256()
    utf8_bytes = 0
    iterator = iter(_iter_ref_source_lines(entry.source, cancelled))

    def update(line: RefExecLine) -> None:
        nonlocal utf8_bytes
        for offset in range(0, len(line.text), REF_TEXT_HASH_CHUNK_CHARS):
            encoded = _encode_ref_text_checked(
                line.text[offset : offset + REF_TEXT_HASH_CHUNK_CHARS], cancelled
            )
            digest.update(encoded)
            utf8_bytes += len(encoded)
        if line.has_newline:
            digest.update(b"\n")
            utf8_bytes += 1

    try:
        current = next(iterator)
    except StopIteration:
        current = None
    if current is not None:
        for following in iterator:
            update(current)
            yield current
            current = following
        update(current)
    if utf8_bytes != entry.manifest.utf8_bytes or digest.hexdigest() != entry.manifest.sha256:
        raise RefExecError("Error: externalized ref integrity verification failed")
    if current is not None:
        yield current


def _ref_exec_head(lines: Iterable[RefExecLine], count: int, cancelled: threading.Event) -> Iterable[RefExecLine]:
    selected = 0
    iterator = iter(lines)
    while selected < count:
        try:
            line = next(iterator)
        except StopIteration:
            return
        _check_ref_exec_cancelled(cancelled)
        if line.metadata_only:
            yield line
            continue
        yield line
        selected += 1


def _ref_exec_source_line_count(source: RefSourceHandle) -> int:
    if isinstance(source, ZeroCopySourceHandle):
        text = source.text
        return text.count("\n") + (1 if text and not text.endswith("\n") else 0)
    return source.line_count


def _ref_exec_tail(lines: Iterable[RefExecLine], count: int, cancelled: threading.Event) -> Iterable[RefExecLine]:
    retained: deque[tuple[RefExecLine, int]] = deque()
    retained_bytes = 0
    seen = 0
    metadata: RefExecLine | None = None
    for line in lines:
        _check_ref_exec_cancelled(cancelled)
        if line.metadata_only:
            metadata = line
            continue
        seen += 1
        line_bytes = _ref_exec_presented_line_bytes(line, cancelled)
        retained.append((line, line_bytes))
        retained_bytes += line_bytes
        while (
            len(retained) > count
            or retained_bytes > REF_EXEC_TAIL_MAX_BYTES
            or len(retained) > REF_EXEC_TAIL_MAX_LINES
        ):
            _dropped, dropped_bytes = retained.popleft()
            retained_bytes -= dropped_bytes
    if len(retained) < min(count, seen):
        raise RefExecError(
            "Error: tail line window exceeds 8 MiB or 65,536 lines; reduce -n or filter first"
        )
    for line, _ in retained:
        _check_ref_exec_cancelled(cancelled)
        yield line
    if metadata is not None and count > 0:
        yield metadata


def _ref_exec_component(
    kind: Literal["display_prefix", "text", "synthetic_lf"],
    text: str,
    cancelled: threading.Event,
    *,
    source_start: tuple[int, int] | None = None,
) -> RefExecComponent:
    utf8_bytes, _ = _measure_ref_text_checked(text, cancelled)
    return RefExecComponent(
        kind=kind,
        text=text,
        start=0,
        end=len(text),
        utf8_bytes=utf8_bytes,
        source_byte_start=source_start[0] if source_start is not None else None,
        source_char_start=source_start[1] if source_start is not None else None,
    )


def _ref_exec_line_component_view(
    line: RefExecLine,
    cancelled: threading.Event,
) -> RefExecComponentView:
    if line.component_view is not None:
        return line.component_view
    components: list[RefExecComponent] = []
    if line.display_prefix:
        components.append(
            _ref_exec_component("display_prefix", line.display_prefix, cancelled)
        )
    text_component = _ref_exec_component(
        "text",
        line.text,
        cancelled,
        source_start=(line.byte_start, line.char_start),
    )
    if line.text:
        components.append(text_component)
    if line.has_newline:
        components.append(
            _ref_exec_component(
                "synthetic_lf",
                "\n",
                cancelled,
                source_start=(
                    line.byte_start + text_component.utf8_bytes,
                    line.char_start + len(line.text),
                ),
            )
        )
    return RefExecComponentView(tuple(components))


def _ref_exec_materialize_components(
    components: Iterable[RefExecComponent],
    *,
    include_synthetic_lf: bool = True,
) -> str:
    return "".join(
        component.text[component.start : component.end]
        for component in components
        if include_synthetic_lf or component.kind != "synthetic_lf"
    )


def _ref_exec_materialize_line(
    line: RefExecLine,
    cancelled: threading.Event,
    *,
    include_synthetic_lf: bool = True,
) -> str:
    if line.component_view is None:
        return line.display_prefix + line.text + (
            "\n" if include_synthetic_lf and line.has_newline else ""
        )
    _check_ref_exec_cancelled(cancelled)
    return _ref_exec_materialize_components(
        line.component_view.components,
        include_synthetic_lf=include_synthetic_lf,
    )


def _ref_exec_component_prefix_index(
    component: RefExecComponent,
    max_bytes: int,
    cancelled: threading.Event,
) -> tuple[int, int]:
    offset = component.start
    retained_bytes = 0
    while offset < component.end and retained_bytes < max_bytes:
        chunk_end = min(component.end, offset + REF_TEXT_HASH_CHUNK_CHARS)
        chunk_bytes = _ref_exec_utf8_range_bytes(
            component.text, offset, chunk_end, cancelled
        )
        if retained_bytes + chunk_bytes <= max_bytes:
            retained_bytes += chunk_bytes
            offset = chunk_end
            continue
        low = offset
        high = chunk_end
        while low < high:
            midpoint = (low + high + 1) // 2
            candidate_bytes = _ref_exec_utf8_range_bytes(
                component.text, offset, midpoint, cancelled
            )
            if retained_bytes + candidate_bytes <= max_bytes:
                low = midpoint
            else:
                high = midpoint - 1
        retained_bytes += _ref_exec_utf8_range_bytes(
            component.text, offset, low, cancelled
        )
        offset = low
        break
    return offset, retained_bytes


def _ref_exec_presented_line_bytes(
    line: RefExecLine,
    cancelled: threading.Event,
) -> int:
    if line.component_view is not None:
        return sum(component.utf8_bytes for component in line.component_view.components)
    encoded_bytes, _ = _measure_ref_text_parts_checked(
        (line.display_prefix, line.text), cancelled
    )
    return encoded_bytes + int(line.has_newline)


def _ref_exec_source_byte_bounds(
    line: RefExecLine,
) -> tuple[int, int] | None:
    if line.component_view is None:
        return None
    backed = tuple(
        component
        for component in line.component_view.components
        if component.source_byte_start is not None
    )
    if not backed:
        return None
    return (
        backed[0].source_byte_start + 1,
        backed[-1].source_byte_start + backed[-1].utf8_bytes,
    )


def _ref_exec_slice_presented_line(
    line: RefExecLine,
    *,
    stream_start: int,
    selected_start: int,
    selected_end: int,
    cancelled: threading.Event,
) -> tuple[RefExecLine | None, int, int, bool]:
    actual_start: int | None = None
    actual_end = stream_start
    snapped = False
    component_start = stream_start
    selected_components: list[RefExecComponent] = []
    for component in _ref_exec_line_component_view(line, cancelled).components:
        component_end = component_start + component.utf8_bytes
        overlap_start = max(selected_start, component_start)
        overlap_end = min(selected_end, component_end)
        if overlap_start < overlap_end:
            local_start = overlap_start - component_start
            local_end = overlap_end - component_start
            start_index, start_floor = _ref_exec_component_prefix_index(
                component, local_start, cancelled
            )
            if start_floor < local_start:
                start_index += 1
                snapped = True
            actual_local_start = _ref_exec_utf8_range_bytes(
                component.text, component.start, start_index, cancelled
            )
            end_index, actual_local_end = _ref_exec_component_prefix_index(
                component, local_end, cancelled
            )
            if actual_local_end < local_end:
                snapped = True
            if start_index < end_index:
                part_start = component_start + actual_local_start
                if actual_start is None:
                    actual_start = part_start
                actual_end = component_start + actual_local_end
                selected_components.append(
                    replace(
                        component,
                        start=start_index,
                        end=end_index,
                        utf8_bytes=actual_local_end - actual_local_start,
                        source_byte_start=(
                            component.source_byte_start + actual_local_start
                            if component.source_byte_start is not None
                            else None
                        ),
                        source_char_start=(
                            component.source_char_start
                            + start_index
                            - component.start
                            if component.source_char_start is not None
                            else None
                        ),
                    )
                )
        component_start = component_end
    if actual_start is None:
        if not snapped:
            return None, selected_end, selected_end, False
        return (
            replace(
                line,
                text="",
                byte_start=selected_end,
                has_newline=False,
                match_start=None,
                match_end=None,
                display_prefix="",
                byte_range=None,
                metadata_only=True,
                component_view=RefExecComponentView(()),
            ),
            selected_end,
            selected_end,
            True,
        )
    return (
        replace(
            line,
            text="",
            byte_start=next(
                (
                    component.source_byte_start
                    for component in selected_components
                    if component.kind == "text"
                    and component.source_byte_start is not None
                ),
                line.byte_start,
            ),
            char_start=next(
                (
                    component.source_char_start
                    for component in selected_components
                    if component.kind == "text"
                    and component.source_char_start is not None
                ),
                line.char_start,
            ),
            has_newline=False,
            match_start=None,
            match_end=None,
            display_prefix="",
            byte_range=None,
            component_view=RefExecComponentView(tuple(selected_components)),
        ),
        actual_start,
        actual_end,
        snapped,
    )


def _ref_exec_head_bytes(
    lines: Iterable[RefExecLine],
    count: int,
    cancelled: threading.Event,
) -> Iterable[RefExecLine]:
    if count == 0:
        return
    stream_start = 0
    pending: RefExecLine | None = None
    for line in lines:
        _check_ref_exec_cancelled(cancelled)
        line_end = stream_start + _ref_exec_presented_line_bytes(line, cancelled)
        selected, actual_start, actual_end, snapped = _ref_exec_slice_presented_line(
            line,
            stream_start=stream_start,
            selected_start=0,
            selected_end=min(count, line_end),
            cancelled=cancelled,
        )
        if selected is not None:
            source_bounds = (
                _ref_exec_source_byte_bounds(selected)
                if line.component_view is not None
                else None
            )
            range_start = (
                source_bounds[0] if source_bounds is not None else actual_start + 1
            )
            range_end = source_bounds[1] if source_bounds is not None else actual_end
            ranged = replace(
                selected,
                atomic_match=False,
                byte_range=RefExecByteRange(
                    requested_start=1,
                    requested_end=count,
                    actual_start=range_start,
                    actual_end=range_end,
                    marked=snapped or source_bounds is not None,
                    actual_empty=snapped and actual_start == actual_end,
                ),
            )
            if (
                ranged.metadata_only
                and pending is not None
                and pending.byte_range is not None
            ):
                pending = replace(
                    pending,
                    byte_range=replace(
                        pending.byte_range,
                        marked=pending.byte_range.marked or snapped,
                    ),
                )
            else:
                if pending is not None:
                    yield pending
                pending = ranged
        if line_end >= count:
            if pending is not None:
                yield pending
            return
        stream_start = line_end
    if pending is not None:
        yield pending


def _ref_exec_tail_from_bytes(
    lines: Iterable[RefExecLine],
    start: int,
    cancelled: threading.Event,
) -> Iterable[RefExecLine]:
    selected_start = start - 1
    stream_start = 0
    actual_range_start: int | None = None
    snapped_start = False
    for line in lines:
        _check_ref_exec_cancelled(cancelled)
        if line.metadata_only:
            continue
        line_end = stream_start + _ref_exec_presented_line_bytes(line, cancelled)
        if line_end <= selected_start:
            stream_start = line_end
            continue
        selected, actual_start, actual_end, snapped = _ref_exec_slice_presented_line(
            line,
            stream_start=stream_start,
            selected_start=selected_start,
            selected_end=line_end,
            cancelled=cancelled,
        )
        if selected is not None:
            if actual_range_start is None:
                actual_range_start = actual_start + 1
                snapped_start = snapped
            yield replace(
                selected,
                atomic_match=False,
                byte_range=RefExecByteRange(
                    requested_start=start,
                    requested_end=None,
                    actual_start=actual_range_start,
                    actual_end=None,
                    marked=snapped_start,
                    actual_empty=snapped and actual_start == actual_end,
                ),
            )
        stream_start = line_end


@dataclass(frozen=True, slots=True)
class RefExecTailSnapshot:
    retained: bytearray
    write_offset: int
    component_lengths: array
    component_flags: bytearray
    component_source_delta_indexes: array
    component_source_deltas: array
    component_char_delta_indexes: array
    component_char_deltas: array
    record_component_ends: array
    record_flags: bytearray
    record_char_delta_indexes: array
    record_char_deltas: array
    record_number_delta_indexes: array
    record_number_deltas: array
    record_match_starts: array | None
    record_match_ends: array | None
    trailing_plain_default: bool
    trailing_plain_change_indexes: array
    trailing_number_delta_indexes: array
    trailing_number_deltas: array
    trailing_char_delta_indexes: array
    trailing_char_deltas: array
    trailing_match_indexes: array
    trailing_match_starts: array
    trailing_match_ends: array
    compact_missing: int
    retained_bytes: int
    snapped_bytes: int
    stream_start: int
    stream_chars: int
    line_count: int
    trailing_empty_lines: int
    snapped_empty: bool
    snapped_number: int
    snapped_char_start: int
    partial_fallback_char_start: int | None
    count: int


def _iter_ref_exec_tail_snapshot(
    snapshot: RefExecTailSnapshot,
) -> Iterable[RefExecLine]:
    effective_bytes = snapshot.retained_bytes - snapshot.snapped_bytes
    oldest_offset = snapshot.write_offset if snapshot.retained_bytes == snapshot.count else 0
    payload_start = (oldest_offset + snapshot.snapped_bytes) % snapshot.count
    first_bytes = min(effective_bytes, snapshot.count - payload_start)
    decoder = codecs.getincrementaldecoder("utf-8")()
    presented = decoder.decode(
        memoryview(snapshot.retained)[payload_start : payload_start + first_bytes],
        final=first_bytes == effective_bytes,
    )
    if first_bytes < effective_bytes:
        presented += decoder.decode(
            memoryview(snapshot.retained)[: effective_bytes - first_bytes],
            final=True,
        )
    requested_start = max(1, snapshot.stream_start - snapshot.count + 1)
    actual_start = (
        snapshot.stream_start
        - snapshot.retained_bytes
        + snapshot.snapped_bytes
        + 1
    )
    byte_range = RefExecByteRange(
        requested_start=requested_start,
        requested_end=snapshot.stream_start,
        actual_start=actual_start,
        actual_end=snapshot.stream_start,
        marked=actual_start != requested_start,
        actual_empty=actual_start > snapshot.stream_start,
    )
    if not presented and (snapshot.snapped_bytes or snapshot.snapped_empty):
        yield RefExecLine(
            text="",
            number=snapshot.snapped_number,
            byte_start=snapshot.stream_start,
            char_start=snapshot.snapped_char_start,
            has_newline=False,
            byte_range=byte_range,
            metadata_only=True,
            component_view=RefExecComponentView(()),
        )
        if snapshot.trailing_empty_lines == 0:
            return
    output_line_count = (
        len(snapshot.record_component_ends) + snapshot.trailing_empty_lines
    )
    output_number = snapshot.line_count - output_line_count + 1
    presented_char_start = snapshot.stream_chars - len(presented)
    line_byte_start = actual_start - 1
    byte_offset = 0
    char_offset = 0
    component_offset = 0
    source_delta_offset = 0
    char_delta_offset = 0
    number_delta_offset = 0
    record_char_delta_offset = 0
    for record_offset, component_end in enumerate(snapshot.record_component_ends):
        record_flags = snapshot.record_flags[record_offset]
        record_start = bool(record_flags & 0x01)
        record_has_newline = bool(record_flags & 0x02)
        record_plain = bool(record_flags & 0x04)
        record_char_delta = 0
        if (
            record_char_delta_offset < len(snapshot.record_char_delta_indexes)
            and snapshot.record_char_delta_indexes[record_char_delta_offset]
            == record_offset
        ):
            record_char_delta = snapshot.record_char_deltas[
                record_char_delta_offset
            ]
            record_char_delta_offset += 1
        fallback_char_start = presented_char_start + char_offset + record_char_delta
        components: list[RefExecComponent] = []
        while component_offset < component_end:
            component_length = snapshot.component_lengths[component_offset]
            flags = snapshot.component_flags[component_offset]
            kind = flags & 0x03
            component_byte_end = byte_offset + component_length
            component_ring_start = (payload_start + byte_offset) % snapshot.count
            component_first_bytes = min(
                component_length, snapshot.count - component_ring_start
            )
            component_decoder = codecs.getincrementaldecoder("utf-8")()
            component_text = component_decoder.decode(
                memoryview(snapshot.retained)[
                    component_ring_start : component_ring_start
                    + component_first_bytes
                ],
                final=component_first_bytes == component_length,
            )
            if component_first_bytes < component_length:
                component_text += component_decoder.decode(
                    memoryview(snapshot.retained)[
                        : component_length - component_first_bytes
                    ],
                    final=True,
                )
            component_char_end = char_offset + len(component_text)
            source_delta = 0
            if flags & 0x08:
                source_delta = record_char_delta
            elif (
                source_delta_offset < len(snapshot.component_source_delta_indexes)
                and snapshot.component_source_delta_indexes[source_delta_offset]
                == component_offset
            ):
                source_delta = snapshot.component_source_deltas[source_delta_offset]
                source_delta_offset += 1
            source_backed = bool(flags & 0x04)
            source_char_delta = source_delta
            if (
                char_delta_offset < len(snapshot.component_char_delta_indexes)
                and snapshot.component_char_delta_indexes[char_delta_offset]
                == component_offset
            ):
                source_char_delta = snapshot.component_char_deltas[char_delta_offset]
                char_delta_offset += 1
            components.append(
                RefExecComponent(
                    kind=(
                        "display_prefix"
                        if kind == 0
                        else "text" if kind == 1 else "synthetic_lf"
                    ),
                    text=presented,
                    start=char_offset,
                    end=component_char_end,
                    utf8_bytes=component_length,
                    source_byte_start=(
                        actual_start - 1 + byte_offset + source_delta
                        if source_backed
                        else None
                    ),
                    source_char_start=(
                        presented_char_start + char_offset + source_char_delta
                        if source_backed
                        else None
                    ),
                )
            )
            char_offset = component_char_end
            byte_offset = component_byte_end
            component_offset += 1
        number_delta = 0
        if (
            number_delta_offset < len(snapshot.record_number_delta_indexes)
            and snapshot.record_number_delta_indexes[number_delta_offset]
            == record_offset
        ):
            number_delta = snapshot.record_number_deltas[number_delta_offset]
            number_delta_offset += 1
        history_fallback_char_start = fallback_char_start
        if (
            record_offset == 0
            and not record_start
            and snapshot.partial_fallback_char_start is not None
        ):
            history_fallback_char_start = snapshot.partial_fallback_char_start
        reconstructed_char_start = (
            history_fallback_char_start
            if record_start
            else next(
                (
                    component.source_char_start
                    for component in components
                    if component.kind == "text"
                    and component.source_char_start is not None
                ),
                history_fallback_char_start,
            )
        )
        match_start = (
            snapshot.record_match_starts[record_offset]
            if snapshot.record_match_starts is not None
            else snapshot.compact_missing
        )
        match_end = (
            snapshot.record_match_ends[record_offset]
            if snapshot.record_match_ends is not None
            else snapshot.compact_missing
        )
        plain_text = "".join(
            component.text[component.start : component.end]
            for component in components
            if component.kind == "text"
        )
        plain_display_prefix = "".join(
            component.text[component.start : component.end]
            for component in components
            if component.kind == "display_prefix"
        )
        yield RefExecLine(
            text=plain_text if record_plain else "",
            number=output_number + number_delta,
            byte_start=line_byte_start,
            char_start=reconstructed_char_start,
            has_newline=record_start
            and record_has_newline
            and bool(components)
            and components[-1].kind == "synthetic_lf",
            match_start=(
                match_start if match_start != snapshot.compact_missing else None
            ),
            match_end=match_end if match_end != snapshot.compact_missing else None,
            display_prefix=plain_display_prefix if record_plain else "",
            byte_range=byte_range,
            component_view=(
                None if record_plain else RefExecComponentView(tuple(components))
            ),
        )
        output_number += 1
        line_byte_start = actual_start - 1 + byte_offset
    trailing_plain = snapshot.trailing_plain_default
    trailing_plain_change_offset = 0
    trailing_number_delta_offset = 0
    trailing_char_delta_offset = 0
    trailing_match_offset = 0
    for trailing_offset in range(snapshot.trailing_empty_lines):
        if (
            trailing_plain_change_offset
            < len(snapshot.trailing_plain_change_indexes)
            and snapshot.trailing_plain_change_indexes[
                trailing_plain_change_offset
            ]
            == trailing_offset
        ):
            trailing_plain = not trailing_plain
            trailing_plain_change_offset += 1
        number_delta = 0
        if (
            trailing_number_delta_offset
            < len(snapshot.trailing_number_delta_indexes)
            and snapshot.trailing_number_delta_indexes[
                trailing_number_delta_offset
            ]
            == trailing_offset
        ):
            number_delta = snapshot.trailing_number_deltas[
                trailing_number_delta_offset
            ]
            trailing_number_delta_offset += 1
        char_delta = 0
        if (
            trailing_char_delta_offset < len(snapshot.trailing_char_delta_indexes)
            and snapshot.trailing_char_delta_indexes[trailing_char_delta_offset]
            == trailing_offset
        ):
            char_delta = snapshot.trailing_char_deltas[trailing_char_delta_offset]
            trailing_char_delta_offset += 1
        match_start = snapshot.compact_missing
        match_end = snapshot.compact_missing
        if (
            trailing_match_offset < len(snapshot.trailing_match_indexes)
            and snapshot.trailing_match_indexes[trailing_match_offset]
            == trailing_offset
        ):
            match_start = snapshot.trailing_match_starts[trailing_match_offset]
            match_end = snapshot.trailing_match_ends[trailing_match_offset]
            trailing_match_offset += 1
        yield RefExecLine(
            text="",
            number=output_number + number_delta,
            byte_start=snapshot.stream_start,
            char_start=snapshot.stream_chars + char_delta,
            has_newline=False,
            match_start=(
                match_start if match_start != snapshot.compact_missing else None
            ),
            match_end=(
                match_end if match_end != snapshot.compact_missing else None
            ),
            byte_range=byte_range,
            component_view=(None if trailing_plain else RefExecComponentView(())),
        )
        output_number += 1


# allow: SIZE_OK - one-pass circular-buffer state keeps overwrite ordering local.
def _ref_exec_tail_bytes(
    lines: Iterable[RefExecLine],
    count: int,
    cancelled: threading.Event,
) -> Iterable[RefExecLine]:
    if count > REF_EXEC_TAIL_MAX_BYTES:
        raise RefExecError(
            "Error: tail rolling window exceeds 8 MiB; reduce -c or filter first"
    )
    if count == 0:
        return
    retained = bytearray(count)
    retained_bytes = 0
    write_offset = 0
    component_lengths = array("I")
    component_flags = bytearray()
    component_source_delta_indexes = array("I")
    component_source_deltas = array("i")
    component_char_delta_indexes = array("I")
    component_char_deltas = array("i")
    component_base = 0
    record_component_ends = array("I")
    record_flags = bytearray()
    record_char_delta_indexes = array("I")
    record_char_deltas = array("i")
    record_number_delta_indexes = array("I")
    record_number_deltas = array("i")
    record_match_starts: array | None = None
    record_match_ends: array | None = None
    record_base = 0
    trailing_plain_default = False
    trailing_plain_last = False
    trailing_plain_change_indexes = array("Q")
    trailing_number_delta_indexes = array("Q")
    trailing_number_deltas = array("i")
    trailing_char_delta_indexes = array("Q")
    trailing_char_deltas = array("i")
    trailing_match_indexes = array("Q")
    trailing_match_starts = array("i")
    trailing_match_ends = array("i")
    compact_missing = -1
    stream_start = 0
    stream_chars = 0
    retained_char_start = 0
    partial_fallback_char_start: int | None = None
    line_count = 0
    trailing_empty_lines = 0
    snapped_empty = False
    snapped_number = 0
    snapped_char_start = 0

    def append_compact(lane: array, value: int) -> array:
        if lane.typecode == "i" and not -(1 << 31) <= value < 1 << 31:
            lane = array("q", lane)
        lane.append(value)
        return lane

    def drop_metadata(dropped_bytes: int, dropped_offset: int) -> None:
        nonlocal component_base, record_base, partial_fallback_char_start
        previous_component_base = component_base
        remaining = dropped_bytes
        clipped_component = False
        while remaining and component_base < len(component_lengths):
            component_length = component_lengths[component_base]
            if remaining >= component_length:
                remaining -= component_length
                component_base += 1
                continue
            component_lengths[component_base] = component_length - remaining
            remaining = 0
            clipped_component = True
        while (
            record_base < len(record_component_ends)
            and record_component_ends[record_base] <= component_base
        ):
            record_base += 1
        if record_base >= len(record_component_ends):
            return
        record_component_start = (
            record_component_ends[record_base - 1] if record_base else 0
        )
        if record_component_start < component_base or clipped_component:
            if record_flags[record_base] & 0x01:
                record_boundary_bytes = sum(
                    component_lengths[index]
                    for index in range(
                        previous_component_base, record_component_start
                    )
                )
                record_boundary_chars = sum(
                    retained[(dropped_offset + offset) % count] & 0xC0 != 0x80
                    for offset in range(
                        min(record_boundary_bytes, dropped_bytes)
                    )
                )
                char_delta_position = bisect_left(
                    record_char_delta_indexes, record_base
                )
                record_char_delta = (
                    record_char_deltas[char_delta_position]
                    if char_delta_position < len(record_char_delta_indexes)
                    and record_char_delta_indexes[char_delta_position] == record_base
                    else 0
                )
                partial_fallback_char_start = (
                    retained_char_start
                    + record_boundary_chars
                    + record_char_delta
                )
            record_flags[record_base] &= 0x02
            if record_match_starts is not None and record_match_ends is not None:
                record_match_starts[record_base] = compact_missing
                record_match_ends[record_base] = compact_missing

    for line in lines:
        _check_ref_exec_cancelled(cancelled)
        if line.metadata_only:
            continue
        line_count += 1
        original_view = _ref_exec_line_component_view(line, cancelled)
        line_bytes = sum(component.utf8_bytes for component in original_view.components)
        line_end = stream_start + line_bytes
        line_chars = sum(
            component.end - component.start for component in original_view.components
        )
        selected = line
        selected_start = stream_start
        selected_char_start = stream_chars
        selected_is_snapped_empty = False
        if line_bytes > count:
            selected, selected_start, _, _ = _ref_exec_slice_presented_line(
                line,
                stream_start=stream_start,
                selected_start=line_end - count,
                selected_end=line_end,
                cancelled=cancelled,
            )
            if selected is None:
                stream_start = line_end
                stream_chars += line_chars
                trailing_empty_lines += 1
                continue
            retained_bytes = 0
            write_offset = 0
            component_lengths = array("I")
            component_flags = bytearray()
            component_source_delta_indexes = array("I")
            component_source_deltas = array("i")
            component_char_delta_indexes = array("I")
            component_char_deltas = array("i")
            component_base = 0
            record_component_ends = array("I")
            record_flags = bytearray()
            record_char_delta_indexes = array("I")
            record_char_deltas = array("i")
            record_number_delta_indexes = array("I")
            record_number_deltas = array("i")
            record_match_starts = None
            record_match_ends = None
            record_base = 0
            trailing_empty_lines = 0
            trailing_plain_default = False
            trailing_plain_last = False
            trailing_plain_change_indexes = array("Q")
            trailing_number_delta_indexes = array("Q")
            trailing_number_deltas = array("i")
            trailing_char_delta_indexes = array("Q")
            trailing_char_deltas = array("i")
            trailing_match_indexes = array("Q")
            trailing_match_starts = array("i")
            trailing_match_ends = array("i")
            partial_fallback_char_start = selected.char_start
            snapped_empty = selected.metadata_only
            selected_is_snapped_empty = snapped_empty
            if snapped_empty:
                snapped_number = selected.number
                snapped_char_start = selected.char_start
            selected_chars = sum(
                component.end - component.start
                for component in _ref_exec_line_component_view(
                    selected, cancelled
                ).components
            )
            selected_char_start = stream_chars + line_chars - selected_chars
            retained_char_start = selected_char_start
        selected_view = _ref_exec_line_component_view(selected, cancelled)
        if line_bytes and trailing_empty_lines:
            trailing_empty_lines = 0
            trailing_plain_default = False
            trailing_plain_last = False
            trailing_plain_change_indexes = array("Q")
            trailing_number_delta_indexes = array("Q")
            trailing_number_deltas = array("i")
            trailing_char_delta_indexes = array("Q")
            trailing_char_deltas = array("i")
            trailing_match_indexes = array("Q")
            trailing_match_starts = array("i")
            trailing_match_ends = array("i")
        record_offset = len(record_component_ends)
        record_start = selected_start == stream_start
        record_char_delta = selected.char_start - selected_char_start
        component_stream_start = selected_start
        component_char_start = selected_char_start
        for component in selected_view.components:
            kind = {
                "display_prefix": 0,
                "text": 1,
                "synthetic_lf": 2,
            }[component.kind]
            source_byte_delta = (
                component.source_byte_start - component_stream_start
                if component.source_byte_start is not None
                else 0
            )
            source_char_delta = (
                component.source_char_start - component_char_start
                if component.source_char_start is not None
                else 0
            )
            component_length = 0
            for offset in range(
                component.start, component.end, REF_TEXT_HASH_CHUNK_CHARS
            ):
                chunk_end = min(
                    component.end, offset + REF_TEXT_HASH_CHUNK_CHARS
                )
                encoded = _encode_ref_text_checked(
                    component.text[offset:chunk_end], cancelled
                )
                component_length += len(encoded)
                encoded_offset = 0
                while encoded_offset < len(encoded):
                    available = min(
                        len(encoded) - encoded_offset, count - write_offset
                    )
                    write_end = write_offset + available
                    if retained_bytes == count:
                        drop_metadata(available, write_offset)
                        for retained_offset in range(write_offset, write_end):
                            if retained[retained_offset] & 0xC0 != 0x80:
                                retained_char_start += 1
                    retained[write_offset:write_end] = encoded[
                        encoded_offset : encoded_offset + available
                    ]
                    write_offset = write_end % count
                    encoded_offset += available
                    retained_bytes = min(count, retained_bytes + available)
            if component_length:
                component_lengths.append(component_length)
                flags = kind
                if component.source_byte_start is not None:
                    flags |= 0x04
                    if (
                        source_byte_delta == record_char_delta
                        and source_char_delta == record_char_delta
                    ):
                        flags |= 0x08
                    elif source_byte_delta:
                        component_source_delta_indexes.append(
                            len(component_lengths) - 1
                        )
                        component_source_deltas = append_compact(
                            component_source_deltas, source_byte_delta
                        )
                component_flags.append(flags)
                if source_char_delta != source_byte_delta:
                    component_char_delta_indexes.append(len(component_lengths) - 1)
                    component_char_deltas = append_compact(
                        component_char_deltas, source_char_delta
                    )
            component_stream_start += component.utf8_bytes
            component_char_start += component.end - component.start
        if line_bytes and not selected_is_snapped_empty:
            record_component_ends.append(len(component_lengths))
            flags = int(record_start)
            if record_start and selected.has_newline:
                flags |= 0x02
            if record_start and selected.component_view is None:
                flags |= 0x04
            record_flags.append(flags)
            if record_char_delta:
                record_char_delta_indexes.append(record_offset)
                record_char_deltas = append_compact(
                    record_char_deltas, record_char_delta
                )
            number_delta = selected.number - line_count
            if number_delta:
                record_number_delta_indexes.append(record_offset)
                record_number_deltas = append_compact(
                    record_number_deltas, number_delta
                )
            if selected.match_start is not None or selected.match_end is not None:
                if record_match_starts is None or record_match_ends is None:
                    record_match_starts = array("i", (compact_missing,)) * record_offset
                    record_match_ends = array("i", (compact_missing,)) * record_offset
                record_match_starts = append_compact(
                    record_match_starts,
                    selected.match_start
                    if selected.match_start is not None
                    else compact_missing,
                )
                record_match_ends = append_compact(
                    record_match_ends,
                    selected.match_end
                    if selected.match_end is not None
                    else compact_missing,
                )
            elif record_match_starts is not None and record_match_ends is not None:
                record_match_starts.append(compact_missing)
                record_match_ends.append(compact_missing)
        if retained_bytes:
            physical_oldest_offset = write_offset if retained_bytes == count else 0
            oldest_offset = physical_oldest_offset
            for _ in range(min(4, retained_bytes)):
                if retained[oldest_offset] & 0xC0 != 0x80:
                    break
                oldest_offset = (oldest_offset + 1) % count
            skipped_bytes = (oldest_offset - physical_oldest_offset) % count
            logical_component = component_base
            logical_component_skip = skipped_bytes
            while (
                logical_component < len(component_lengths)
                and logical_component_skip
                >= component_lengths[logical_component]
            ):
                logical_component_skip -= component_lengths[logical_component]
                logical_component += 1
            logical_record = bisect_right(
                record_component_ends,
                logical_component,
                lo=record_base,
            )
            logical_record_start = (
                record_component_ends[logical_record - 1]
                if logical_record
                else 0
            )
            logical_record_intact = (
                logical_record < len(record_flags)
                and bool(record_flags[logical_record] & 0x01)
                and logical_component == logical_record_start
                and logical_component_skip == 0
            )
            if logical_record_intact:
                partial_fallback_char_start = None
            elif (
                logical_record < len(record_component_ends)
                and logical_component < len(component_flags)
            ):
                oldest_flags = component_flags[logical_component]
                if oldest_flags & 0x03 == 1 and oldest_flags & 0x04:
                    char_delta_position = bisect_left(
                        record_char_delta_indexes, logical_record
                    )
                    source_char_delta = 0
                    if (
                        oldest_flags & 0x08
                        and char_delta_position < len(record_char_delta_indexes)
                        and record_char_delta_indexes[char_delta_position]
                        == logical_record
                    ):
                        source_char_delta = record_char_deltas[
                            char_delta_position
                        ]
                    source_delta_position = bisect_left(
                        component_source_delta_indexes, logical_component
                    )
                    if (
                        source_delta_position
                        < len(component_source_delta_indexes)
                        and component_source_delta_indexes[source_delta_position]
                        == logical_component
                    ):
                        source_char_delta = component_source_deltas[
                            source_delta_position
                        ]
                    char_delta_position = bisect_left(
                        component_char_delta_indexes, logical_component
                    )
                    if (
                        char_delta_position < len(component_char_delta_indexes)
                        and component_char_delta_indexes[char_delta_position]
                        == logical_component
                    ):
                        source_char_delta = component_char_deltas[
                            char_delta_position
                        ]
                    partial_fallback_char_start = (
                        retained_char_start + source_char_delta
                    )
        if line_bytes == 0:
            trailing_plain = selected.component_view is None
            if trailing_empty_lines == 0:
                trailing_plain_default = trailing_plain
            elif trailing_plain != trailing_plain_last:
                trailing_plain_change_indexes.append(trailing_empty_lines)
            trailing_plain_last = trailing_plain
            trailing_number_delta = selected.number - line_count
            if trailing_number_delta:
                trailing_number_delta_indexes.append(trailing_empty_lines)
                trailing_number_deltas = append_compact(
                    trailing_number_deltas, trailing_number_delta
                )
            trailing_char_delta = selected.char_start - stream_chars
            if trailing_char_delta:
                trailing_char_delta_indexes.append(trailing_empty_lines)
                trailing_char_deltas = append_compact(
                    trailing_char_deltas, trailing_char_delta
                )
            if selected.match_start is not None or selected.match_end is not None:
                trailing_match_indexes.append(trailing_empty_lines)
                trailing_match_starts = append_compact(
                    trailing_match_starts,
                    selected.match_start
                    if selected.match_start is not None
                    else compact_missing,
                )
                trailing_match_ends = append_compact(
                    trailing_match_ends,
                    selected.match_end
                    if selected.match_end is not None
                    else compact_missing,
                )
            trailing_empty_lines += 1
        stream_start = line_end
        stream_chars += line_chars
        if record_base >= 65_536:
            del record_component_ends[:record_base]
            del record_flags[:record_base]
            char_record_prefix = bisect_left(
                record_char_delta_indexes, record_base
            )
            del record_char_delta_indexes[:char_record_prefix]
            del record_char_deltas[:char_record_prefix]
            for index in range(len(record_char_delta_indexes)):
                record_char_delta_indexes[index] -= record_base
            if record_match_starts is not None and record_match_ends is not None:
                del record_match_starts[:record_base]
                del record_match_ends[:record_base]
            number_prefix = 0
            while (
                number_prefix < len(record_number_delta_indexes)
                and record_number_delta_indexes[number_prefix] < record_base
            ):
                number_prefix += 1
            del record_number_delta_indexes[:number_prefix]
            del record_number_deltas[:number_prefix]
            for index in range(len(record_number_delta_indexes)):
                record_number_delta_indexes[index] -= record_base
            record_base = 0
        if component_base >= 131_072:
            if record_base:
                del record_component_ends[:record_base]
                del record_flags[:record_base]
                char_record_prefix = bisect_left(
                    record_char_delta_indexes, record_base
                )
                del record_char_delta_indexes[:char_record_prefix]
                del record_char_deltas[:char_record_prefix]
                for index in range(len(record_char_delta_indexes)):
                    record_char_delta_indexes[index] -= record_base
                if (
                    record_match_starts is not None
                    and record_match_ends is not None
                ):
                    del record_match_starts[:record_base]
                    del record_match_ends[:record_base]
                number_prefix = bisect_left(
                    record_number_delta_indexes, record_base
                )
                del record_number_delta_indexes[:number_prefix]
                del record_number_deltas[:number_prefix]
                for index in range(len(record_number_delta_indexes)):
                    record_number_delta_indexes[index] -= record_base
                record_base = 0
            del component_lengths[:component_base]
            del component_flags[:component_base]
            source_prefix = 0
            while (
                source_prefix < len(component_source_delta_indexes)
                and component_source_delta_indexes[source_prefix] < component_base
            ):
                source_prefix += 1
            del component_source_delta_indexes[:source_prefix]
            del component_source_deltas[:source_prefix]
            for index in range(len(component_source_delta_indexes)):
                component_source_delta_indexes[index] -= component_base
            char_prefix = 0
            while (
                char_prefix < len(component_char_delta_indexes)
                and component_char_delta_indexes[char_prefix] < component_base
            ):
                char_prefix += 1
            del component_char_delta_indexes[:char_prefix]
            del component_char_deltas[:char_prefix]
            for index in range(len(component_char_delta_indexes)):
                component_char_delta_indexes[index] -= component_base
            for index in range(len(record_component_ends)):
                record_component_ends[index] -= component_base
            component_base = 0
    if retained_bytes == 0 and trailing_empty_lines == 0 and not snapped_empty:
        return
    snapped_bytes = 0
    oldest_offset = write_offset if retained_bytes == count else 0
    while (
        snapped_bytes < retained_bytes
        and retained[(oldest_offset + snapped_bytes) % count] & 0xC0 == 0x80
    ):
        snapped_bytes += 1
    if snapped_bytes:
        drop_metadata(snapped_bytes, oldest_offset)
    if record_base:
        del record_component_ends[:record_base]
        del record_flags[:record_base]
        char_record_prefix = bisect_left(record_char_delta_indexes, record_base)
        del record_char_delta_indexes[:char_record_prefix]
        del record_char_deltas[:char_record_prefix]
        for index in range(len(record_char_delta_indexes)):
            record_char_delta_indexes[index] -= record_base
        if record_match_starts is not None and record_match_ends is not None:
            del record_match_starts[:record_base]
            del record_match_ends[:record_base]
        number_prefix = 0
        while (
            number_prefix < len(record_number_delta_indexes)
            and record_number_delta_indexes[number_prefix] < record_base
        ):
            number_prefix += 1
        del record_number_delta_indexes[:number_prefix]
        del record_number_deltas[:number_prefix]
        for index in range(len(record_number_delta_indexes)):
            record_number_delta_indexes[index] -= record_base
        record_base = 0
    if component_base:
        del component_lengths[:component_base]
        del component_flags[:component_base]
        source_prefix = 0
        while (
            source_prefix < len(component_source_delta_indexes)
            and component_source_delta_indexes[source_prefix] < component_base
        ):
            source_prefix += 1
        del component_source_delta_indexes[:source_prefix]
        del component_source_deltas[:source_prefix]
        for index in range(len(component_source_delta_indexes)):
            component_source_delta_indexes[index] -= component_base
        char_prefix = 0
        while (
            char_prefix < len(component_char_delta_indexes)
            and component_char_delta_indexes[char_prefix] < component_base
        ):
            char_prefix += 1
        del component_char_delta_indexes[:char_prefix]
        del component_char_deltas[:char_prefix]
        for index in range(len(component_char_delta_indexes)):
            component_char_delta_indexes[index] -= component_base
        for index in range(len(record_component_ends)):
            record_component_ends[index] -= component_base
    yield from _iter_ref_exec_tail_snapshot(
        RefExecTailSnapshot(
            retained=retained,
            write_offset=write_offset,
            component_lengths=component_lengths,
            component_flags=component_flags,
            component_source_delta_indexes=component_source_delta_indexes,
            component_source_deltas=component_source_deltas,
            component_char_delta_indexes=component_char_delta_indexes,
            component_char_deltas=component_char_deltas,
            record_component_ends=record_component_ends,
            record_flags=record_flags,
            record_char_delta_indexes=record_char_delta_indexes,
            record_char_deltas=record_char_deltas,
            record_number_delta_indexes=record_number_delta_indexes,
            record_number_deltas=record_number_deltas,
            record_match_starts=record_match_starts,
            record_match_ends=record_match_ends,
            trailing_plain_default=trailing_plain_default,
            trailing_plain_change_indexes=trailing_plain_change_indexes,
            trailing_number_delta_indexes=trailing_number_delta_indexes,
            trailing_number_deltas=trailing_number_deltas,
            trailing_char_delta_indexes=trailing_char_delta_indexes,
            trailing_char_deltas=trailing_char_deltas,
            trailing_match_indexes=trailing_match_indexes,
            trailing_match_starts=trailing_match_starts,
            trailing_match_ends=trailing_match_ends,
            compact_missing=compact_missing,
            retained_bytes=retained_bytes,
            snapped_bytes=snapped_bytes,
            stream_start=stream_start,
            stream_chars=stream_chars,
            line_count=line_count,
            trailing_empty_lines=trailing_empty_lines,
            snapped_empty=snapped_empty,
            snapped_number=snapped_number,
            snapped_char_start=snapped_char_start,
            partial_fallback_char_start=partial_fallback_char_start,
            count=count,
        )
    )


def _ref_exec_sed(lines: Iterable[RefExecLine], start: int, end: int | None, cancelled: threading.Event) -> Iterable[RefExecLine]:
    input_number = 0
    for line in lines:
        _check_ref_exec_cancelled(cancelled)
        if line.metadata_only:
            yield line
            continue
        input_number += 1
        if input_number < start:
            continue
        if end is not None and input_number > end:
            return
        yield line


def _ref_exec_regex_requested(pattern: str, flags: frozenset[str]) -> bool:
    return "E" in flags or any(marker in pattern for marker in ("|", ".*", ".+", ".?", r"\d", r"\w", r"\s")) or bool(re.search(r"\[.+\]", pattern))


def _ref_exec_literal_component_spans(
    line: RefExecLine,
    stage: RefExecStage,
    cancelled: threading.Event,
) -> Iterable[tuple[int, int, RefExecComponent | None, int, int, str | None]]:
    pattern = stage.pattern or ""
    if not pattern:
        component = next(
            (
                candidate
                for candidate in _ref_exec_line_component_view(
                    line, cancelled
                ).components
                if candidate.kind != "synthetic_lf"
            ),
            None,
        )
        if component is None and line.component_view is None:
            component = _ref_exec_component(
                "text",
                line.text,
                cancelled,
                source_start=(line.byte_start, line.char_start),
            )
        position = component.start if component is not None else 0
        yield (0, 0, component, position, position, None)
        return
    components = (
        component
        for component in _ref_exec_line_component_view(line, cancelled).components
        if component.kind != "synthetic_lf"
    )
    compiled_literal = (
        re.compile(re.escape(pattern), re.IGNORECASE)
        if "i" in stage.flags
        else None
    )
    logical_start = 0
    overlap = len(pattern) - 1
    suffix = ""
    next_match_start = 0
    for component in components:
        _check_ref_exec_cancelled(cancelled)
        component_length = component.end - component.start
        if suffix and overlap > 0:
            current_end = min(component.end, component.start + overlap)
            boundary_text = suffix + component.text[component.start:current_end]
            boundary_offset = logical_start - len(suffix)
            boundary = len(suffix)
            search_start = max(0, next_match_start - boundary_offset)
            if compiled_literal is None:
                position = search_start
                while position <= len(boundary_text) - len(pattern):
                    found = boundary_text.find(pattern, position, len(boundary_text))
                    if found < 0:
                        break
                    end = found + len(pattern)
                    if found < boundary < end:
                        global_start = boundary_offset + found
                        global_end = boundary_offset + end
                        yield (
                            global_start,
                            global_end,
                            None,
                            0,
                            0,
                            boundary_text[found:end],
                        )
                        next_match_start = global_end
                        position = max(end, next_match_start - boundary_offset)
                    else:
                        position = found + 1
            else:
                for match in compiled_literal.finditer(
                    boundary_text, search_start, len(boundary_text)
                ):
                    start, end = match.span()
                    if start < boundary < end:
                        global_start = boundary_offset + start
                        global_end = boundary_offset + end
                        yield (
                            global_start,
                            global_end,
                            None,
                            0,
                            0,
                            boundary_text[start:end],
                        )
                        next_match_start = global_end
        if compiled_literal is None:
            position = max(
                component.start,
                component.start + next_match_start - logical_start,
            )
            while position <= component.end - len(pattern):
                found = component.text.find(pattern, position, component.end)
                if found < 0:
                    break
                global_start = logical_start + found - component.start
                global_end = global_start + len(pattern)
                yield (
                    global_start,
                    global_end,
                    component,
                    found,
                    found + len(pattern),
                    None,
                )
                next_match_start = global_end
                position = found + len(pattern)
        else:
            position = max(
                component.start,
                component.start + next_match_start - logical_start,
            )
            for match in compiled_literal.finditer(
                component.text, position, component.end
            ):
                start, end = match.span()
                global_start = logical_start + start - component.start
                global_end = logical_start + end - component.start
                yield (
                    global_start,
                    global_end,
                    component,
                    start,
                    end,
                    None,
                )
                next_match_start = global_end
        if overlap > 0:
            suffix = (
                component.text[component.end - overlap : component.end]
                if component_length >= overlap
                else (
                    suffix + component.text[component.start : component.end]
                )[-overlap:]
            )
        logical_start += component_length


def _ref_exec_source_match(
    line: RefExecLine,
    component: RefExecComponent | None,
    start: int,
    end: int,
) -> tuple[int, int] | None:
    if (
        component is None
        or component.kind != "text"
        or component.source_char_start is None
    ):
        return None
    source_start = component.source_char_start + start - component.start
    return source_start - line.char_start, source_start - line.char_start + end - start


def _ref_exec_logical_source_match(
    line: RefExecLine,
    start: int,
    end: int,
    cancelled: threading.Event,
) -> tuple[RefExecComponent, int, int, tuple[int, int]] | None:
    logical_start = 0
    for component in _ref_exec_line_component_view(line, cancelled).components:
        if component.kind == "synthetic_lf":
            continue
        logical_end = logical_start + component.end - component.start
        if start >= logical_start and end <= logical_end:
            local_start = component.start + start - logical_start
            local_end = component.start + end - logical_start
            source_match = _ref_exec_source_match(
                line, component, local_start, local_end
            )
            if source_match is None:
                return None
            return component, local_start, local_end, source_match
        logical_start = logical_end
    return None


def _ref_exec_line_source_end(
    line: RefExecLine,
    cancelled: threading.Event,
) -> int:
    source_bounds = _ref_exec_source_byte_bounds(line)
    if source_bounds is not None:
        return source_bounds[1]
    line_bytes, _ = _measure_ref_text_checked(line.text, cancelled)
    return line.byte_start + line_bytes + int(line.has_newline)


def _ref_exec_grep(lines: Iterable[RefExecLine], stage: RefExecStage, cancelled: threading.Event) -> Iterable[RefExecLine]:
    pattern = stage.pattern or ""
    use_regex = _ref_exec_regex_requested(pattern, stage.flags)
    only_matching = "o" in stage.flags and "c" not in stage.flags
    compiled = None
    if use_regex:
        if _REGEX is None:
            raise RefExecError("Error: regex support is unavailable")
        normalized = pattern.replace(r"\|", "|")
        try:
            compiled = _REGEX.compile(normalized, _REGEX.IGNORECASE if "i" in stage.flags else 0)
        except (getattr(_REGEX, "error", RuntimeError), RuntimeError) as exc:
            raise RefExecError(f"Error: invalid regex: {exc}") from exc

    def selected() -> Iterable[RefExecLine]:
        count = 0
        budget_start: float | None = None
        last_line = 0
        last_byte = 0
        input_number = 0
        for line in lines:
            _check_ref_exec_cancelled(cancelled)
            if line.metadata_only:
                continue
            input_number += 1
            selected_line = False
            source_match: tuple[int, int] | None = None
            presented_text = None
            if only_matching:
                if compiled is not None:
                    presented_text = _ref_exec_materialize_line(
                        line, cancelled, include_synthetic_lf=False
                    )
                    if budget_start is None:
                        budget_start = time.monotonic()
                    remaining = REF_EXEC_REGEX_BUDGET_SECONDS - (
                        time.monotonic() - budget_start
                    )
                    if remaining <= 0:
                        raise RefExecError(
                            f"Error: regex timeout; last_completed_byte={last_byte} last_completed_line={last_line}; narrow with sed -n or literal grep"
                        )
                    regex_matches = iter(
                        compiled.finditer(
                            presented_text,
                            timeout=min(REF_EXEC_REGEX_BUDGET_SECONDS, remaining),
                        )
                    )
                    matches = (
                        (match.span(), match.group(0), None, 0, 0)
                        for match in regex_matches
                    )
                else:
                    matches = (
                        (
                            (start, end),
                            crossing_fragment or pattern,
                            component,
                            local_start,
                            local_end,
                        )
                        for start, end, component, local_start, local_end, crossing_fragment in _ref_exec_literal_component_spans(
                            line,
                            stage,
                            cancelled=cancelled,
                        )
                    )
                measured_text: str | None = None
                measured_origin = 0
                measured_end = 0
                measured_source_byte_start = 0
                measured_bytes = 0
                while True:
                    _check_ref_exec_cancelled(cancelled)
                    if compiled is not None:
                        remaining = REF_EXEC_REGEX_BUDGET_SECONDS - (
                            time.monotonic() - budget_start
                        )
                        if remaining <= 0:
                            raise RefExecError(
                                f"Error: regex timeout; last_completed_byte={last_byte} last_completed_line={last_line}; narrow with sed -n or literal grep"
                            )
                    try:
                        match_data = next(matches)
                    except StopIteration:
                        break
                    except TimeoutError as exc:
                        raise RefExecError(
                            f"Error: regex timeout; last_completed_byte={last_byte} last_completed_line={last_line}; narrow with sed -n or literal grep"
                        ) from exc
                    (match_start, match_end), fragment, component, local_start, local_end = match_data
                    if match_end == match_start:
                        continue
                    source_match = _ref_exec_source_match(
                        line, component, local_start, local_end
                    )
                    if compiled is not None:
                        logical_source_match = _ref_exec_logical_source_match(
                            line,
                            match_start,
                            match_end,
                            cancelled,
                        )
                        if logical_source_match is not None:
                            component, local_start, local_end, source_match = (
                                logical_source_match
                            )
                    source_backed = source_match is not None
                    source_match_start = source_match[0] if source_match is not None else 0
                    source_prefix_bytes = 0
                    if source_backed:
                        measurement_text = (
                            component.text if component is not None else line.text
                        )
                        measurement_origin = (
                            component.start if component is not None else 0
                        )
                        measurement_start = (
                            local_start
                            if component is not None
                            else source_match_start
                        )
                        measurement_end = (
                            local_end
                            if component is not None
                            else source_match_start + match_end - match_start
                        )
                        measurement_source_byte_start = (
                            component.source_byte_start
                            if component is not None
                            and component.source_byte_start is not None
                            else line.byte_start
                        )
                        if (
                            measured_text is measurement_text
                            and measured_origin == measurement_origin
                            and measured_source_byte_start
                            == measurement_source_byte_start
                            and measured_end <= measurement_start
                        ):
                            source_prefix_bytes = measured_bytes + (
                                _ref_exec_utf8_range_bytes(
                                    measurement_text,
                                    measured_end,
                                    measurement_start,
                                    cancelled,
                                )
                            )
                        else:
                            source_prefix_bytes = _ref_exec_utf8_range_bytes(
                                measurement_text,
                                measurement_origin,
                                measurement_start,
                                cancelled,
                            )
                        measured_bytes = source_prefix_bytes + (
                            _ref_exec_utf8_range_bytes(
                                measurement_text,
                                measurement_start,
                                measurement_end,
                                cancelled,
                            )
                        )
                        measured_text = measurement_text
                        measured_origin = measurement_origin
                        measured_end = measurement_end
                        measured_source_byte_start = measurement_source_byte_start
                    else:
                        measured_text = None
                    yield replace(
                        line,
                        text=(
                            fragment
                            if compiled is not None
                            else (
                                component.text[local_start:local_end]
                                if component is not None
                                else fragment
                            )
                        ),
                        byte_start=(
                            component.source_byte_start + source_prefix_bytes
                            if source_backed
                            and component is not None
                            and component.source_byte_start is not None
                            else line.byte_start + source_prefix_bytes
                        ),
                        char_start=(
                            line.char_start + source_match_start
                            if source_backed
                            else line.char_start
                        ),
                        match_start=None,
                        match_end=None,
                        display_prefix=(
                            f"{input_number}:" if "n" in stage.flags else ""
                        ),
                        has_newline=True,
                        byte_range=None,
                        metadata_only=False,
                        atomic_match=True,
                        component_view=None,
                    )
                last_line = line.number
                last_byte = _ref_exec_line_source_end(line, cancelled)
                continue
            if compiled is not None:
                presented_text = _ref_exec_materialize_line(
                    line, cancelled, include_synthetic_lf=False
                )
                if budget_start is None:
                    budget_start = time.monotonic()
                remaining = REF_EXEC_REGEX_BUDGET_SECONDS - (time.monotonic() - budget_start)
                if remaining <= 0:
                    raise RefExecError(
                        f"Error: regex timeout; last_completed_byte={last_byte} last_completed_line={last_line}; narrow with sed -n or literal grep"
                    )
                try:
                    # regex requires one contiguous string for cross-boundary matches.
                    # Keep that unavoidable temporary to one current logical line and
                    # only when a prior stage contributed presentation text.
                    match = compiled.search(
                        presented_text,
                        timeout=min(REF_EXEC_REGEX_BUDGET_SECONDS, remaining),
                    )
                except TimeoutError as exc:
                    raise RefExecError(
                        f"Error: regex timeout; last_completed_byte={last_byte} last_completed_line={last_line}; narrow with sed -n or literal grep"
                    ) from exc
                if match is not None:
                    selected_line = True
                    match_start, match_end = match.span()
                    logical_source_match = _ref_exec_logical_source_match(
                        line,
                        match_start,
                        match_end,
                        cancelled,
                    )
                    if logical_source_match is not None:
                        _, _, _, source_match = logical_source_match
            else:
                literal_match = next(
                    iter(
                        _ref_exec_literal_component_spans(
                            line,
                            stage,
                            cancelled=cancelled,
                        )
                    ),
                    None,
                )
                selected_line = literal_match is not None
                if literal_match is not None:
                    _, _, component, local_start, local_end, _ = literal_match
                    source_match = _ref_exec_source_match(
                        line, component, local_start, local_end
                    )
            last_line = line.number
            last_byte = _ref_exec_line_source_end(line, cancelled)
            if not selected_line:
                continue
            count += 1
            if "c" not in stage.flags:
                display_prefix = (
                    f"{input_number}:" if "n" in stage.flags else ""
                )
                component_view = line.component_view
                if component_view is not None and display_prefix:
                    component_view = RefExecComponentView(
                        (
                            _ref_exec_component(
                                "display_prefix", display_prefix, cancelled
                            ),
                            *component_view.components,
                        )
                    )
                    display_prefix = ""
                elif component_view is None:
                    display_prefix += line.display_prefix
                yield replace(
                    line,
                    match_start=source_match[0] if source_match is not None else None,
                    match_end=source_match[1] if source_match is not None else None,
                    display_prefix=display_prefix,
                    component_view=component_view,
                )
        if "c" in stage.flags:
            yield RefExecLine(str(count), 1, 0, 0, False)

    return selected()


def _count_ref_words_checked(
    text: str,
    cancelled: threading.Event,
    *,
    prefix: str = "",
) -> int:
    count = 0
    previous_ended_in_word = False
    for part in (prefix, text):
        for offset in range(0, len(part), REF_TEXT_HASH_CHUNK_CHARS):
            _check_ref_exec_cancelled(cancelled)
            chunk = part[offset : offset + REF_TEXT_HASH_CHUNK_CHARS]
            chunk_count = sum(1 for _ in re.finditer(r"\S+", chunk))
            if previous_ended_in_word and chunk and not chunk[0].isspace():
                chunk_count -= 1
            count += chunk_count
            previous_ended_in_word = bool(chunk) and not chunk[-1].isspace()
    return count


def _ref_exec_wc(lines: Iterable[RefExecLine], flag: str, cancelled: threading.Event) -> Iterable[RefExecLine]:
    line_count = 0
    word_count = 0
    byte_count = 0
    for line in lines:
        _check_ref_exec_cancelled(cancelled)
        if line.metadata_only:
            continue
        line_count += 1
        if line.component_view is None:
            word_count += _count_ref_words_checked(
                line.text, cancelled, prefix=line.display_prefix
            )
            encoded_bytes, _ = _measure_ref_text_parts_checked(
                (line.display_prefix, line.text), cancelled
            )
            byte_count += encoded_bytes + int(line.has_newline)
            continue
        previous_ended_in_word = False
        for component in line.component_view.components:
            byte_count += component.utf8_bytes
            for offset in range(
                component.start, component.end, REF_TEXT_HASH_CHUNK_CHARS
            ):
                _check_ref_exec_cancelled(cancelled)
                chunk_end = min(
                    component.end, offset + REF_TEXT_HASH_CHUNK_CHARS
                )
                chunk = component.text[offset:chunk_end]
                chunk_count = sum(1 for _ in re.finditer(r"\S+", chunk))
                if previous_ended_in_word and chunk and not chunk[0].isspace():
                    chunk_count -= 1
                word_count += chunk_count
                previous_ended_in_word = bool(chunk) and not chunk[-1].isspace()
    value = {"l": line_count, "w": word_count, "c": byte_count}[flag]
    yield RefExecLine(str(value), 1, 0, 0, False)


def _ref_exec_stat(entry: RefCatalogEntry, cancelled: threading.Event) -> Iterable[RefExecLine]:
    line_count = 0
    word_count = 0
    character_count = 0
    for line in _iter_ref_source_lines(entry.source, cancelled):
        line_count += 1
        word_count += _count_ref_words_checked(line.text, cancelled)
        character_count += len(line.text) + int(line.has_newline)
    manifest = entry.manifest
    text = (
        f"ref={manifest.ref} kind={manifest.ref.split(':', 1)[0]} utf8_bytes={manifest.utf8_bytes} "
        f"lines={line_count} words={word_count} chars={character_count} sha256={manifest.sha256}"
    )
    yield RefExecLine(text, 1, 0, 0, False)


def _ref_exec_response_fits(
    text: str,
    *,
    threshold_tokens: int,
    encoder: Any,
    cancelled: threading.Event,
) -> bool:
    encoded_bytes, _ = _measure_ref_text_checked(text, cancelled)
    if encoded_bytes > REF_EXEC_RESPONSE_MAX_BYTES:
        return False
    if encoder is None:
        return encoded_bytes < threshold_tokens
    token_count = _ref_exec_encode_text_token_count(encoder, text)
    if token_count is None:
        return encoded_bytes < threshold_tokens
    return token_count < threshold_tokens


def _ref_exec_truncated_marker(next_command: str) -> str:
    payload = json.dumps(
        {"next": next_command},
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    return (
        "\n<agent_ref_truncated>"
        f"{payload}"
        "</agent_ref_truncated>"
    )


def _ref_exec_truncated_prefix(
    text: str,
    *,
    marker: str,
    continuation_ref: str | None = None,
    threshold_tokens: int,
    encoder: Any,
    cancelled: threading.Event,
) -> str:
    marker_bytes, _ = _measure_ref_text_checked(marker, cancelled)
    bounded_text = _ref_exec_utf8_prefix(
        text,
        max(0, REF_EXEC_RESPONSE_MAX_BYTES - marker_bytes),
        cancelled,
    )
    low = 0
    high = len(bounded_text)
    while low < high:
        midpoint = (low + high + 1) // 2
        prefix = bounded_text[:midpoint]
        prefix_bytes, _ = _measure_ref_text_checked(prefix, cancelled)
        candidate_marker = (
            marker
            if continuation_ref is None
            else _ref_exec_truncated_marker(
                f"tail -c +{prefix_bytes + 1} {continuation_ref}"
            )
        )
        candidate = prefix + candidate_marker
        if _ref_exec_response_fits(
            candidate,
            threshold_tokens=threshold_tokens,
            encoder=encoder,
            cancelled=cancelled,
        ):
            low = midpoint
        else:
            high = midpoint - 1
    prefix = bounded_text[:low]
    prefix_bytes, _ = _measure_ref_text_checked(prefix, cancelled)
    return prefix + (
        marker
        if continuation_ref is None
        else _ref_exec_truncated_marker(
            f"tail -c +{prefix_bytes + 1} {continuation_ref}"
        )
    )


def _ref_exec_component_view_prefix(
    view: RefExecComponentView,
    max_bytes: int,
    cancelled: threading.Event,
) -> str:
    parts: list[str] = []
    remaining = max_bytes
    for component in view.components:
        if remaining <= 0:
            break
        if component.utf8_bytes <= remaining:
            parts.append(component.text[component.start : component.end])
            remaining -= component.utf8_bytes
            continue
        end, retained = _ref_exec_component_prefix_index(
            component, remaining, cancelled
        )
        parts.append(component.text[component.start:end])
        remaining -= retained
        break
    return "".join(parts)


def _ref_exec_grep_excerpt(
    line: RefExecLine,
    *,
    threshold_tokens: int,
    encoder: Any,
    cancelled: threading.Event,
) -> str:
    match_start = line.match_start or 0
    match_end = line.match_end if line.match_end is not None else match_start
    if line.component_view is None:
        source_text = line.text
        source_start = 0
        source_end = len(source_text)
        display_prefix = line.display_prefix
    else:
        text_component = next(
            (
                component
                for component in line.component_view.components
                if component.kind == "text"
            ),
            None,
        )
        if text_component is None:
            raise RefExecError("Error: grep excerpt has no source-backed text")
        source_text = text_component.text
        source_start = text_component.start
        source_end = text_component.end
        match_start += source_start
        match_end += source_start
        display_prefix = _ref_exec_materialize_components(
            (
                component
                for component in line.component_view.components
                if component.kind == "display_prefix"
            )
        )
    line_bytes = _ref_exec_utf8_range_bytes(
        source_text, source_start, source_end, cancelled
    )
    prefix_bytes = _ref_exec_utf8_range_bytes(
        source_text, source_start, match_start, cancelled
    )
    match_bytes = _ref_exec_utf8_range_bytes(
        source_text, match_start, match_end, cancelled
    )
    display_prefix_bytes, _ = _measure_ref_text_checked(display_prefix, cancelled)
    absolute_byte_start = line.byte_start + prefix_bytes
    absolute_char_start = line.char_start + match_start - source_start
    left = max(source_start, match_start - 8_192)
    right = min(source_end, max(match_end, match_start + 1) + 8_192)
    while True:
        omitted_prefix = _ref_exec_utf8_range_bytes(
            source_text, source_start, left, cancelled
        )
        visible_end_bytes = _ref_exec_utf8_range_bytes(
            source_text, source_start, right, cancelled
        )
        omitted_suffix = line_bytes - visible_end_bytes
        marker_payload = json.dumps(
            {
                "line": line.number,
                "match_byte_start": absolute_byte_start,
                "match_byte_end": absolute_byte_start + match_bytes,
                "match_char_start": absolute_char_start,
                "match_char_end": line.char_start + match_end - source_start,
                "omitted_prefix_bytes": omitted_prefix,
                "omitted_suffix_bytes": omitted_suffix,
            },
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        marker = f"\n<agent_ref_excerpt>{marker_payload}</agent_ref_excerpt>"
        visible_bytes = visible_end_bytes - omitted_prefix
        marker_bytes, _ = _measure_ref_text_checked(marker, cancelled)
        if display_prefix_bytes + visible_bytes + marker_bytes > REF_EXEC_RESPONSE_MAX_BYTES:
            if left >= match_start and right <= match_end:
                raise RefExecError("Error: response budget cannot contain the complete grep match")
            left = min(match_start, left + max(1, (match_start - left) // 2))
            right = max(match_end, right - max(1, (right - match_end) // 2))
            continue
        candidate = display_prefix + source_text[left:right] + marker
        if _ref_exec_response_fits(
            candidate,
            threshold_tokens=threshold_tokens,
            encoder=encoder,
            cancelled=cancelled,
        ):
            return candidate
        if left >= match_start and right <= match_end:
            raise RefExecError("Error: response budget cannot contain the complete grep match")
        left = min(match_start, left + max(1, (match_start - left) // 2))
        right = max(match_end, right - max(1, (right - match_end) // 2))


def _ref_exec_format_byte_range(start: int, end: int | None) -> str:
    return f"{start}-{'*' if end is None else end}"


def _ref_exec_byte_range_marker(
    byte_range: RefExecByteRange,
    *,
    continuation: bool = False,
    next_command: str | None = None,
) -> str:
    metadata = {
        "actual": (
            None
            if byte_range.actual_empty
            or byte_range.actual_end is not None
            and byte_range.actual_end < byte_range.actual_start
            else _ref_exec_format_byte_range(
                byte_range.actual_start, byte_range.actual_end
            )
        ),
        "requested": _ref_exec_format_byte_range(
            byte_range.requested_start, byte_range.requested_end
        ),
    }
    if continuation:
        metadata["next"] = next_command or "wc|grep|head|tail|sed"
    payload = json.dumps(
        metadata,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"\n<agent_ref_range>{payload}</agent_ref_range>"


def _ref_exec_truncated_byte_response(
    text: str,
    *,
    byte_range: RefExecByteRange,
    continuation_ref: str | None = None,
    threshold_tokens: int,
    encoder: Any,
    cancelled: threading.Event,
) -> str:
    bounded_text = _ref_exec_utf8_prefix(text, REF_EXEC_RESPONSE_MAX_BYTES, cancelled)
    low = 0
    high = len(bounded_text)
    result = ""
    while low <= high:
        midpoint = (low + high) // 2
        prefix = bounded_text[:midpoint]
        prefix_bytes, _ = _measure_ref_text_checked(prefix, cancelled)
        actual_end = byte_range.actual_start + prefix_bytes - 1
        marker_range = replace(
            byte_range,
            actual_end=actual_end,
            marked=True,
            actual_empty=prefix_bytes == 0,
        )
        next_command = None
        if continuation_ref is not None:
            next_command = f"tail -c +{actual_end + 1} {continuation_ref}"
            if byte_range.requested_end is not None:
                remaining = max(0, byte_range.requested_end - actual_end)
                next_command += f" | head -c {remaining}"
        candidate = prefix + _ref_exec_byte_range_marker(
            marker_range,
            continuation=True,
            next_command=next_command,
        )
        if _ref_exec_response_fits(
            candidate,
            threshold_tokens=threshold_tokens,
            encoder=encoder,
            cancelled=cancelled,
        ):
            result = candidate
            low = midpoint + 1
        else:
            high = midpoint - 1
    return result


def _collect_ref_exec_response(
    lines: Iterable[RefExecLine],
    *,
    continuation_ref: str | None,
    final_grep: bool,
    preserve_source_newlines: bool,
    threshold_tokens: int,
    encoder: Any,
    cancelled: threading.Event,
) -> str:
    response = ""
    response_bytes = 0
    emitted_output = False
    selected_byte_range: RefExecByteRange | None = None
    atomic_boundaries = [0]
    for line in lines:
        _check_ref_exec_cancelled(cancelled)
        if line.byte_range is not None:
            current_range = line.byte_range
            if selected_byte_range is None or (
                selected_byte_range.requested_start,
                selected_byte_range.requested_end,
            ) != (current_range.requested_start, current_range.requested_end):
                selected_byte_range = current_range
            else:
                existing_has_actual = not selected_byte_range.actual_empty
                current_has_actual = not current_range.actual_empty
                selected_byte_range = replace(
                    current_range,
                    actual_start=(
                        selected_byte_range.actual_start
                        if existing_has_actual
                        else current_range.actual_start
                    ),
                    actual_end=(
                        current_range.actual_end
                        if current_has_actual
                        else selected_byte_range.actual_end
                    ),
                    marked=selected_byte_range.marked or current_range.marked,
                    actual_empty=not (existing_has_actual or current_has_actual),
                )
            if line.metadata_only:
                continue
        separator = "\n" if emitted_output and not preserve_source_newlines else ""
        if line.component_view is None:
            line_ending = "\n" if preserve_source_newlines and line.has_newline else ""
            line_bytes, _ = _measure_ref_text_parts_checked(
                (separator, line.display_prefix, line.text, line_ending), cancelled
            )
        else:
            line_ending = ""
            line_bytes = len(separator.encode("utf-8")) + sum(
                component.utf8_bytes
                for component in line.component_view.components
                if preserve_source_newlines or component.kind != "synthetic_lf"
            )
        complete_bytes = response_bytes + line_bytes
        candidate: str | None = None
        if complete_bytes <= REF_EXEC_RESPONSE_MAX_BYTES:
            if line.component_view is None:
                presented_line = line.display_prefix + line.text
            else:
                presented_line = _ref_exec_materialize_line(
                    line,
                    cancelled,
                    include_synthetic_lf=preserve_source_newlines,
                )
            candidate = response + separator + presented_line + line_ending
            if selected_byte_range is not None and not final_grep:
                response = candidate
                response_bytes = complete_bytes
                emitted_output = True
                if line.atomic_match:
                    atomic_boundaries.append(len(response))
                continue
            if _ref_exec_response_fits(
                candidate,
                threshold_tokens=threshold_tokens,
                encoder=encoder,
                cancelled=cancelled,
            ):
                response = candidate
                response_bytes = complete_bytes
                emitted_output = True
                if line.atomic_match:
                    atomic_boundaries.append(len(response))
                continue
        if line.atomic_match:
            if not emitted_output:
                return "Error: complete grep match exceeds the response budget; page source bytes with tail -c +N REF"
            marker = _ref_exec_truncated_marker("wc|grep|head|tail|sed")
            for boundary in reversed(atomic_boundaries):
                atomic_response = response[:boundary] + marker
                if _ref_exec_response_fits(
                    atomic_response,
                    threshold_tokens=threshold_tokens,
                    encoder=encoder,
                    cancelled=cancelled,
                ):
                    return atomic_response
            return marker
        if final_grep and line.match_start is not None and not emitted_output:
            return _ref_exec_grep_excerpt(
                line,
                threshold_tokens=threshold_tokens,
                encoder=encoder,
                cancelled=cancelled,
            )
        marker = _ref_exec_truncated_marker("wc|grep|head|tail|sed")
        if candidate is None:
            remaining_bytes = max(
                0,
                REF_EXEC_RESPONSE_MAX_BYTES - response_bytes - len(separator),
            )
            if line.component_view is None:
                display_prefix = _ref_exec_utf8_prefix(
                    line.display_prefix, remaining_bytes, cancelled
                )
                display_prefix_bytes, _ = _measure_ref_text_checked(
                    display_prefix, cancelled
                )
                source_prefix = (
                    _ref_exec_utf8_prefix(
                        line.text,
                        remaining_bytes - display_prefix_bytes,
                        cancelled,
                    )
                    if display_prefix == line.display_prefix
                    else ""
                )
                line_prefix = display_prefix + source_prefix
            else:
                line_prefix = _ref_exec_component_view_prefix(
                    line.component_view, remaining_bytes, cancelled
                )
            candidate = response + separator + line_prefix
        if selected_byte_range is not None:
            return _ref_exec_truncated_byte_response(
                candidate,
                byte_range=selected_byte_range,
                continuation_ref=continuation_ref,
                threshold_tokens=threshold_tokens,
                encoder=encoder,
                cancelled=cancelled,
            )
        return _ref_exec_truncated_prefix(
            candidate,
            marker=marker,
            continuation_ref=continuation_ref,
            threshold_tokens=threshold_tokens,
            encoder=encoder,
            cancelled=cancelled,
        )
    if selected_byte_range is not None and selected_byte_range.marked:
        candidate = response + _ref_exec_byte_range_marker(selected_byte_range)
        if _ref_exec_response_fits(
            candidate,
            threshold_tokens=threshold_tokens,
            encoder=encoder,
            cancelled=cancelled,
        ):
            return candidate
        return _ref_exec_truncated_byte_response(
            response,
            byte_range=selected_byte_range,
            continuation_ref=continuation_ref,
            threshold_tokens=threshold_tokens,
            encoder=encoder,
            cancelled=cancelled,
        )
    if selected_byte_range is not None and not _ref_exec_response_fits(
        response,
        threshold_tokens=threshold_tokens,
        encoder=encoder,
        cancelled=cancelled,
    ):
        return _ref_exec_truncated_byte_response(
            response,
            byte_range=selected_byte_range,
            continuation_ref=continuation_ref,
            threshold_tokens=threshold_tokens,
            encoder=encoder,
            cancelled=cancelled,
        )
    return response


def _execute_ref_reader_sync(
    stages: tuple[RefExecStage, ...],
    catalog: tuple[RefCatalogEntry, ...],
    *,
    threshold_tokens: int,
    encoder: Any,
    cancelled: threading.Event,
) -> str:
    first = stages[0]
    verified_source: Iterable[RefExecLine] | None = None
    if first.command == "ls":
        lines: Iterable[RefExecLine] = (
            RefExecLine(entry.manifest.ref, index, 0, 0, False)
            for index, entry in enumerate(catalog, 1)
            if first.list_kind is None
            or entry.manifest.ref.startswith(f"{first.list_kind}:")
        )
    else:
        requested_hash = parse_ref(first.ref or "") if first.ref else None
        entry = next(
            (
                candidate
                for candidate in catalog
                if requested_hash is not None
                and (candidate_hash := parse_ref(candidate.manifest.ref)) is not None
                and candidate_hash.value == requested_hash.value
            ),
            None,
        )
        if entry is None:
            raise RefExecError(
                "Error: externalized ref is not available in this binding. Expected REF: tool:<64 hex> or history:<64 hex>"
            )
        first_is_byte_stage = first.byte_count is not None or first.byte_start is not None
        if first.command in {"grep", "wc"} or first_is_byte_stage:
            verified_source = _iter_verified_ref_source_lines(entry, cancelled)
            lines = verified_source
        else:
            measured_bytes, measured_hash = _measure_ref_source_checked(entry.source, cancelled)
            if measured_bytes != entry.manifest.utf8_bytes or measured_hash != entry.manifest.sha256:
                raise RefExecError("Error: externalized ref integrity verification failed")
            lines = _ref_exec_stat(entry, cancelled) if first.command == "stat" else _iter_ref_source_lines(entry.source, cancelled)
        if first.command == "head":
            lines = (
                _ref_exec_head_bytes(lines, first.byte_count, cancelled)
                if first.byte_count is not None
                else _ref_exec_head(lines, first.count or 0, cancelled)
            )
        elif first.command == "tail":
            if first.byte_start is not None:
                lines = _ref_exec_tail_from_bytes(lines, first.byte_start, cancelled)
            elif first.byte_count is not None:
                lines = _ref_exec_tail_bytes(lines, first.byte_count, cancelled)
            else:
                count = first.count or 0
                if count == 0:
                    lines = iter(())
                else:
                    total = _ref_exec_source_line_count(entry.source)
                    lines = _ref_exec_sed(
                        lines, max(1, total - count + 1), None, cancelled
                    )
        elif first.command == "sed":
            lines = _ref_exec_sed(lines, first.start_line or 1, first.end_line, cancelled)
        elif first.command == "grep":
            lines = _ref_exec_grep(lines, first, cancelled)
        elif first.command == "wc":
            lines = _ref_exec_wc(lines, next(iter(first.flags)), cancelled)
    for stage in stages[1:]:
        if stage.command == "head":
            lines = (
                _ref_exec_head_bytes(lines, stage.byte_count, cancelled)
                if stage.byte_count is not None
                else _ref_exec_head(lines, stage.count or 0, cancelled)
            )
        elif stage.command == "tail":
            if stage.byte_start is not None:
                lines = _ref_exec_tail_from_bytes(lines, stage.byte_start, cancelled)
            elif stage.byte_count is not None:
                lines = _ref_exec_tail_bytes(lines, stage.byte_count, cancelled)
            else:
                lines = _ref_exec_tail(lines, stage.count or 0, cancelled)
        elif stage.command == "sed":
            lines = _ref_exec_sed(lines, stage.start_line or 1, stage.end_line, cancelled)
        elif stage.command == "grep":
            lines = _ref_exec_grep(lines, stage, cancelled)
        elif stage.command == "wc":
            lines = _ref_exec_wc(lines, next(iter(stage.flags)), cancelled)
    final = stages[-1]
    bounded_source_range = (
        len(stages) == 2
        and first.command == "tail"
        and first.byte_start is not None
        and final.command == "head"
        and final.byte_count is not None
    )
    if bounded_source_range:
        # The preview's recovery command is tail -c +N REF | head -c M.
        # head's input-relative range must retain the original source window
        # so every subsequent page stops before the already-visible tail.
        def source_ranges(selected: Iterable[RefExecLine]) -> Iterable[RefExecLine]:
            source_start = None
            for line in selected:
                byte_range = line.byte_range
                if byte_range is not None:
                    if source_start is None and not byte_range.actual_empty:
                        source_start = byte_range.actual_start
                    line = replace(
                        line,
                        byte_range=replace(
                            byte_range,
                            requested_start=first.byte_start,
                            requested_end=(source_start or first.byte_start) + final.byte_count - 1,
                        ),
                    )
                yield line

        lines = source_ranges(lines)
    continuation_ref = (
        first.ref
        if bounded_source_range
        or len(stages) == 1
        and (first.command == "cat" or first.command == "tail" and first.byte_start is not None)
        else None
    )
    response = _collect_ref_exec_response(
        lines,
        continuation_ref=continuation_ref,
        final_grep=final.command == "grep" and "c" not in final.flags,
        preserve_source_newlines=(
            len(stages) == 1 and first.command in {"cat", "head"}
        )
        or final.byte_count is not None
        or final.byte_start is not None,
        threshold_tokens=threshold_tokens,
        encoder=encoder,
        cancelled=cancelled,
    )
    if verified_source is not None:
        for _ in verified_source:
            _check_ref_exec_cancelled(cancelled)
    return response
RefTextMeasurement: TypeAlias = tuple[int, int, str]


def _measure_ref_text(text: str) -> RefTextMeasurement | None:
    digest = hashlib.sha256()
    utf8_bytes = 0
    line_count = 0
    for offset in range(0, len(text), REF_TEXT_HASH_CHUNK_CHARS):
        chunk = text[offset : offset + REF_TEXT_HASH_CHUNK_CHARS]
        try:
            encoded = chunk.encode("utf-8")
        except UnicodeEncodeError:
            return None
        utf8_bytes += len(encoded)
        line_count += chunk.count("\n")
        digest.update(encoded)
    if text and not text.endswith("\n"):
        line_count += 1
    return utf8_bytes, line_count, digest.hexdigest()


def _classify_ref_text_sync(
    text: str,
    *,
    threshold_tokens: int,
    encoder: Any = None,
) -> RefTextClassification:
    utf8_bytes = 0
    line_count = 0
    for offset in range(0, len(text), REF_TEXT_HASH_CHUNK_CHARS):
        chunk = text[offset : offset + REF_TEXT_HASH_CHUNK_CHARS]
        try:
            utf8_bytes += len(chunk.encode("utf-8"))
        except UnicodeEncodeError:
            return RefTextClassification(
                eligible=False,
                utf8_bytes=None,
                sha256=None,
                line_count=None,
            )
        line_count += chunk.count("\n")
    if text and not text.endswith("\n"):
        line_count += 1
    eligible = utf8_bytes > REF_EXEC_CLASSIFY_EXACT_ENCODE_MAX_BYTES
    resolved_encoder = encoder
    if not eligible:
        if resolved_encoder is None:
            resolved_encoder, _ = _ref_exec_get_tiktoken_encoder()
        if resolved_encoder is not None:
            token_count = _ref_exec_encode_text_token_count(resolved_encoder, text)
            eligible = token_count is not None and token_count >= threshold_tokens
    if not eligible:
        return RefTextClassification(
            eligible=False,
            utf8_bytes=utf8_bytes,
            sha256=None,
            line_count=line_count,
        )
    measurement = _measure_ref_text(text)
    if measurement is None:
        return RefTextClassification(
            eligible=False,
            utf8_bytes=None,
            sha256=None,
            line_count=None,
        )
    utf8_bytes, line_count, text_hash = measurement
    return RefTextClassification(
        eligible=True,
        utf8_bytes=utf8_bytes,
        sha256=text_hash,
        line_count=line_count,
    )


async def classify_ref_text(
    text: str,
    *,
    threshold_tokens: int,
    encoder: Any = None,
) -> RefTextClassification:
    return await asyncio.to_thread(
        _classify_ref_text_sync,
        text,
        threshold_tokens=threshold_tokens,
        encoder=encoder,
    )


def _native_tool_names_by_call_id(messages: list[dict[str, Any]]) -> dict[str, str]:
    candidate_names: dict[str, list[str | None]] = {}
    for assistant_message in messages:
        if assistant_message.get("role") != "assistant":
            continue
        tool_calls = assistant_message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tool_call in tool_calls:
            function = tool_call.get("function") if isinstance(tool_call, dict) else None
            call_id = tool_call.get("id") if isinstance(tool_call, dict) else None
            name = function.get("name") if isinstance(function, dict) else None
            if isinstance(call_id, str) and call_id:
                candidate_names.setdefault(call_id, []).append(
                    name if isinstance(name, str) and name else None
                )
    names_by_call_id: dict[str, str] = {}
    for call_id, names in candidate_names.items():
        if REF_EXEC_TOOL_NAME in names:
            names_by_call_id[call_id] = REF_EXEC_TOOL_NAME
        elif len(valid_names := {name for name in names if name is not None}) == 1:
            names_by_call_id[call_id] = next(iter(valid_names))
        else:
            names_by_call_id[call_id] = "unknown"
    return names_by_call_id

def _render_tool_ref_preview_sync(
    text: str,
    ref: str,
    utf8_bytes: int,
    *,
    threshold_tokens: int,
    encoder: Any,
) -> str | None:
    """Keep a near-limit head/tail preview with byte-exact middle recovery.

    Match Core's d40225da3b03 contract: the marker counts against both caps,
    and a preview the token counter cannot measure is judged by the same
    byte upper bound the reader uses. Only bounded edge fragments are
    copied or tokenized, even when the source is a single huge line.
    """
    if utf8_bytes < 2:
        return None
    cancelled = threading.Event()
    marker_overhead = len(
        _ref_exec_truncated_marker(
            f"tail -c +{utf8_bytes + 1} {ref} | head -c {utf8_bytes}"
        )
    ) + 1
    maximum = min(utf8_bytes - 1, REF_EXEC_RESPONSE_MAX_BYTES - marker_overhead)
    if maximum < 0:
        return None
    # UTF-8 uses at least one byte per character. These edge windows suffice
    # for every candidate without encoding or indexing the complete source.
    head_bytes = text[:maximum].encode("utf-8")
    tail_bytes = text[-maximum:].encode("utf-8") if maximum else b""

    def preview_at(prefix_end: int, suffix_start: int) -> str | None:
        if not 0 <= prefix_end <= suffix_start <= len(text):
            return None
        prefix = text[:prefix_end]
        suffix = text[suffix_start:]
        prefix_size = len(prefix.encode("utf-8"))
        omitted = utf8_bytes - prefix_size - len(suffix.encode("utf-8"))
        if omitted <= 0:
            return None
        command = f"tail -c +{prefix_size + 1} {ref} | head -c {omitted}"
        return prefix + _ref_exec_truncated_marker(command) + "\n" + suffix

    def fits(candidate: str | None) -> bool:
        if candidate is None:
            return False
        return _ref_exec_response_fits(
            candidate,
            threshold_tokens=threshold_tokens,
            encoder=encoder,
            cancelled=cancelled,
        )

    best = None
    prefix_end, suffix_start = 0, len(text)
    low, high = 0, maximum
    while low <= high:
        retained = (low + high) // 2
        prefix = head_bytes[: retained // 2].decode("utf-8", errors="ignore")
        suffix_size = retained - len(prefix.encode("utf-8"))
        suffix = tail_bytes[-suffix_size:].decode("utf-8", errors="ignore") if suffix_size else ""
        ends = (len(prefix), len(text) - len(suffix))
        candidate = preview_at(*ends)
        if fits(candidate):
            best, (prefix_end, suffix_start) = candidate, ends
            low = retained + 1
        else:
            high = retained - 1
    if best is None:
        return None
    # As in Core, polish each edge after the byte search. The cap bounds
    # work for token counters whose result is not monotone in text length.
    for _ in range(8):
        grew = False
        for ends in ((prefix_end + 1, suffix_start), (prefix_end, suffix_start - 1)):
            candidate = preview_at(*ends)
            if fits(candidate):
                best, (prefix_end, suffix_start) = candidate, ends
                grew = True
        if not grew:
            break
    return best

def _cached_tool_ref_preview_sync(
    text: str,
    ref: str,
    utf8_bytes: int,
    *,
    threshold_tokens: int,
    encoder: Any,
    cache: dict[tuple[str, int, int], tuple[Any, str]],
) -> str | None:
    if encoder is None:
        encoder, _ = _ref_exec_get_tiktoken_encoder()
    key = (ref, threshold_tokens, id(encoder))
    cached = cache.get(key)
    if cached is not None:
        return cached[1]
    preview = _render_tool_ref_preview_sync(
        text, ref, utf8_bytes, threshold_tokens=threshold_tokens, encoder=encoder
    )
    if preview is not None:
        # Retain the encoder to prevent ID reuse within this run. The
        # cache holds bounded renders, not raw sources or reader bindings.
        cache[key] = (encoder, preview)
    return preview


async def project_native_tool_texts(
    messages: list[dict[str, Any]],
    *,
    threshold_tokens: int,
    encoder: Any = None,
    preview_cache: dict[tuple[str, int, int], tuple[Any, str]],
    classification_cache: dict[str, RefTextClassification],
) -> RefProjectionPlan:
    """Classify oversized native tool texts and build their ref projection plan."""
    catalog_by_hash: dict[str, RefCatalogEntry] = {}
    names_by_call_id = _native_tool_names_by_call_id(messages)

    eligible_results: list[tuple[str, str, RefTextMeasurement]] = []
    for message in messages:
        if message.get("role") != "tool":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        tool_call_id = message.get("tool_call_id")
        paired_name = (
            names_by_call_id.get(tool_call_id, "unknown")
            if isinstance(tool_call_id, str)
            else "unknown"
        )
        classification = classification_cache.get(content)
        if classification is None:
            classification = await classify_ref_text(
                content,
                threshold_tokens=threshold_tokens,
                encoder=encoder,
            )
            classification_cache[content] = classification
        if not classification.eligible:
            continue
        utf8_bytes = classification.utf8_bytes
        line_count = classification.line_count
        text_hash = classification.sha256
        assert utf8_bytes is not None and line_count is not None and text_hash is not None
        measurement: RefTextMeasurement = (utf8_bytes, line_count, text_hash)
        eligible_results.append((content, paired_name, measurement))

    for content, paired_name, measurement in eligible_results:
        utf8_bytes, line_count, text_hash = measurement
        ref = f"tool:{text_hash}"
        preview = await asyncio.to_thread(
            _cached_tool_ref_preview_sync,
            content,
            ref,
            utf8_bytes,
            threshold_tokens=threshold_tokens,
            encoder=encoder,
            cache=preview_cache,
        )
        if preview is None:
            # Fail closed: eligible text must never reach the provider raw.
            raise RefProjectionError(stage="tool preview rendering")
        manifest = RefManifest(
            ref=ref,
            utf8_bytes=utf8_bytes,
            sha256=text_hash,
        )
        source = ZeroCopySourceHandle(text=content)
        catalog_by_hash.setdefault(
            text_hash,
            RefCatalogEntry(
                manifest=manifest,
                source=source,
                preview_text=preview,
            ),
        )
    return RefProjectionPlan(catalog=tuple(catalog_by_hash.values()))

def _apply_ref_projection_plan_sync(
    messages: list[dict[str, Any]],
    plan: RefProjectionPlan,
) -> list[dict[str, Any]]:
    projected = copy.deepcopy(messages)
    source_previews: dict[str, str] = {}
    for entry in plan.catalog:
        parsed = parse_ref(entry.manifest.ref)
        if (
            parsed is not None
            and parsed.kind == "tool"
            and isinstance(entry.source, ZeroCopySourceHandle)
            and entry.preview_text is not None
        ):
            source_previews.setdefault(entry.source.text, entry.preview_text)
    for message in projected:
        if message.get("role") != "tool":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        preview = source_previews.get(content)
        if preview is None:
            continue
        message["content"] = preview
    return projected


async def apply_ref_projection_plan(
    messages: list[dict[str, Any]],
    plan: RefProjectionPlan,
) -> list[dict[str, Any]]:
    return await asyncio.to_thread(_apply_ref_projection_plan_sync, messages, plan)


def _ref_exec_encode_text_token_count(encoder: Any, text: str) -> int | None:
    try:
        return len(encoder.encode(text, disallowed_special=()))
    except TypeError:
        try:
            return len(encoder.encode(text))
        except Exception:
            return None
    except Exception:
        return None


def _ref_exec_tiktoken_encoding_names() -> list[str]:
    names: list[str] = []
    try:
        from open_webui import config as open_webui_config

        fallback = getattr(open_webui_config, "TIKTOKEN_ENCODING_NAME", None)
        if fallback:
            names.append(str(fallback))
    except Exception:
        pass
    names.append("cl100k_base")
    return list(dict.fromkeys(names))


def _ref_exec_get_tiktoken_encoder() -> tuple[Any | None, str | None]:
    try:
        import tiktoken
    except Exception:
        return None, None

    for encoding_name in _ref_exec_tiktoken_encoding_names():
        try:
            return tiktoken.get_encoding(encoding_name), encoding_name
        except Exception:
            continue
    return None, None


REF_EXEC_TOOL_SPEC = MappingProxyType(
    {
        "type": "function",
        "function": MappingProxyType(
            {
                "name": REF_EXEC_TOOL_NAME,
                "description": (
                    "Read externalized content in this sub-agent run. Oversized tool results include a bounded head/tail preview and a tool:<64 hex> ref; compacted history uses history:<64 hex>. "
                    "A <agent_ref_truncated> marker embeds a next command to read the omitted span; follow continuation commands across pages when needed. Commands: ls [tool|history]; stat REF; "
                    "wc -l|-w|-c REF; cat REF; head [-n N|-N|-c N] REF; tail [-n N|-N|-c N|-c +N] REF; sed -n 'M,Np' REF; grep [-E] [-i] [-n] [-c] [-o] [--] PATTERN REF "
                    "(patterns match literally unless regex syntax is auto-detected; -E forces regex). REF is the complete token including its tool:/history: prefix, exactly as written. Pipelines are supported; "
                    "only grep/head/tail/sed/wc consume piped input, e.g. grep -n PATTERN tool:<hash> | head -20. Start with stat, then prefer grep/sed/head over cat for large refs."
                ),
                "parameters": MappingProxyType(
                    {
                        "type": "object",
                        "properties": MappingProxyType(
                            {
                                "command": MappingProxyType(
                                    {
                                        "type": "string",
                                        "description": "One command line, max 1,024 UTF-8 bytes, e.g. sed -n '1,120p' tool:<64 hex>",
                                    }
                                )
                            }
                        ),
                        "required": ("command",),
                        "additionalProperties": False,
                    }
                ),
            }
        ),
    }
)


def _mutable_ref_schema_value(value: Any) -> Any:
    if isinstance(value, MappingProxyType):
        return {key: _mutable_ref_schema_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_mutable_ref_schema_value(item) for item in value]
    return value


def ref_exec_tool_spec_payload() -> dict[str, Any]:
    payload = _mutable_ref_schema_value(REF_EXEC_TOOL_SPEC)
    if not isinstance(payload, dict):
        raise RefProjectionError(stage="reader schema rendering")
    return payload


def _truncation_only_marker(omitted_bytes: int) -> str:
    payload = json.dumps(
        {"omitted": omitted_bytes},
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"\n<{'agent_ref_truncated'}>{payload}</{'agent_ref_truncated'}>"


def render_truncate_preview_sync(
    text: str,
    utf8_bytes: int,
    *,
    threshold_tokens: int,
    encoder: Any,
) -> str | None:
    """Irreversible middle truncation using the ref-exec preview renderer."""
    if utf8_bytes < 2:
        return None
    cancelled = threading.Event()
    marker_overhead = len(_truncation_only_marker(utf8_bytes)) + 1
    maximum = min(utf8_bytes - 1, REF_EXEC_RESPONSE_MAX_BYTES - marker_overhead)
    if maximum < 0:
        return None
    head_bytes = text[:maximum].encode("utf-8")
    tail_bytes = text[-maximum:].encode("utf-8") if maximum else b""

    def preview_at(prefix_end: int, suffix_start: int) -> str | None:
        if not 0 <= prefix_end <= suffix_start <= len(text):
            return None
        prefix = text[:prefix_end]
        suffix = text[suffix_start:]
        prefix_size = len(prefix.encode("utf-8"))
        omitted = utf8_bytes - prefix_size - len(suffix.encode("utf-8"))
        if omitted <= 0:
            return None
        return prefix + _truncation_only_marker(omitted) + "\n" + suffix

    def fits(candidate: str | None) -> bool:
        if candidate is None:
            return False
        return _ref_exec_response_fits(
            candidate,
            threshold_tokens=threshold_tokens,
            encoder=encoder,
            cancelled=cancelled,
        )

    best = None
    prefix_end, suffix_start = 0, len(text)
    low, high = 0, maximum
    while low <= high:
        retained = (low + high) // 2
        prefix = head_bytes[: retained // 2].decode("utf-8", errors="ignore")
        suffix_size = retained - len(prefix.encode("utf-8"))
        suffix = tail_bytes[-suffix_size:].decode("utf-8", errors="ignore") if suffix_size else ""
        ends = (len(prefix), len(text) - len(suffix))
        candidate = preview_at(*ends)
        if fits(candidate):
            best, (prefix_end, suffix_start) = candidate, ends
            low = retained + 1
        else:
            high = retained - 1
    if best is None:
        return None
    for _ in range(8):
        grew = False
        for ends in ((prefix_end + 1, suffix_start), (prefix_end, suffix_start - 1)):
            candidate = preview_at(*ends)
            if fits(candidate):
                best, (prefix_end, suffix_start) = candidate, ends
                grew = True
        if not grew:
            break
    return best


class RefRunStore:
    """Run-local catalog of externalized refs (tool texts + folded history)."""

    def __init__(self) -> None:
        self._entries: dict[str, RefCatalogEntry] = {}
        self._history_line_counts: dict[str, int] = {}
        self.preview_cache: dict[tuple[str, int, int], tuple[Any, str]] = {}

    def catalog_tuple(self) -> tuple[RefCatalogEntry, ...]:
        return tuple(self._entries.values())

    def intern_tool_text(self, text: str, entry: RefCatalogEntry) -> str:
        parsed = parse_ref(entry.manifest.ref)
        key = parsed.value if parsed is not None else entry.manifest.ref
        self._entries.setdefault(key, entry)
        return entry.manifest.ref

    def add_history_records(self, records: tuple[str, ...]) -> str:
        digest = hashlib.sha256()
        utf8_bytes = 0
        for index, record in enumerate(records):
            encoded = record.encode("utf-8")
            if index > 0:
                digest.update(b"\n")
                utf8_bytes += 1
            digest.update(encoded)
            utf8_bytes += len(encoded)
        text_hash = digest.hexdigest()
        ref = f"history:{text_hash}"
        self._history_line_counts[text_hash] = len(records)
        if text_hash not in self._entries:
            self._entries[text_hash] = RefCatalogEntry(
                manifest=RefManifest(ref=ref, utf8_bytes=utf8_bytes, sha256=text_hash),
                source=JsonlHistorySourceHandle(
                    records=records,
                    utf8_bytes=utf8_bytes,
                    sha256=text_hash,
                    line_count=len(records),
                ),
            )
        return ref

    def history_manifest_payload(self, ref: str) -> dict[str, Any] | None:
        requested = parse_ref(ref)
        if requested is None:
            return None
        entry = self._entries.get(requested.value)
        if entry is None or entry.manifest.utf8_bytes is None:
            return None
        return {
            "bytes": entry.manifest.utf8_bytes,
            "kind": "history",
            "lines": self._history_line_counts.get(requested.value),
            "ref": ref,
            "version": 1,
        }


def build_ref_reader(
    store: RefRunStore,
    *,
    threshold_tokens: int,
    encoder: Any = None,
) -> Callable[[str], Awaitable[str]]:
    """Bind a reader tool callable to a run-local ref store."""

    async def reader(command: str = "") -> str:
        """Inspect one run-local externalized ref with bounded virtual reader commands.

        Follow the next command in truncation markers to read omitted spans across pages.

        :param command: Use ls, stat, wc, head, tail, sed -n, grep, or cat and optional bounded pipelines.
        """
        try:
            if not isinstance(command, str):
                return REF_EXEC_USAGE_ERROR
            stages = _parse_ref_exec_command(command)
            catalog = store.catalog_tuple()
            cancelled = threading.Event()
            resolved_encoder = encoder
            if resolved_encoder is None and stages[-1].command != "wc":
                # tiktoken.get_encoding may download BPE files with no
                # timeout, so resolution must not run on the event loop;
                # it also must not run inside the sync worker, because a
                # cancelled call would then join-wait the download.
                resolved_encoder, _ = await asyncio.to_thread(
                    _ref_exec_get_tiktoken_encoder
                )
            try:
                worker = asyncio.create_task(
                    asyncio.to_thread(
                        _execute_ref_reader_sync,
                        stages,
                        catalog,
                        threshold_tokens=threshold_tokens,
                        encoder=resolved_encoder,
                        cancelled=cancelled,
                    )
                )
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                cancelled.set()
                try:
                    await asyncio.shield(worker)
                except Exception:
                    pass
                raise
        except RefExecError as exc:
            return str(exc)
        except Exception:
            LOG.exception("Unexpected externalized ref reader failure")
            return "Error: externalized ref reader is unavailable"

    reader.__name__ = REF_EXEC_TOOL_NAME
    return reader

# --- inlined from src/owui_ext/shared/mcp_tools.py (owui_ext.shared.mcp_tools) ---
import asyncio
import hashlib
import logging
import re
from typing import Any, Callable, Optional
from fastapi import Request
_mcp_tools_log = logging.getLogger("owui_ext.shared.mcp_tools")


async def _mcp_maybe_await(value: Any) -> Any:
    if hasattr(value, "__await__"):
        return await value
    return value


async def _emit_warning_notification(
    event_emitter: Optional[Callable], content: str
) -> None:
    if not callable(event_emitter):
        return
    if not isinstance(content, str) or not content.strip():
        return
    try:
        await event_emitter(
            {
                "type": "notification",
                "data": {"type": "warning", "content": content.strip()},
            }
        )
    except Exception as exc:
        _mcp_tools_log.debug(f"Error emitting MCP warning notification: {exc}")


async def _build_mcp_headers_with_core(
    *,
    connection: dict,
    request: Request,
    user: Any,
    server_id: str,
    metadata: dict,
    extra_params: dict,
) -> Optional[dict[str, Any]]:
    try:
        from open_webui.utils.tools import build_tool_server_headers
    except ImportError:
        return None

    headers, _cookies = await build_tool_server_headers(
        connection,
        request,
        user,
        server_id=server_id,
        metadata=metadata,
        extra_params=extra_params,
    )
    if not isinstance(headers, dict):
        # Only a missing helper is a legacy Open WebUI compatibility case.
        # Once the core helper exists, exceptions or contract violations point
        # to a v0.9.6+ auth/header bug that should fail visibly instead of
        # being masked by the older hand-built header path.
        raise TypeError(
            "open_webui.utils.tools.build_tool_server_headers() returned "
            f"non-dict headers: {type(headers).__name__}"
        )
    return dict(headers)


async def _build_mcp_headers_legacy(
    *,
    connection: dict,
    request: Request,
    user: Any,
    server_id: str,
    metadata: dict,
    extra_params: dict,
) -> dict[str, Any]:
    from open_webui.utils.headers import include_user_info_headers
    from open_webui.env import ENABLE_FORWARD_USER_INFO_HEADERS

    try:
        from open_webui.env import (
            FORWARD_SESSION_INFO_HEADER_CHAT_ID,
            FORWARD_SESSION_INFO_HEADER_MESSAGE_ID,
        )
    except ImportError:
        FORWARD_SESSION_INFO_HEADER_CHAT_ID = None
        FORWARD_SESSION_INFO_HEADER_MESSAGE_ID = None

    auth_type = connection.get("auth_type", "")
    headers: dict[str, Any] = {}
    if auth_type == "bearer":
        headers["Authorization"] = f'Bearer {connection.get("key", "")}'
    elif auth_type == "none":
        pass
    elif auth_type == "session":
        token = getattr(getattr(request.state, "token", None), "credentials", "")
        headers["Authorization"] = f"Bearer {token}"
    elif auth_type == "system_oauth":
        oauth_token = extra_params.get("__oauth_token__", None)
        if oauth_token:
            headers["Authorization"] = f'Bearer {oauth_token.get("access_token", "")}'
    elif auth_type in ("oauth_2.1", "oauth_2.1_static"):
        # Open WebUI core (utils/middleware.py) looks up OAuth tokens under
        # the colon-trailing segment of ``server_id`` so that ``host:port``
        # style ids resolve to the key the UI stored. Mirror that for the
        # lookup only -- keep the full ``server_id`` for the ``mcp_clients``
        # cache key, otherwise two servers sharing a trailing segment would
        # collide and the earlier client would be overwritten without cleanup.
        try:
            splits = server_id.split(":")
            oauth_lookup_id = splits[-1] if len(splits) > 1 else server_id

            oauth_token = await request.app.state.oauth_client_manager.get_oauth_token(
                user.id, f"mcp:{oauth_lookup_id}"
            )

            if oauth_token:
                headers["Authorization"] = f'Bearer {oauth_token.get("access_token", "")}'
        except Exception as e:
            _mcp_tools_log.error(
                f"Error getting OAuth token for MCP server {server_id}: {e}"
            )

    connection_headers = connection.get("headers", None)
    if connection_headers and isinstance(connection_headers, dict):
        headers.update(connection_headers)

    if ENABLE_FORWARD_USER_INFO_HEADERS and user:
        headers = include_user_info_headers(headers, user)
        if FORWARD_SESSION_INFO_HEADER_CHAT_ID and metadata.get("chat_id"):
            headers[FORWARD_SESSION_INFO_HEADER_CHAT_ID] = metadata["chat_id"]
        if FORWARD_SESSION_INFO_HEADER_MESSAGE_ID and metadata.get("message_id"):
            headers[FORWARD_SESSION_INFO_HEADER_MESSAGE_ID] = metadata["message_id"]

    return headers


async def _get_tool_server_connections(request: Request) -> list[dict]:
    try:
        from open_webui.models.config import Config
    except ImportError:
        Config = None

    if Config is not None:
        try:
            connections = await Config.get("tool_server.connections", None)
            if connections is not None:
                return connections if isinstance(connections, list) else []
        except Exception as exc:
            _mcp_tools_log.debug(
                f"Could not read tool_server.connections from Config: {exc}"
            )

    legacy_connections = (
        getattr(getattr(request.app.state, "config", None), "TOOL_SERVER_CONNECTIONS", [])
        or []
    )
    return legacy_connections if isinstance(legacy_connections, list) else []


async def resolve_mcp_tools(
    request: Request,
    user: Any,
    mcp_tool_ids: list[str],
    extra_params: dict,
    metadata: dict,
    debug: bool,
) -> tuple[dict, dict]:
    """Resolve MCP ``server:mcp:`` tool IDs into tool callables and live clients.

    Returns ``(mcp_tools_dict, mcp_clients)``. ``mcp_tools_dict`` maps
    prefixed tool names to ``{"spec", "callable", "type": "mcp", "client", "direct"}``
    entries compatible with the shared tool execution path.
    ``mcp_clients`` maps server IDs to the live ``MCPClient`` instances
    so the caller can ``cleanup_mcp_clients`` them when tool execution
    is complete.
    """
    from open_webui.utils.mcp.client import MCPClient

    from open_webui.utils.misc import is_string_allowed

    try:
        from open_webui.utils.access_control import has_connection_access
    except ImportError:
        from open_webui.utils.tools import (
            has_tool_server_access as has_connection_access,
        )

    try:
        from open_webui.utils.tools import connect_mcp_server
    except ImportError:
        connect_mcp_server = None

    event_emitter = (extra_params or {}).get("__event_emitter__")

    async def emit_warning(description: str) -> None:
        await _emit_warning_notification(event_emitter, description)

    metadata = metadata or {}
    extra_params = extra_params or {}
    mcp_tools_dict: dict[str, dict] = {}
    mcp_clients: dict[str, Any] = {}
    server_connections = (
        [] if connect_mcp_server else await _get_tool_server_connections(request)
    )

    ordered_server_ids: list[str] = []
    seen_server_ids: set[str] = set()
    for tool_id in mcp_tool_ids:
        if not isinstance(tool_id, str) or not tool_id.startswith("server:mcp:"):
            continue
        server_id = tool_id[len("server:mcp:") :].strip()
        if not server_id:
            continue
        if server_id not in seen_server_ids:
            seen_server_ids.add(server_id)
            ordered_server_ids.append(server_id)

    async def connect_server(server_id):
        try:
            connected = await connect_mcp_server(
                request,
                server_id,
                user,
                {**extra_params, "__metadata__": metadata},
            )
            if connected is not None:
                mcp_clients[server_id] = connected[0]
            return connected
        except Exception as exc:
            return exc

    try:
        results = {}
        # Older Core clients must close AnyIO scopes in the task that opened them.
        if connect_mcp_server is not None and hasattr(MCPClient, "run_session"):
            tasks = [asyncio.create_task(connect_server(server_id)) for server_id in ordered_server_ids]
            try:
                results = dict(zip(ordered_server_ids, await asyncio.gather(*tasks)))
            except BaseException:
                for task in tasks:
                    if not task.cancelling():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            mcp_clients = {
                server_id: mcp_clients[server_id]
                for server_id in ordered_server_ids
                if server_id in mcp_clients
            }

        for server_id in ordered_server_ids:
            client = None
            try:
                function_name_filter_list = None
                if connect_mcp_server is not None:
                    connected = (
                        results[server_id] if results else await connect_server(server_id)
                    )
                    if isinstance(connected, Exception):
                        raise connected
                    if connected is None:
                        await emit_warning(f"MCP server '{server_id}' is not available")
                        continue
                    client, tool_specs = connected
                else:
                    mcp_server_connection = next(
                        (
                            server_connection
                            for server_connection in server_connections
                            if server_connection.get("type", "") == "mcp"
                            and server_connection.get("info", {}).get("id") == server_id
                        ),
                        None,
                    )

                    if not mcp_server_connection:
                        _mcp_tools_log.warning(f"MCP server with id {server_id} not found")
                        await emit_warning(f"MCP server '{server_id}' was not found")
                        continue

                    if not mcp_server_connection.get("config", {}).get("enable", True):
                        if debug:
                            _mcp_tools_log.info(
                                f"MCP server {server_id} is disabled; skipping"
                            )
                        await emit_warning(f"MCP server '{server_id}' is disabled")
                        continue

                    has_access = await _mcp_maybe_await(
                        has_connection_access(user, mcp_server_connection)
                    )

                    if not has_access:
                        _mcp_tools_log.warning(
                            f"Access denied to MCP server {server_id} for user {user.id}"
                        )
                        await emit_warning(f"Access denied to MCP server '{server_id}'")
                        continue

                    headers = await _build_mcp_headers_with_core(
                        connection=mcp_server_connection,
                        request=request,
                        user=user,
                        server_id=server_id,
                        metadata=metadata,
                        extra_params=extra_params,
                    )
                    if headers is None:
                        headers = await _build_mcp_headers_legacy(
                            connection=mcp_server_connection,
                            request=request,
                            user=user,
                            server_id=server_id,
                            metadata=metadata,
                            extra_params=extra_params,
                        )

                    function_name_filter_list = mcp_server_connection.get("config", {}).get(
                        "function_name_filter_list", ""
                    )
                    if isinstance(function_name_filter_list, str):
                        function_name_filter_list = [
                            item.strip()
                            for item in function_name_filter_list.split(",")
                            if item.strip()
                        ]

                    client = MCPClient()
                    # Own the client before connect/listing can be cancelled.
                    mcp_clients[server_id] = client

                    await client.connect(
                        url=mcp_server_connection.get("url", ""),
                        headers=headers if headers else None,
                    )

                    tool_specs = await client.list_tool_specs() or []

                client_lock = asyncio.Lock()

                def make_tool_function(
                    mcp_client: Any,
                    function_name: str,
                    lock: asyncio.Lock,
                ) -> Callable[..., Any]:
                    async def tool_function(**kwargs):
                        async with lock:
                            return await mcp_client.call_tool(
                                function_name,
                                function_args=kwargs,
                            )

                    return tool_function

                loaded_tool_count = 0
                for tool_spec in tool_specs:
                    if not isinstance(tool_spec, dict):
                        continue

                    tool_name = tool_spec.get("name")
                    if not isinstance(tool_name, str) or not tool_name:
                        continue

                    if function_name_filter_list and not is_string_allowed(
                        tool_name, function_name_filter_list
                    ):
                        continue

                    prefixed_name = re.sub(r"[^a-zA-Z0-9_-]", "_", f"{server_id}_{tool_name}")
                    # Providers reject tool names over 64 characters.
                    if len(prefixed_name) > 64:
                        prefixed_name = (
                            f"{prefixed_name[:55]}_"
                            f"{hashlib.sha256(prefixed_name.encode()).hexdigest()[:8]}"
                        )
                    mcp_tools_dict[prefixed_name] = {
                        "spec": {
                            **tool_spec,
                            "name": prefixed_name,
                        },
                        "callable": make_tool_function(client, tool_name, client_lock),
                        "tool_id": f"server:mcp:{server_id}",
                        "type": "mcp",
                        "client": client,
                        "direct": False,
                    }
                    loaded_tool_count += 1

                if debug:
                    _mcp_tools_log.info(
                        f"Loaded {loaded_tool_count} MCP tools from server {server_id}"
                    )
            except Exception as e:
                _mcp_tools_log.warning(
                    f"Failed to load MCP tools from {server_id}: {e}"
                )
                if client is not None:
                    mcp_clients.pop(server_id, None)
                    await cleanup_mcp_clients({server_id: client})
                await emit_warning(f"Could not load MCP tools from '{server_id}': {e}")
    except BaseException:
        await cleanup_mcp_clients(mcp_clients)
        raise

    return mcp_tools_dict, mcp_clients


async def cleanup_mcp_clients(mcp_clients: dict | None = None, *more_clients: dict) -> None:
    """Close client groups in reverse acquisition order.

    Legacy callers must close clients in the task that opened them.
    Preserve the response on internal cleanup errors, but re-raise genuine
    task cancellation after attempting the remaining clients.
    """
    cancelled = None
    for clients in reversed((mcp_clients, *more_clients)):
        for client in reversed(list((clients or {}).values())):
            try:
                await client.disconnect()
            except asyncio.CancelledError as exc:
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    cancelled = exc
                else:
                    _mcp_tools_log.debug(f"Internal MCP cleanup cancellation: {exc}")
            except BaseException as exc:
                _mcp_tools_log.debug(f"Error cleaning up MCP client: {exc}")
    if cancelled is not None:
        raise cancelled

# --- inlined from src/owui_ext/shared/async_utils.py (owui_ext.shared.async_utils) ---
async def maybe_await(value):
    if hasattr(value, "__await__"):
        return await value
    return value

# --- inlined from src/owui_ext/shared/tool_servers.py (owui_ext.shared.tool_servers) ---
import json
import logging
from collections.abc import Mapping
from typing import Any, Optional
from fastapi import Request
_tool_servers_log = logging.getLogger("owui_ext.shared.tool_servers")


def normalize_direct_tool_servers(value: Any) -> list[dict]:
    """Normalize direct tool server payload into a list of dict copies."""
    if not isinstance(value, list):
        return []
    normalized = []
    for item in value:
        if isinstance(item, dict):
            normalized.append(dict(item))
    return normalized


def extract_direct_tool_server_prompts(direct_tools: Mapping[str, dict]) -> list[str]:
    """Collect unique non-empty system prompts from loaded direct tools only."""
    prompts: list[str] = []
    seen_prompts: set[str] = set()
    for tool in direct_tools.values():
        server = tool["server"]
        system_prompt = server.get("system_prompt")
        if isinstance(system_prompt, str):
            stripped_prompt = system_prompt.strip()
            if stripped_prompt and stripped_prompt not in seen_prompts:
                prompts.append(stripped_prompt)
                seen_prompts.add(stripped_prompt)
    return prompts


def spec_without_call_metadata(tool: dict) -> dict:
    """Copy *tool*'s spec without the arguments Core 0.13.1+ adds to the chat's tools for its own use."""
    spec = dict(tool["spec"])
    added = [
        name
        for name, marker in (("__labels__", "display_labels"), ("__approval__", "approval_review"))
        if tool.get(marker)
    ]
    parameters = spec.get("parameters")
    if added and isinstance(parameters, dict):
        spec["parameters"] = {
            **parameters,
            "properties": {
                key: value for key, value in (parameters.get("properties") or {}).items() if key not in added
            },
            "required": [key for key in parameters.get("required") or [] if key not in added],
        }
    return spec


def _core_runs_direct_tools() -> bool:
    import inspect

    from open_webui.utils.middleware import process_tool_result

    return "direct_tool" in inspect.signature(process_tool_result).parameters


async def resolve_direct_tool_servers_from_request_and_metadata(
    *,
    request: Optional[Request],
    metadata: Optional[dict],
    debug: bool = False,
) -> list[dict]:
    """Resolve direct tool servers using core-gated metadata as source of truth.

    Core 0.13.4 replaced the browser's Direct connections with Tether, so there are none to resolve on it.
    """
    if not _core_runs_direct_tools():
        return []
    metadata_has_tool_servers = isinstance(metadata, dict) and "tool_servers" in metadata
    servers: list[dict] = []
    missing_prompts: list[tuple[dict, dict]] = []

    def connection_settings(server: dict) -> dict:
        return {
            key: value for key, value in server.items()
            if key not in {"specs", "system_prompt"}
        }

    if metadata_has_tool_servers:
        servers = normalize_direct_tool_servers(metadata.get("tool_servers"))
        parent_tools = metadata.get("tools")
        parent_tools = parent_tools if isinstance(parent_tools, dict) else {}
        for server in servers:
            if "specs" in server and "system_prompt" in server:
                continue
            settings = connection_settings(server)
            approved_specs = [
                spec_without_call_metadata(tool)
                for tool in parent_tools.values()
                if isinstance(tool, dict)
                and tool.get("direct") is True
                and isinstance(tool.get("server"), dict)
                and connection_settings(tool["server"]) == settings
                and isinstance(tool.get("spec"), dict)
                and isinstance(tool["spec"].get("name"), str)
                and tool["spec"]["name"]
            ]
            # Core pops specs from metadata.tool_servers, but retains only
            # the permitted entries in metadata.tools. Never use raw specs
            # to recreate a tool that Core removed.
            if "specs" not in server and approved_specs:
                server["specs"] = approved_specs
            if approved_specs and server.get("specs") and "system_prompt" not in server:
                missing_prompts.append((server, settings))
        if not missing_prompts:
            return servers

    request_servers: list[dict] = []
    if request is not None:
        request_body = getattr(request, "body", None)
        if callable(request_body):
            try:
                raw_body = await request_body()
                if raw_body:
                    body = json.loads(raw_body)
                    if isinstance(body, dict):
                        request_servers = normalize_direct_tool_servers(
                            body.get("tool_servers")
                        )
                        if not request_servers:
                            nested_metadata = body.get("metadata")
                            if isinstance(nested_metadata, dict):
                                request_servers = normalize_direct_tool_servers(
                                    nested_metadata.get("tool_servers")
                                )
            except Exception:
                request_servers = []
    if not metadata_has_tool_servers:
        return request_servers

    for server, settings in missing_prompts:
        prompts = [
            candidate.get("system_prompt")
            for candidate in request_servers
            if connection_settings(candidate) == settings
        ]
        # Prompt-only recovery is safe once Core approved this exact
        # connection. Ambiguous duplicate connections stay without a prompt.
        if prompts and all(isinstance(prompt, str) and prompt == prompts[0] for prompt in prompts):
            server["system_prompt"] = prompts[0]
    return servers


def _direct_tool_spec(server: dict, spec: dict) -> dict:
    """Give a browser terminal's ``display_file`` Core's builtin spec, as Core 0.12.5+ does."""
    if not (server.get("is_terminal") and spec.get("name") == "display_file"):
        return spec
    try:
        from open_webui.tools.builtin import display_file
        from open_webui.utils.tools import get_builtin_tool_spec
    except ImportError:
        return spec
    return get_builtin_tool_spec(display_file)


def build_direct_tools_dict(
    *, tool_servers: list[dict], debug: bool = False
) -> dict:
    """Build direct tool entries compatible with Open WebUI middleware."""
    direct_tools: dict = {}
    for server in tool_servers:
        specs = server.get("specs", [])
        if not isinstance(specs, list) or not specs:
            continue
        server_payload = {k: v for k, v in server.items() if k != "specs"}
        for spec in specs:
            if not isinstance(spec, dict):
                continue
            name = spec.get("name")
            if not isinstance(name, str) or not name:
                continue
            direct_tools[name] = {
                "spec": _direct_tool_spec(server_payload, spec),
                "direct": True,
                "server": server_payload,
                "type": "direct",
            }
    if debug and tool_servers and not direct_tools:
        _tool_servers_log.info("No direct tools loaded from tool_servers")
    return direct_tools


async def resolve_terminal_id_from_request_and_metadata(
    *,
    request: Optional[Request],
    metadata: Optional[dict],
    debug: bool = False,
) -> str:
    """Use Core's resolved machine selection when present, including an empty selection."""
    try:
        from open_webui.utils.machines import normalize_machine_id
    except ImportError:
        normalize_machine_id = None

    def _normalize(value: Any) -> str:
        if not isinstance(value, str):
            return ""
        return value.strip()

    def _machine_id(data: Any) -> str:
        if not isinstance(data, dict):
            return ""
        return _normalize(data["machine_id"] if "machine_id" in data else data.get("terminal_id"))

    core_key = "machine_id" if normalize_machine_id is not None else "terminal_id"
    if isinstance(metadata, dict) and core_key in metadata:
        return _normalize(metadata[core_key])
    metadata_terminal_id = _machine_id(metadata)

    request_terminal_id = ""
    if request is not None:
        request_body = getattr(request, "body", None)
        if callable(request_body):
            try:
                raw_body = await request_body()
                if raw_body:
                    body = json.loads(raw_body)
                    if isinstance(body, dict):
                        if normalize_machine_id is not None:
                            normalize_machine_id(body)
                        request_terminal_id = _machine_id(body)
                        if not request_terminal_id and "machine_id" not in body:
                            request_terminal_id = _machine_id(body.get("metadata"))
            except Exception:
                request_terminal_id = ""

    if request_terminal_id:
        if debug and metadata_terminal_id and metadata_terminal_id != request_terminal_id:
            _tool_servers_log.warning(
                "terminal_id mismatch between request body and metadata; "
                "using request body terminal_id"
            )
        return request_terminal_id

    return metadata_terminal_id

# --- inlined from src/owui_ext/shared/tool_loader.py (owui_ext.shared.tool_loader) ---
def core_finds_machine_connection() -> bool:
    """Whether Core's machine tools find the chat's machine themselves, as 0.13.4+ does for a shared chat's owner pick."""
    try:
        from open_webui.utils.machines import find_machine_connection  # noqa: F401
    except ImportError:
        try:
            from open_webui.utils.terminals import find_terminal_connection  # noqa: F401
        except ImportError:
            return False
    return True


async def build_tools_dict(
    request,
    model,
    metadata,
    user,
    valves,
    extra_params,
    tool_id_list,
    excluded_tool_ids,
    resolved_terminal_id=None,
    resolved_direct_tool_servers=None,
):
    """Assemble a tools_dict from regular, MCP, terminal, direct, and
    builtin sources.

    Returns ``(tools_dict, mcp_clients)``. Caller must call
    ``shared.mcp_tools.cleanup_mcp_clients(mcp_clients)`` once tool
    execution is done so MCP connections don't leak. ``mcp_clients``
    is empty when no ``server:mcp:`` tool IDs are present.

    ``resolved_terminal_id`` / ``resolved_direct_tool_servers`` are
    optional pre-resolved values: when omitted, the helper resolves
    them from ``request.body()`` / ``metadata`` itself. Pre-resolving
    avoids re-reading ``request.body()`` when the caller already did
    so for its own bookkeeping.

    Loads Core's terminal instructions once and omits ``play_animation``,
    which Core withholds from internal requests.
    """
    import hashlib
    import inspect
    import json
    import logging

    log = logging.getLogger("owui_ext.shared.tool_loader")
    debug = bool(getattr(valves, "DEBUG", False))

    from open_webui.utils.tools import get_builtin_tools, get_tools

    from open_webui.utils import tools as core_tools

    get_terminal_tools = getattr(core_tools, "get_terminal_tools", None)
    if hasattr(core_tools, "get_machine_tools"):

        async def get_machine_tools(*, terminal_id, **kwargs):
            return await core_tools.get_machine_tools(machine_id=terminal_id, **kwargs)

        get_terminal_tools = get_machine_tools

    metadata = metadata or {}
    extra_params = extra_params or {}
    model = model or {}
    terminal_context_enabled = (
        bool(getattr(valves, "ENABLE_TERMINAL_TOOLS", True))
        and (model.get("info", {}).get("meta", {}).get("capabilities") or {}).get("terminal", True)
    )
    tools_dict: dict = {}
    extra_metadata = extra_params.get("__metadata__")
    event_emitter = extra_params.get("__event_emitter__")

    if resolved_terminal_id is None:
        terminal_id = await resolve_terminal_id_from_request_and_metadata(
            request=request,
            metadata=metadata,
            debug=debug,
        )
    elif isinstance(resolved_terminal_id, str):
        terminal_id = resolved_terminal_id.strip()
    else:
        terminal_id = ""

    if terminal_id:
        # Core 0.13.5 reads the chat's machine as machine_id; earlier Core as terminal_id.
        metadata.update(machine_id=terminal_id, terminal_id=terminal_id)
        extra_metadata = extra_params.get("__metadata__")
        if isinstance(extra_metadata, dict):
            extra_metadata.update(machine_id=terminal_id, terminal_id=terminal_id)
        else:
            extra_params["__metadata__"] = metadata
            extra_metadata = metadata

    is_terminal_connection = True
    if terminal_id and terminal_context_enabled and not core_finds_machine_connection():
        try:
            from open_webui.utils.tether import get_terminal_connections
        except ImportError:
            # Core before 0.13.1 serves only the admin's terminal connections.
            try:
                from open_webui.models.config import Config
            except ImportError:
                pass
            else:
                terminal_connections = await Config.get("terminal_server.connections", None)
                if terminal_connections is not None:
                    is_terminal_connection = terminal_id in {
                        connection.get("id") for connection in terminal_connections
                    }
        else:
            is_terminal_connection = terminal_id in {
                connection.get("id") for connection in await get_terminal_connections(user)
            }

    if resolved_direct_tool_servers is None:
        direct_tool_servers = await resolve_direct_tool_servers_from_request_and_metadata(
            request=request,
            metadata=metadata,
            debug=debug,
        )
    else:
        direct_tool_servers = normalize_direct_tool_servers(resolved_direct_tool_servers)

    if direct_tool_servers:
        metadata["tool_servers"] = direct_tool_servers
        if isinstance(extra_metadata, dict):
            extra_metadata["tool_servers"] = direct_tool_servers
        else:
            extra_params["__metadata__"] = metadata
            extra_metadata = metadata

    # Fetch file instructions before opening MCP clients so cancellation during
    # this network request cannot strand clients not yet returned to the caller.
    extra_params.pop("__terminal_agents_md__", None)
    if terminal_id and terminal_context_enabled:
        try:
            from open_webui.utils.machines import get_machine_agents_md as get_terminal_agents_md
        except ImportError:
            try:
                from open_webui.utils.terminals import get_terminal_agents_md
            except ImportError:
                get_terminal_agents_md = None
        if get_terminal_agents_md is not None:
            agents_md = await get_terminal_agents_md(request, user, metadata, extra_params)
            if agents_md:
                extra_params["__terminal_agents_md__"] = agents_md

    # Open WebUI's get_tools() silently skips ``server:mcp:`` entries, so
    # split them out and resolve via resolve_mcp_tools().
    regular_tool_ids = [tid for tid in tool_id_list if not tid.startswith("builtin:")]
    if excluded_tool_ids:
        regular_tool_ids = [tid for tid in regular_tool_ids if tid not in excluded_tool_ids]

    mcp_tool_ids = [tid for tid in regular_tool_ids if tid.startswith("server:mcp:")]
    non_mcp_tool_ids = [
        tid for tid in regular_tool_ids if not tid.startswith("server:mcp:")
    ]

    if debug:
        log.info(f"Regular tool IDs: {regular_tool_ids}")
        if mcp_tool_ids:
            log.info(f"MCP tool IDs: {mcp_tool_ids}")
        if non_mcp_tool_ids != regular_tool_ids:
            log.info(f"Non-MCP regular tool IDs: {non_mcp_tool_ids}")

    mcp_clients: dict = {}

    if non_mcp_tool_ids:
        try:
            tools_dict = await get_tools(
                request=request,
                tool_ids=non_mcp_tool_ids,
                user=user,
                extra_params=extra_params,
            )
            if debug:
                log.info(f"Loaded {len(tools_dict)} regular tools")
        except Exception as e:
            log.exception(f"Error loading tools: {e}")
            await emit_notification(
                event_emitter,
                level="warning",
                content=f"Could not load tools: {e}",
            )

    try:
        if mcp_tool_ids:
            try:
                mcp_tools, mcp_clients = await resolve_mcp_tools(
                    request=request,
                    user=user,
                    mcp_tool_ids=mcp_tool_ids,
                    extra_params=extra_params,
                    metadata=metadata,
                    debug=debug,
                )
                if mcp_tools:
                    duplicate_names = set(tools_dict.keys()) & set(mcp_tools.keys())
                    tools_dict.update(mcp_tools)
                    if debug:
                        if duplicate_names:
                            log.warning(
                                "MCP tools overrode existing tool names: "
                                f"{sorted(duplicate_names)}"
                            )
                        log.info(f"Loaded {len(mcp_tools)} MCP tools")
            except Exception as e:
                log.exception(f"Error loading MCP tools: {e}")
                await emit_notification(
                    event_emitter,
                    level="warning",
                    content=f"Could not load MCP tools: {e}",
                )

        if terminal_id and terminal_context_enabled and is_terminal_connection:
            if get_terminal_tools is None:
                if debug:
                    log.info("get_terminal_tools is unavailable in this Open WebUI version")
            else:
                try:
                    # Core 0.14.0 continues a saved chat with a command that outlasts its call, as it does not for internal runs.
                    terminal_tools_result = await get_terminal_tools(
                        request=request,
                        terminal_id=terminal_id,
                        user=user,
                        extra_params={
                            **extra_params,
                            "__metadata__": {
                                **(extra_params.get("__metadata__") or {}),
                                "internal": True,
                            },
                        },
                    )
                    terminal_tools = normalize_terminal_tools_result(
                        terminal_tools_result=terminal_tools_result,
                        extra_params=extra_params,
                    )
                    if terminal_tools:
                        duplicate_names = set(tools_dict.keys()) & set(terminal_tools.keys())
                        tools_dict = {**tools_dict, **terminal_tools}
                        if debug:
                            if duplicate_names:
                                log.warning(
                                    "Terminal tools overrode existing tool names: "
                                    f"{sorted(duplicate_names)}"
                                )
                            log.info(
                                f"Loaded {len(terminal_tools)} terminal tools for terminal_id={terminal_id}"
                            )
                except Exception as e:
                    log.exception(f"Error loading terminal tools: {e}")
                    await emit_notification(
                        event_emitter,
                        level="warning",
                        content=f"Could not load terminal tools: {e}",
                    )
        elif terminal_id and not terminal_context_enabled and debug:
            log.info("Terminal tools disabled by the plugin valve or model capability")

        if direct_tool_servers:
            try:
                direct_tools = build_direct_tools_dict(
                    tool_servers=[
                        server for server in direct_tool_servers
                        if server.get("is_terminal") is not True or terminal_context_enabled
                    ],
                    debug=debug,
                )
                if direct_tools:
                    duplicate_names = set(tools_dict.keys()) & set(direct_tools.keys())
                    tools_dict = {**tools_dict, **direct_tools}
                    direct_tool_server_prompts = extract_direct_tool_server_prompts(direct_tools)
                    if direct_tool_server_prompts:
                        extra_params["__direct_tool_server_system_prompts__"] = direct_tool_server_prompts
                    else:
                        extra_params.pop("__direct_tool_server_system_prompts__", None)
                    if debug:
                        if duplicate_names:
                            log.warning(
                                "Direct tools overrode existing tool names: "
                                f"{sorted(duplicate_names)}"
                            )
                        log.info(f"Loaded {len(direct_tools)} direct tools")
                else:
                    extra_params.pop("__direct_tool_server_system_prompts__", None)
            except Exception as e:
                log.exception(f"Error loading direct tools: {e}")
                extra_params.pop("__direct_tool_server_system_prompts__", None)
                await emit_notification(
                    event_emitter,
                    level="warning",
                    content=f"Could not load direct tools: {e}",
                )
        else:
            extra_params.pop("__direct_tool_server_system_prompts__", None)

        mcp_instructions = [
            f"MCP server {json.dumps(server_id, ensure_ascii=False)} instructions:\n{client.instructions}"
            for server_id, client in mcp_clients.items()
            if getattr(client, "instructions", None)
        ]
        if mcp_instructions:
            extra_params["__direct_tool_server_system_prompts__"] = [
                *extra_params.get("__direct_tool_server_system_prompts__", []),
                *mcp_instructions,
            ]

        extra_params["__nested_builtin_tools_enabled__"] = False
        extra_params["__note_chat_without_tool_search__"] = False
        try:
            features = metadata.get("features", {})

            # Core 0.8.x lists skills without IDs, so __skill_ids__ is empty and callers add view_skill themselves.
            builtin_extra_params = {
                "__user__": extra_params.get("__user__"),
                "__event_emitter__": extra_params.get("__event_emitter__"),
                "__event_call__": extra_params.get("__event_call__"),
                "__metadata__": extra_params.get("__metadata__"),
                "__chat_id__": extra_params.get("__chat_id__"),
                "__message_id__": extra_params.get("__message_id__"),
                "__oauth_token__": extra_params.get("__oauth_token__"),
                "__skill_ids__": extra_params.get("__skill_ids__"),
            }

            builtin_kwargs = {
                "request": request,
                "extra_params": builtin_extra_params,
                "features": features,
                "model": model,
            }
            try:
                supports_note_chat = (
                    "is_note_chat" in inspect.signature(get_builtin_tools).parameters
                )
            except (TypeError, ValueError):
                supports_note_chat = False
            version = core_version()
            is_note_chat = False
            chat_id = metadata.get("chat_id")
            if chat_id and (supports_note_chat or version[:2] == (0, 11)):
                from open_webui.models.chats import Chats
                from open_webui.utils.chat_id import is_saved_chat_id

                read_chat = getattr(Chats, "get_chat_metadata_by_id", Chats.get_chat_by_id)
                chat = await read_chat(chat_id) if is_saved_chat_id(chat_id) else None
                is_note_chat = bool(
                    chat
                    and (chat.meta or {}).get("internal") is True
                    and (chat.meta or {}).get("type") == "note"
                )
            if supports_note_chat:
                builtin_kwargs["is_note_chat"] = is_note_chat

            builtin_capability = (model.get("info", {}).get("meta", {}).get("capabilities") or {}).get(
                "builtin_tools", True
            )
            use_builtin_tools = is_note_chat or (
                (
                    metadata.get("params", {}).get("function_calling") == "native"
                    if version < (0, 10)
                    else bool(metadata.get("session_id"))
                    and metadata.get("params", {}).get("function_calling") != "legacy"
                )
                and builtin_capability
            )
            extra_params["__nested_builtin_tools_enabled__"] = use_builtin_tools
            extra_params["__note_chat_without_tool_search__"] = (
                is_note_chat and not builtin_capability and version >= (0, 14, 1)
            )
            all_builtin_tools = (
                await maybe_await(get_builtin_tools(**builtin_kwargs)) if use_builtin_tools else {}
            )

            disabled_builtin_tools: set = set()
            # Core before 0.12.0 keeps a single browser event callback and no
            # call timeout, so concurrent ask_user prompts can wait forever.
            if version < (0, 12):
                disabled_builtin_tools.update(BUILTIN_TOOL_CATEGORIES["user_input"])
            for valve_field, category in VALVE_TO_CATEGORY.items():
                if not getattr(valves, valve_field, True):
                    disabled_builtin_tools.update(BUILTIN_TOOL_CATEGORIES.get(category, set()))
            if not getattr(valves, "ENABLE_SKILLS_TOOLS", True):
                disabled_builtin_tools.update(BUILTIN_TOOL_CATEGORIES["skills_write"])
            disabled_builtin_tools.add("play_animation")

            knowledge_tools_enabled = bool(getattr(valves, "ENABLE_KNOWLEDGE_TOOLS", True))
            file_tools_enabled = bool(getattr(valves, "ENABLE_FILE_TOOLS", True))
            notes_tools_enabled = bool(getattr(valves, "ENABLE_NOTES_TOOLS", True))
            knowledge_types = bound_knowledge_types(all_builtin_tools)
            keep_note_reader_for_knowledge = (
                (not notes_tools_enabled)
                and knowledge_tools_enabled
                and model_knowledge_tools_enabled(model)
                and "note" in knowledge_types
            )
            knowledge_file_viewers = (
                knowledge_tools_enabled
                and model_knowledge_tools_enabled(model)
                and "kb_exec" not in all_builtin_tools
                and (
                    not knowledge_types.isdisjoint({"file", "collection"})
                    # Core 0.14.0 browses knowledge with view_file; older Core used view_knowledge_file.
                    or (
                        "search_knowledge_bases" in all_builtin_tools
                        and "view_knowledge_file" not in all_builtin_tools
                    )
                )
            )
            keep_view_file = (
                file_tools_enabled and "list_chat_files" in all_builtin_tools
            ) or knowledge_file_viewers

            keep_display_file = (
                file_tools_enabled and "list_chat_files" in all_builtin_tools
            ) or (
                knowledge_tools_enabled
                and (
                    not {"kb_exec", "view_knowledge_file"}.isdisjoint(all_builtin_tools)
                    or knowledge_file_viewers
                )
            )

            # Regular tools take priority over builtin tools with the same name.
            builtin_count = 0
            for name, tool_dict in all_builtin_tools.items():
                if tool_dict.get("tool_id") in NESTED_EXCLUDED_BUILTIN_IDS:
                    continue
                if name in disabled_builtin_tools and not (
                    (name == "view_note" and keep_note_reader_for_knowledge)
                    or (
                        name == MANAGE_NOTE
                        and keep_note_reader_for_knowledge
                        and "view_note" not in all_builtin_tools
                    )
                    or (name == "view_file" and keep_view_file)
                    or (name == "display_file" and keep_display_file)
                ):
                    continue
                if name == MANAGE_NOTE and (
                    name in disabled_builtin_tools or "search_notes" not in all_builtin_tools
                ):
                    tool_dict = {
                        **{key: value for key, value in tool_dict.items() if key != "callable"},
                        NOTE_READER: "valve" if name in disabled_builtin_tools else "core",
                    }
                if name not in tools_dict:
                    tools_dict[name] = tool_dict
                    builtin_count += 1
                elif name == "display_file" and is_terminal_tool(tools_dict[name]):
                    tools_dict[name] = {**tools_dict[name], "file_tool": tool_dict}
                elif debug:
                    log.warning(
                        f"Builtin tool '{name}' skipped: "
                        "regular tool with same name takes priority"
                    )

            if debug:
                log.info(
                    f"Loaded {builtin_count} builtin tools "
                    f"(disabled categories: {[c for v, c in VALVE_TO_CATEGORY.items() if not getattr(valves, v, True)]}). "
                    f"Total tools: {len(tools_dict)}"
                )
        except Exception as e:
            log.exception(f"Error loading builtin tools: {e}")
            await emit_notification(
                event_emitter,
                level="warning",
                content=f"Could not load builtin tools: {e}",
            )

        # Core already checked that the user's shell is available. Do not
        # restore shell tools it withheld when rebuilding a nested tool catalogue.
        parent_tools = metadata.get("tools") or {}
        inherit_user_shell = (
            terminal_context_enabled
            and not metadata.get("automation_id")
            and not metadata.get("internal")
        )

        def is_selected_terminal_tool(tool):
            return isinstance(tool, dict) and bool(terminal_id) and (
                (
                    tool.get("type") == "terminal"
                    and tool.get("tool_id") in (f"machine:{terminal_id}", f"terminal:{terminal_id}")
                )
                or (
                    tool.get("direct")
                    and tool.get("server", {}).get("is_terminal") is True
                    and tool.get("server", {}).get("url") == terminal_id
                )
            )

        for name in ("read_user_terminal", "send_user_terminal_input"):
            tool = tools_dict.get(name)
            if tool and is_terminal_tool(tool):
                parent_tool = parent_tools.get(name)
                if not (
                    inherit_user_shell
                    and is_selected_terminal_tool(tool)
                    and is_selected_terminal_tool(parent_tool)
                ):
                    tools_dict.pop(name)
                elif "description" in (parent_tool.get("spec") or {}):
                    # Core 0.13.0+ adds to the description it offered the parent.
                    tools_dict[name] = {
                        **tool,
                        "spec": {**tool["spec"], "description": parent_tool["spec"]["description"]},
                    }
    except BaseException:
        await cleanup_mcp_clients(mcp_clients)
        raise

    # Providers reject tool names over 64 characters; Core 0.13.5 shortens every one it offers.
    for original in [name for name in tools_dict if len(name) > 64]:
        tool = tools_dict.pop(original)
        if tool.get("direct"):
            tool = {**tool, "original_name": original}
        name = f"{original[:55]}_{hashlib.sha256(original.encode()).hexdigest()[:8]}"
        tools_dict[name] = {**tool, "spec": {**tool["spec"], "name": name}}

    return tools_dict, mcp_clients

# --- inlined from src/owui_ext/shared/valves.py (owui_ext.shared.valves) ---
from typing import Any, Type
from pydantic import BaseModel
def coerce_user_valves(raw_valves: Any, valves_cls: Type[BaseModel]) -> BaseModel:
    """Normalize raw user valves into the target valves class.

    Open WebUI hands ``raw_valves`` over from filter context, where it can
    arrive as the target class itself, a different ``BaseModel`` subclass
    (when the user-valve schema has drifted between plugin versions), a raw
    dict, or anything else. Always return a fresh ``valves_cls`` instance so
    callers can rely on the field set being current.
    """
    if isinstance(raw_valves, valves_cls):
        return raw_valves
    if isinstance(raw_valves, BaseModel):
        try:
            data = raw_valves.model_dump()
        except Exception:
            data = {}
        return valves_cls.model_validate(data)
    if isinstance(raw_valves, dict):
        return valves_cls.model_validate(raw_valves)
    return valves_cls.model_validate({})

log = logging.getLogger(__name__)


class SubAgentTaskItem(BaseModel):
    """A single sub-agent task specification."""

    description: str = Field(
        description="Brief task summary shown to the user as status text, and it should be written in the user's language."
    )
    prompt: str = Field(
        description="Detailed instructions for the sub-agent; this can be written in any language that best suits the task."
    )


# ============================================================================
# Helper functions (outside class - AI cannot invoke these)
# ============================================================================


async def _emit_sub_agent_cancellation(
    event_emitter: Optional[Callable], description: str
) -> None:
    if not event_emitter:
        return

    try:
        await event_emitter(
            {"type": "status", "data": {"description": description, "done": True}}
        )
    except (asyncio.CancelledError, Exception) as exc:
        log.warning("Failed to emit sub-agent cancellation status: %s", exc)


def normalize_parallel_sub_agent_tasks(tasks: Any) -> tuple[Optional[list[dict[str, str]]], Optional[str]]:
    """Normalize raw parallel task payloads into validated dicts."""
    if not isinstance(tasks, list):
        return (
            None,
            json.dumps(
                {
                    "error": f"tasks must be a list, got {type(tasks).__name__}",
                    "expected_format": '[{"description": "Task summary", "prompt": "Detailed instructions"}]',
                },
                ensure_ascii=False,
            ),
        )

    validated_tasks: list[dict[str, str]] = []
    for i, task in enumerate(tasks):
        if isinstance(task, SubAgentTaskItem):
            task_item = task
        else:
            if isinstance(task, str):
                try:
                    task = json.loads(task)
                except (json.JSONDecodeError, TypeError):
                    return (
                        None,
                        json.dumps(
                            {"error": f"tasks[{i}] must be an object, got unparseable string"},
                            ensure_ascii=False,
                        ),
                    )

            if not isinstance(task, dict):
                return (
                    None,
                    json.dumps(
                        {"error": f"tasks[{i}] must be an object"},
                        ensure_ascii=False,
                    ),
                )

            try:
                task_item = SubAgentTaskItem.model_validate(task)
            except Exception as exc:
                if hasattr(exc, "errors"):
                    errors = exc.errors()
                    if errors:
                        first_error = errors[0]
                        loc = ".".join(str(part) for part in first_error.get("loc", ()))
                        message = first_error.get("msg", "is invalid")
                        if loc:
                            return (
                                None,
                                json.dumps(
                                    {"error": f"tasks[{i}].{loc} {message}"},
                                    ensure_ascii=False,
                                ),
                            )
                return (
                    None,
                    json.dumps(
                        {"error": f"tasks[{i}] is invalid"},
                        ensure_ascii=False,
                    ),
                )

        description = task_item.description.strip()
        prompt = task_item.prompt.strip()

        if not description:
            return (
                None,
                json.dumps(
                    {"error": f"tasks[{i}].description cannot be empty"},
                    ensure_ascii=False,
                ),
            )
        if not prompt:
            return (
                None,
                json.dumps(
                    {"error": f"tasks[{i}].prompt cannot be empty"},
                    ensure_ascii=False,
                ),
            )

        validated_tasks.append({"description": description, "prompt": prompt})

    return validated_tasks, None


# ============================================================================
# Loop compaction / large-result externalization
# ============================================================================


@dataclass(frozen=True)
class LoopCompactionOptions:
    enabled: bool = True
    threshold_tokens: int = 80_000
    summary_model: str = ""


@dataclass(frozen=True)
class LargeToolResultOptions:
    mode: Literal["ref_exec", "truncate", "raw"] = "ref_exec"
    threshold_tokens: int = 10_000


class _SummaryFailure(RuntimeError):
    pass


class _LoopRunState:
    """Per-run state for compaction and large-result projection."""

    def __init__(
        self,
        *,
        compaction: LoopCompactionOptions,
        large_results: LargeToolResultOptions,
        encoder: Any,
        encoder_ready: bool,
        filter_identity: Any,
        model_system_prompt: str | None = None,
    ) -> None:
        self.store = RefRunStore()
        self.encoder = encoder
        self.encoder_ready = encoder_ready
        self.compaction = compaction
        self.large_results = large_results
        self.effective_mode = large_results.mode
        self.mode_fixed = False
        self.mode_error_logged = False
        self.anchor: LoopUsageAnchor | None = None
        self.summary_text: str | None = None
        self.summary_target: str | None = None
        self.history_ref: str | None = None
        self.classification_cache: dict[str, Any] = {}
        self.truncate_cache: dict[str, str] = {}
        self.filter_identity = filter_identity
        self.model_system_prompt = model_system_prompt
        self.last_sent_form_data: Optional[dict] = None
        self.preserved_message_count = 0


def _is_forced_tool_choice(value: Any) -> bool:
    if isinstance(value, dict):
        choice_type = value.get("type")
        if choice_type in (None, "function", "tool"):
            return True
        return choice_type not in {"auto", "none"}
    if isinstance(value, str):
        return value not in {"auto", "none"}
    return False


def _neutralize_forced_tool_choice(body: dict) -> None:
    """Forced tool_choice/function_call would make the model call a tool on a
    request that must not execute tools; neutralize to "none" while keeping
    the tool definitions attached for cache-shape stability.
    """
    if body.get("tools") and _is_forced_tool_choice(body.get("tool_choice")):
        body["tool_choice"] = "none"
    elif not body.get("tools"):
        body.pop("tool_choice", None)
    if body.get("functions") and _is_forced_function_call(body.get("function_call")):
        body["function_call"] = "none"
    elif not body.get("functions"):
        body.pop("function_call", None)


def _payload_for_send(form_data: dict) -> dict:
    """Deep copy for the Core boundary: Core mutates payloads in place.

    ``metadata`` stays shared, as Core's body, ``__metadata__`` and request state
    are one dict.
    """
    body = copy.deepcopy(
        {key: value for key, value in form_data.items() if key != "metadata"}
    )
    if "metadata" in form_data:
        body["metadata"] = form_data["metadata"]
    return body


def _snapshot_boundary_index(
    snapshot_messages: Any,
    boundary_ids: set[str],
) -> int | None:
    """Locate the compaction boundary in the last-sent payload by tool-call ids."""
    if not boundary_ids or not isinstance(snapshot_messages, list):
        return None
    candidates = []
    for index, message in enumerate(snapshot_messages):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        ids = {
            tc.get("id")
            for tc in tool_calls
            if isinstance(tc, dict) and isinstance(tc.get("id"), str)
        }
        if ids == boundary_ids:
            candidates.append(index)
    if len(candidates) != 1:
        return None
    boundary = candidates[0]
    later_assistant_ids: set[str] = set()
    for message in snapshot_messages[boundary:]:
        if isinstance(message, dict) and message.get("role") == "assistant":
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if isinstance(tc, dict) and isinstance(tc.get("id"), str):
                        later_assistant_ids.add(tc["id"])
    answered: set[str] = set()
    for message in snapshot_messages[boundary + 1 :]:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        tool_call_id = message.get("tool_call_id")
        if tool_call_id not in later_assistant_ids:
            return None
        answered.add(tool_call_id)
    if not boundary_ids <= answered:
        return None
    return boundary


def _reader_available_in_payload(form_data: dict) -> tuple[bool, str]:
    tools = form_data.get("tools")
    if not isinstance(tools, list) or not tools:
        return False, "tools absent from final payload"
    tool_choice = form_data.get("tool_choice")
    if tool_choice == "none":
        return False, "tool_choice=none in final payload"
    if isinstance(tool_choice, dict):
        choice_type = tool_choice.get("type")
        forced = tool_choice.get("function")
        if isinstance(forced, dict) and forced.get("name") not in (None, REF_EXEC_TOOL_NAME):
            return False, "tool_choice forces another function"
        if choice_type not in (None, "function", "tool", "auto"):
            return False, f"tool_choice type {choice_type!r} excludes tool use"
    names = set()
    for tool in tools:
        if isinstance(tool, dict):
            function = tool.get("function")
            if isinstance(function, dict) and isinstance(function.get("name"), str):
                names.add(function["name"])
    if REF_EXEC_TOOL_NAME not in names:
        return False, "reader schema removed from final payload"
    return True, ""


async def _classify_tool_text(run: _LoopRunState, text: str) -> Any:
    cached = run.classification_cache.get(text)
    if cached is not None:
        return cached
    classification = await classify_ref_text(
        text,
        threshold_tokens=run.large_results.threshold_tokens,
        encoder=run.encoder if run.encoder_ready else None,
    )
    run.classification_cache[text] = classification
    return classification


async def _truncate_projected_messages(
    run: _LoopRunState, messages: list[dict]
) -> list[dict]:
    projected = []
    for message in messages:
        if (
            isinstance(message, dict)
            and message.get("role") == "tool"
            and isinstance(message.get("content"), str)
        ):
            content = message["content"]
            classification = await _classify_tool_text(run, content)
            if classification.eligible and classification.utf8_bytes:
                preview = run.truncate_cache.get(content)
                if preview is None:
                    preview = await asyncio.to_thread(
                        render_truncate_preview_sync,
                        content,
                        classification.utf8_bytes,
                        threshold_tokens=run.large_results.threshold_tokens,
                        encoder=run.encoder if run.encoder_ready else None,
                    )
                    if preview is None:
                        raise RefProjectionError(stage="tool truncate rendering")
                    run.truncate_cache[content] = preview
                message = {**message, "content": preview}
        projected.append(message)
    return projected


async def _ref_project_form_data(
    run: _LoopRunState,
    form_data: dict,
    *,
    check_reader: bool = True,
) -> dict:
    messages = form_data.get("messages")
    if not isinstance(messages, list):
        return form_data
    if check_reader:
        available, reason = _reader_available_in_payload(form_data)
        if not available:
            if not run.mode_fixed:
                run.effective_mode = "raw"
                run.mode_fixed = True
                if not run.mode_error_logged:
                    log.error(
                        "agent_ref_exec unavailable; using raw tool results for this loop "
                        "/ requested_mode=ref_exec effective_mode=raw reason=%s",
                        reason,
                    )
                    run.mode_error_logged = True
                return form_data
            if not run.mode_error_logged:
                log.error(
                    "agent_ref_exec unavailable after mode was fixed; keeping previews "
                    "and refs / reason=%s",
                    reason,
                )
                run.mode_error_logged = True
        else:
            run.mode_fixed = True
    plan = await project_native_tool_texts(
        messages,
        threshold_tokens=run.large_results.threshold_tokens,
        encoder=run.encoder if run.encoder_ready else None,
        preview_cache=run.store.preview_cache,
        classification_cache=run.classification_cache,
    )
    if not plan.catalog:
        return form_data
    for entry in plan.catalog:
        run.store.intern_tool_text(entry.source.text, entry)
    projected_messages = await apply_ref_projection_plan(messages, plan)
    return {**form_data, "messages": projected_messages}


async def _project_form_data(
    run: _LoopRunState,
    form_data: dict,
    *,
    check_reader: bool = True,
) -> dict:
    """One projection function for every provider send (loop + final)."""
    if run.effective_mode == "raw":
        return form_data
    if run.effective_mode == "truncate":
        messages = form_data.get("messages")
        if not isinstance(messages, list):
            return form_data
        projected = await _truncate_projected_messages(run, messages)
        return {**form_data, "messages": projected}
    return await _ref_project_form_data(run, form_data, check_reader=check_reader)


async def _estimation_messages(run: _LoopRunState, messages: list[dict]) -> list[dict]:
    """Uses the same ``project_native_tool_texts`` + ``apply_ref_projection_plan``
    path as ``_ref_project_form_data`` (sharing its caches) but never
    interns entries into the store — interning is send-time only.
    """
    if run.effective_mode == "raw":
        return messages
    if run.effective_mode == "truncate":
        return await _truncate_projected_messages(run, messages)
    plan = await project_native_tool_texts(
        messages,
        threshold_tokens=run.large_results.threshold_tokens,
        encoder=run.encoder if run.encoder_ready else None,
        preview_cache=run.store.preview_cache,
        classification_cache=run.classification_cache,
    )
    if not plan.catalog:
        return messages
    return await apply_ref_projection_plan(messages, plan)


def _fingerprint_kwargs(
    run: _LoopRunState,
    *,
    model_id: str,
    tools_param: Any,
) -> dict:
    return {
        "model_id": model_id,
        "tools_param": tools_param or [],
        "filter_identity": run.filter_identity,
    }


async def _estimate_loop_tokens(
    run: _LoopRunState,
    *,
    model_id: str,
    tools_param: Any,
    current_messages: list[dict],
    volatile_tokens: int,
    metadata: dict,
    user_obj: Any,
) -> int | None:
    if not run.encoder_ready or run.encoder is None:
        return None
    anchor = run.anchor
    prefix_fingerprint: str | None = None
    if anchor is not None and len(current_messages) >= anchor.stable_message_count:
        prefix_fingerprint = await asyncio.to_thread(
            build_loop_input_fingerprint,
            **_fingerprint_kwargs(run, model_id=model_id, tools_param=tools_param),
            stable_messages=current_messages[: anchor.stable_message_count],
        )
    suffix_estimate: int | None = None
    if (
        prefix_fingerprint is not None
        and prefix_fingerprint == anchor.input_fingerprint
    ):
        if len(current_messages) > anchor.stable_message_count:
            suffix_estimate = await asyncio.to_thread(
                estimate_messages_tokens,
                await _estimation_messages(
                    run, current_messages[anchor.stable_message_count :]
                ),
                encoder=run.encoder,
            )
        else:
            suffix_estimate = 0
        return estimate_with_anchor(
            anchor,
            current_fingerprint=prefix_fingerprint,
            current_messages=current_messages,
            current_volatile_tokens=volatile_tokens,
            suffix_token_estimate=suffix_estimate,
            full_estimate=None,
        )

    estimation_body: dict[str, Any] = {
        "messages": await _estimation_messages(run, current_messages)
    }
    if run.model_system_prompt:
        from open_webui.utils.payload import apply_system_prompt_to_body

        messages = estimation_body["messages"]
        if isinstance(messages, list):
            projected = list(messages)
            if (
                projected
                and isinstance(projected[0], dict)
                and projected[0].get("role") == "system"
            ):
                projected[0] = copy.deepcopy(projected[0])
            body = {"messages": projected, "metadata": metadata}
            await apply_system_prompt_to_body(
                run.model_system_prompt, body, metadata, user_obj
            )
            estimation_body["messages"] = body["messages"]
    if tools_param:
        estimation_body["tools"] = tools_param
    full = await asyncio.to_thread(
        estimate_body_tokens,
        estimation_body,
        encoder=run.encoder,
    )
    if run.summary_text:
        envelope = render_compaction_envelope(run.summary_text)
        envelope_tokens = await asyncio.to_thread(
            estimate_messages_tokens,
            [{"role": "user", "content": envelope}],
            encoder=run.encoder,
        )
        if envelope_tokens is not None:
            full = (full or 0) + envelope_tokens
    return full


async def _request_loop_summary(
    *,
    generate_chat_completion: Callable,
    request: Request,
    user_obj: Any,
    summary_body: dict,
) -> str:
    body = summary_body
    tools_attached = bool(body.get("tools") or body.get("functions"))
    attempts = 0
    while attempts < 3:
        attempts += 1
        try:
            response = await generate_chat_completion(
                request=isolate_request_state(request, body["metadata"]),
                form_data=_payload_for_send(body),
                user=user_obj,
                bypass_filter=True,
            )
        except Exception as exc:
            # ``str(exc)`` of an HTTPException is "503: ..." which never
            # matches the "status 503" marker; classify on the real
            # status_code attribute first.
            if (
                classify_provider_failure(
                    status_code=getattr(exc, "status_code", None),
                    error_text=str(exc),
                )
                == "transient"
            ):
                continue
            raise _SummaryFailure(f"Sub-agent compaction summary failed: {exc}") from exc
        error_text = format_chat_completion_error(response)
        if error_text is not None:
            if (
                classify_provider_failure(
                    status_code=getattr(response, "status_code", None),
                    error_text=error_text,
                )
                == "transient"
            ):
                continue
            raise _SummaryFailure(
                f"Sub-agent compaction summary failed: {error_text}"
            )
        incomplete_reason = summary_response_incomplete_reason(response)
        if incomplete_reason is not None:
            raise _SummaryFailure(
                "Sub-agent compaction summary failed: summarizer stopped before "
                f"completing the summary ({incomplete_reason})"
            )
        if summary_choice_has_tool_calls(response):
            if tools_attached:
                body = strip_tool_request_keys(body)
                tools_attached = False
                continue
            raise _SummaryFailure(
                "Sub-agent compaction summary failed: summarizer returned tool calls "
                "even without tools"
            )
        text = extract_summary_text(response)
        if text:
            return text
        raise _SummaryFailure(
            "Sub-agent compaction summary failed: summarizer returned no text content"
        )
    raise _SummaryFailure(
        "Sub-agent compaction summary failed: summarizer exhausted 3 attempts"
    )


async def _apply_system_model_params(request: Request, body: dict) -> dict:
    import copy
    import importlib.util

    # Core's context compaction applies these params from 0.11.1, the release that added this helper.
    try:
        from open_webui.models.config import Config
        from open_webui.utils.payload import apply_params_to_form_data
    except ImportError:
        return body

    # Core 0.14.0 renamed task.model.params to system_model.params.
    key = (
        "system_model.params"
        if importlib.util.find_spec("open_webui.routers.system_model") is not None
        else "task.model.params"
    )
    params = await Config.get(key, {}) or {}
    if not isinstance(params, dict):
        params = {}
    params = {k: v for k, v in params.items() if v is not None and v != ""}
    model = request.app.state.MODELS.get(body["model"]) or {}
    # The request Core's context compaction builds (utils/context_compaction.py:544-555).
    summary = {name: body[name] for name in ("model", "messages", "stream", "metadata", "tools") if name in body}
    # Core's helper decodes custom_params in place, and Config.get can return the shared default.
    applied = apply_params_to_form_data(dict(summary), model, copy.deepcopy(params))
    if applied == apply_params_to_form_data(dict(summary), model, {}):
        return body
    for name in ("tool_choice", "parallel_tool_calls"):
        if name in body and name not in applied:
            applied[name] = body[name]
    return applied


async def _build_summary_body(
    run: _LoopRunState,
    *,
    request: Request,
    user_obj: Any,
    model_id: str,
    boundary: int,
) -> dict:
    snapshot = run.last_sent_form_data or {}
    snapshot_messages = snapshot.get("messages")
    if not isinstance(snapshot_messages, list):
        raise _SummaryFailure(
            "Sub-agent compaction summary failed: last sent payload has no messages"
        )
    body = dict(snapshot)
    sent_model = snapshot.get("model") or model_id
    summary_model = run.compaction.summary_model.strip()
    summarized = [
        *snapshot_messages[:boundary],
        {"role": "user", "content": SUMMARY_PROMPT},
    ]
    if summary_model and run.summary_target is None:
        configured = request.app.state.MODELS.get(summary_model, {})
        if configured.get("owned_by") == "router":
            try:
                run.summary_target, _ = await route_router_model(request, configured, user_obj, summarized)
            except Exception as exc:
                detail = getattr(exc, "detail", str(exc))
                raise _SummaryFailure(f"Sub-agent compaction summary failed: {detail}") from exc
    body["model"] = run.summary_target or summary_model or sent_model
    if body["model"] != sent_model:
        summarized = without_replayed_reasoning(summarized)
    body["messages"] = summarized
    body["stream"] = False
    metadata = dict(snapshot.get("metadata") or {})
    metadata["model_id"] = body["model"]
    metadata["task"] = "sub_agent_summary"
    metadata.pop("files", None)
    body["metadata"] = metadata
    body = await _apply_system_model_params(request, body)
    _neutralize_forced_tool_choice(body)
    return body


def _assistant_tool_call_id_set(messages: Any) -> set[str]:
    ids: set[str] = set()
    if not isinstance(messages, list):
        return ids
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if isinstance(tc, dict) and isinstance(tc.get("id"), str):
                    ids.add(tc["id"])
    return ids


async def _compact_loop_context(
    run: _LoopRunState,
    *,
    generate_chat_completion: Callable,
    request: Request,
    user_obj: Any,
    model_id: str,
    current_messages: list[dict],
    event_emitter: Optional[Callable],
) -> list[dict]:
    cut = select_loop_compaction_cut(
        current_messages, preserved_count=run.preserved_message_count
    )
    if cut is None:
        return current_messages

    snapshot_messages = (run.last_sent_form_data or {}).get("messages")
    first_kept = cut.tail_messages[0] if cut.tail_messages else None
    boundary_ids: set[str] = set()
    if isinstance(first_kept, dict):
        tool_calls = first_kept.get("tool_calls")
        if isinstance(tool_calls, list):
            boundary_ids = {
                tc.get("id")
                for tc in tool_calls
                if isinstance(tc, dict) and isinstance(tc.get("id"), str)
            }
    boundary = _snapshot_boundary_index(snapshot_messages, boundary_ids)
    if boundary is None:
        raise _SummaryFailure(
            "Sub-agent compaction summary failed: compaction boundary could not be "
            "uniquely located in the last sent payload"
        )
    snapshot_folded_ids = _assistant_tool_call_id_set(
        list(snapshot_messages or [])[:boundary]
    ) - _assistant_tool_call_id_set(cut.preserved_messages)
    if snapshot_folded_ids != _assistant_tool_call_id_set(cut.summarization_prefix):
        raise _SummaryFailure(
            "Sub-agent compaction summary failed: folded assistant tool-call ids "
            "do not match the last sent payload prefix"
        )
    summary_body = await _build_summary_body(
        run, request=request, user_obj=user_obj, model_id=model_id, boundary=boundary
    )

    if event_emitter:
        await event_emitter(
            {
                "type": "status",
                "data": {
                    "description": "Sub-agent compacting context...",
                    "done": False,
                },
            }
        )

    summary = await _request_loop_summary(
        generate_chat_completion=generate_chat_completion,
        request=request,
        user_obj=user_obj,
        summary_body=summary_body,
    )
    run.summary_text = summary
    run.anchor = None
    if run.effective_mode == "ref_exec":
        records = await asyncio.to_thread(
            canonical_history_records,
            cut.summarization_prefix,
        )
        run.history_ref = await asyncio.to_thread(
            run.store.add_history_records,
            records,
        )

    compacted: list[dict] = [*cut.preserved_messages, *cut.tail_messages]
    live_tool_texts = {
        message.get("content")
        for message in compacted
        if isinstance(message, dict)
        and message.get("role") == "tool"
        and isinstance(message.get("content"), str)
    }
    run.truncate_cache = {
        text: preview
        for text, preview in run.truncate_cache.items()
        if text in live_tool_texts
    }
    run.classification_cache = {
        text: classification
        for text, classification in run.classification_cache.items()
        if text in live_tool_texts
    }
    return compacted


def _embed_envelope_for_send(run: _LoopRunState, messages: list[dict]) -> list[dict]:
    if not run.summary_text:
        return messages
    envelope = render_compaction_envelope(
        run.summary_text,
        (
            None
            if run.effective_mode != "ref_exec" or run.history_ref is None
            else _history_manifest_json(run)
        ),
    )
    embedded = []
    task_index = loop_task_message_index(messages, run.preserved_message_count)
    for index, message in enumerate(messages):
        if index == task_index:
            embedded.append(embed_envelope_in_task_message(message, envelope))
        else:
            embedded.append(message)
    return embedded


def _history_manifest_json(run: _LoopRunState) -> str | None:
    if run.history_ref is None:
        return None
    payload = run.store.history_manifest_payload(run.history_ref)
    if payload is None:
        return None
    return json.dumps([payload], ensure_ascii=False, sort_keys=True, separators=(",", ":"))


async def _send_loop_request(
    run: _LoopRunState,
    *,
    generate_chat_completion: Callable,
    request: Request,
    user_obj: Any,
    model_id: str,
    agent_requests: AgentRequests,
    filter_pipeline: Any,
    current_messages: list[dict],
    trailing_message: Optional[dict],
    merge_trailing_into_last_user: bool,
    metadata: dict,
    check_reader: bool,
    neutralize_tool_choice: bool,
    tools: Any = ...,
    final_answer: bool = False,
) -> tuple[Optional[str], Any, dict, Optional[str]]:
    """The one provider-send path shared by the loop and final requests."""
    fingerprint: Optional[str] = None
    if run.compaction.enabled:
        fingerprint = await asyncio.to_thread(
            build_loop_input_fingerprint,
            **_fingerprint_kwargs(
                run, model_id=model_id, tools_param=agent_requests.tools_param
            ),
            stable_messages=current_messages,
        )

    final_answer_payload = core_final_answer_payload() if final_answer else None
    messages = copy.deepcopy(current_messages)
    if trailing_message is not None and final_answer_payload is None:
        last = messages[-1] if messages else None
        last_role = last.get("role") if isinstance(last, dict) else None
        if merge_trailing_into_last_user and last_role == "user":
            # Merging the trailing note into the trailing user message
            # avoids two consecutive user turns, which strict
            # role-alternation validators reject. Later loop iterations
            # end with a tool result, where appending is safe.
            merged = dict(last)
            note_text = trailing_message.get("content", "")
            content = merged.get("content", "")
            if isinstance(content, list):
                merged["content"] = content + [
                    {"type": "text", "text": f"\n\n{note_text}"}
                ]
            else:
                merged["content"] = (
                    f"{content}\n\n{note_text}" if content else note_text
                )
            messages[-1] = merged
        else:
            messages.append(copy.deepcopy(trailing_message))
    messages = _embed_envelope_for_send(run, messages)
    agent_requests.metadata.update(metadata)
    form_data = await agent_requests.next_form(filter_pipeline, messages, tools=tools, final_answer=final_answer)
    if tools is None:
        form_data = strip_tool_request_keys(form_data)
    if final_answer_payload is not None:
        form_data = final_answer_form(final_answer_payload, form_data, trailing_message["content"])
    if neutralize_tool_choice and final_answer_payload is None:
        _neutralize_forced_tool_choice(form_data)

    try:
        form_data = await _project_form_data(
            run, form_data, check_reader=check_reader
        )
    except RefProjectionError as projection_failure:
        log.error(
            "Sub-agent large-result projection failed: %s", projection_failure
        )
        return (
            f"Error during sub-agent execution: {projection_failure}",
            None,
            {},
            fingerprint,
        )

    try:
        run.last_sent_form_data = form_data
        response = await generate_chat_completion(
            request=agent_requests.chat_request,
            form_data=_payload_for_send(form_data),
            user=user_obj,
            bypass_filter=True,  # We handle filters manually above
        )
    except Exception as e:
        log.exception(f"Error in sub-agent completion: {e}")
        return (
            f"Error during sub-agent execution: {e}",
            None,
            {},
            fingerprint,
        )
    return None, response, form_data, fingerprint


async def run_sub_agent_loop(
    request: Request,
    user: Any,
    model_id: str,
    messages: List[dict],
    tools_dict: dict,
    max_iterations: int,
    filter_pipeline: dict,
    event_emitter: Optional[Callable],
    extra_params: dict,
    iteration_note_role: Literal["user", "system"],
    compaction: LoopCompactionOptions,
    large_results: LargeToolResultOptions,
    skills: list[str],
    status_truncate_chars: int,
) -> str:
    """Run the sub-agent tool loop until completion.

    Args:
        request: FastAPI request object
        user: User model object
        model_id: Model ID to use for completions
        messages: Initial messages for the sub-agent
        tools_dict: Dict of available tools
        max_iterations: Maximum number of tool call iterations
        event_emitter: Optional event emitter for status updates
        extra_params: Extra parameters for tool execution
        filter_pipeline: The resolved model route and filters for this loop
        iteration_note_role: Role for the per-iteration meta note ("user" keeps the
            leading system message intact; "system" appends an extra system message)
        skills: Skill tags and manifest inherited from the parent conversation

    Returns:
        Final text response from the sub-agent
    """
    generate_chat_completion = core_chat_completion(extra_params)

    custom_tools = await model_custom_tools(request, filter_pipeline)
    encoder: Any = None
    if compaction.enabled or large_results.mode != "raw":
        encoder, _encoding_name = await asyncio.to_thread(
            resolve_tiktoken_encoder, request
        )
    model_system_prompt: str | None = None
    if compaction.enabled and encoder is not None:
        resolved_model = await saved_model_info(request, filter_pipeline["model_id"])
        if resolved_model is not None:
            system_prompt = resolved_model.params.model_dump().get("system")
            if isinstance(system_prompt, str) and system_prompt:
                model_system_prompt = system_prompt
    if encoder is None and compaction.enabled:
        log.warning(
            "Sub-agent context compaction could not resolve a tiktoken encoder; "
            "compaction will not trigger for this loop"
        )
    filter_identity = list(extra_params.get("__metadata__", {}).get("filter_ids") or [])
    run = _LoopRunState(
        compaction=compaction,
        large_results=large_results,
        encoder=encoder,
        encoder_ready=encoder is not None,
        filter_identity=filter_identity,
        model_system_prompt=model_system_prompt,
    )

    loop_tools_dict = dict(tools_dict)
    always_loaded: tuple[str, ...] = ()
    if large_results.mode == "ref_exec":
        if REF_EXEC_TOOL_NAME in tools_dict:
            run.effective_mode = "raw"
            run.mode_error_logged = True
            log.error(
                "agent_ref_exec unavailable; using raw tool results for this loop "
                "/ requested_mode=ref_exec effective_mode=raw reason=tool name "
                "already present in the sub-agent tool set"
            )
        else:
            reader = build_ref_reader(
                run.store,
                threshold_tokens=large_results.threshold_tokens,
                encoder=encoder,
            )
            loop_tools_dict[REF_EXEC_TOOL_NAME] = {
                "spec": ref_exec_tool_spec_payload()["function"],
                "callable": reader,
            }
            always_loaded = (REF_EXEC_TOOL_NAME,)

    agent_requests = AgentRequests(loop_tools_dict, extra_params, custom_tools, always_loaded)

    current_messages = await agent_requests.prepare(
        filter_pipeline,
        request,
        {
            "model": model_id,
            "messages": copy.deepcopy(list(messages)),
            "stream": False,
            "metadata": {
                "task": "sub_agent",
                "sub_agent_iteration": 1,
                "filter_ids": extra_params.get("__metadata__", {}).get("filter_ids", []),
            },
        },
        skills,
    )
    run.preserved_message_count = len(current_messages)
    loop_tools_dict, extra_params = agent_requests.tools_dict, agent_requests.extra_params
    iteration = 0

    while max_iterations == 0 or iteration < max_iterations:
        iteration += 1

        if event_emitter:
            iteration_label = (
                f"Sub-agent iteration {iteration}"
                if max_iterations == 0
                else f"Sub-agent iteration {iteration}/{max_iterations}"
            )
            await event_emitter(
                {
                    "type": "status",
                    "data": {
                        "description": iteration_label,
                        "done": False,
                    },
                }
            )

        # Build iteration context message.
        iteration_info: Optional[str] = None
        volatile_tokens = 0
        if max_iterations != 0:
            iteration_info = f"[Iteration {iteration}/{max_iterations}]"
            if iteration == max_iterations:
                iteration_info += " This is your FINAL tool call opportunity."

        send_metadata = {
            "task": "sub_agent",
            "sub_agent_iteration": iteration,
            "filter_ids": extra_params.get("__metadata__", {}).get("filter_ids", []),
        }

        if run.compaction.enabled:
            if iteration_info:
                volatile_tokens = (
                    await asyncio.to_thread(
                        estimate_messages_tokens,
                        [{"role": iteration_note_role, "content": iteration_info}],
                        encoder=run.encoder,
                    )
                    or 0
                )
            try:
                estimate = await _estimate_loop_tokens(
                    run,
                    model_id=model_id,
                    tools_param=agent_requests.tools_param,
                    current_messages=current_messages,
                    volatile_tokens=volatile_tokens,
                    metadata=send_metadata,
                    user_obj=user,
                )
            except RefProjectionError:
                raise
            except Exception:
                log.exception("Sub-agent compaction estimate failed; skipping compaction")
                estimate = None
            if estimate is not None and estimate >= run.compaction.threshold_tokens:
                try:
                    current_messages = await _compact_loop_context(
                        run,
                        generate_chat_completion=generate_chat_completion,
                        request=request,
                        user_obj=user,
                        model_id=model_id,
                        current_messages=current_messages,
                        event_emitter=event_emitter,
                    )
                except _SummaryFailure as failure:
                    log.error("%s", failure)
                    return str(failure)

        error, response, sent_form, fingerprint = (
            await _send_loop_request(
                run,
                generate_chat_completion=generate_chat_completion,
                request=request,
                user_obj=user,
                model_id=model_id,
                agent_requests=agent_requests,
                filter_pipeline=filter_pipeline,
                current_messages=current_messages,
                trailing_message=(
                    {"role": iteration_note_role, "content": iteration_info}
                    if iteration_info is not None
                    else None
                ),
                merge_trailing_into_last_user=(iteration_note_role == "user"),
                metadata=send_metadata,
                check_reader=True,
                neutralize_tool_choice=False,
            )
        )
        if error is not None:
            return error

        usage = response_usage(response)
        observed_input = usage_input_tokens(usage) if usage is not None else None
        if (
            observed_input is not None
            and run.compaction.enabled
            and fingerprint is not None
        ):
            run.anchor = LoopUsageAnchor(
                input_tokens=observed_input,
                stable_message_count=len(current_messages),
                input_fingerprint=fingerprint,
                volatile_message_tokens=volatile_tokens if iteration_info else 0,
            )

        # Handle response: surface upstream errors (JSONResponse,
        # PlainTextResponse, etc.) verbatim so the parent loop sees the
        # real cause instead of an opaque ``Unexpected response type``.
        error_msg = format_chat_completion_error(response)
        if error_msg is not None:
            return error_msg

        if isinstance(response, dict):
            choices = response.get("choices", [])
            if not choices:
                return "No response from model"

            choice = choices[0]
            if not isinstance(choice, Mapping):
                return f"API returned malformed response: choices[0] is {type(choice).__name__}, not a mapping"

            message = choice.get("message", {})
            if not isinstance(message, Mapping):
                return f"API returned malformed response: message is {type(message).__name__}, not a mapping"

            content, tool_calls = take_tool_calls(choice, sent_form, agent_requests.tool_state)

            # Emit status with LLM response content
            if event_emitter and content:
                await event_emitter(
                    {
                        "type": "status",
                        "data": {
                            "description": truncate_status(f"[Step {iteration}] Assistant: {content.replace(chr(10), ' ')}", status_truncate_chars),
                            "done": False,
                        },
                    }
                )

            # If no tool calls, we're done
            if not tool_calls:
                return content or ""

            # Normalize: filter out non-mapping entries from tool_calls
            if not isinstance(tool_calls, Sequence) or isinstance(tool_calls, (str, bytes)):
                return (
                    f"API returned malformed response: tool_calls is "
                    f"{type(tool_calls).__name__}, not a sequence. "
                    f"Content so far: {content or '(none)'}"
                )
            raw_count = len(tool_calls)
            tool_calls = [tc for tc in tool_calls if isinstance(tc, Mapping)]
            if not tool_calls:
                if raw_count > 0:
                    return (
                        f"API returned malformed response: {raw_count} tool_calls "
                        f"entries were all non-mapping. "
                        f"Content so far: {content or '(none)'}"
                    )
                return content or ""

            # Emit status with tool calls summary
            if event_emitter:
                tool_names = [
                    tc["function"].get("name", "unknown") if isinstance(tc.get("function"), Mapping) else "malformed"
                    for tc in tool_calls
                ]
                await event_emitter(
                    {
                        "type": "status",
                        "data": {
                            "description": truncate_status(f"[Step {iteration}] Tool calls: {', '.join(tool_names)}", status_truncate_chars),
                            "done": False,
                        },
                    }
                )

            normalized_tool_calls = []
            for tc in tool_calls:
                tc_func = tc.get("function")
                if not isinstance(tc_func, Mapping):
                    continue
                args = tc_func.get("arguments", "{}")
                if not isinstance(args, str):
                    try:
                        args = json.dumps(args, ensure_ascii=False)
                    except Exception:
                        args = str(args)
                normalized_tool_calls.append({
                    **tc,
                    "function": {**tc_func, "arguments": args},
                })
            if not normalized_tool_calls:
                return (
                    f"API returned malformed response: all tool_calls had invalid "
                    f"'function' fields. Content so far: {content or '(none)'}"
                )

            current_messages.append(assistant_turn(message, content, normalized_tool_calls, extra_params))

            # Execute each tool call
            tool_images = []
            for tool_call in normalized_tool_calls:
                tc_func = tool_call.get("function")
                tool_args_raw = tc_func.get("arguments", "{}") if isinstance(tc_func, dict) else "{}"
                tool_args_display = str(tool_args_raw).replace(chr(10), " ") if tool_args_raw else "{}"

                if event_emitter:
                    await event_emitter(
                        {
                            "type": "status",
                            "data": {
                                "description": truncate_status(f"[Step {iteration}] Args: {tool_args_display}", status_truncate_chars),
                                "done": False,
                            },
                        }
                    )

                result = await execute_tool_call(
                    tool_call,
                    loop_tools_dict,
                    {
                        **extra_params,
                        "__messages__": current_messages,
                    },
                    event_emitter=event_emitter,
                    state=agent_requests.tool_state,
                )

                # Emit status with tool result
                tool_images.extend(result.get("images", []))
                if event_emitter:
                    result_content = result["content"].replace(chr(10), ' ') if result["content"] else "(empty)"
                    await event_emitter(
                        {
                            "type": "status",
                            "data": {
                                "description": truncate_status(f"[Step {iteration}] Result: {result_content}", status_truncate_chars),
                                "done": False,
                            },
                        }
                    )

                # Add tool result to conversation
                current_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": result["tool_call_id"],
                        "content": result["content"],
                    }
                )

            append_tool_result_images(current_messages, tool_images)
            if agent_requests.tool_state.stop_reason:
                break

    stopped = bool(agent_requests.tool_state.stop_reason)
    if event_emitter:
        await event_emitter(
            {
                "type": "status",
                "data": {
                    "description": (
                        "Tool use stopped" if stopped else f"Max iterations ({max_iterations}) reached"
                    ),
                    "done": False,
                },
            }
        )

    final_instruction = final_answer_instruction(
        agent_requests.tool_state,
        "Maximum tool iterations reached. Please provide your final answer "
        "based on the information gathered so far.",
    )
    final_metadata = {
        "task": "sub_agent",
        "sub_agent_iteration": iteration + 1,
        "filter_ids": extra_params.get("__metadata__", {}).get("filter_ids", []),
    }
    if run.compaction.enabled:
        volatile_tokens = (
            await asyncio.to_thread(
                estimate_messages_tokens,
                [{"role": "user", "content": final_instruction}],
                encoder=run.encoder,
            )
            or 0
        )
        try:
            estimate = await _estimate_loop_tokens(
                run,
                model_id=model_id,
                tools_param=agent_requests.tools_param,
                current_messages=current_messages,
                volatile_tokens=volatile_tokens,
                metadata=final_metadata,
                user_obj=user,
            )
        except RefProjectionError:
            raise
        except Exception:
            log.exception("Sub-agent compaction estimate failed; skipping compaction")
            estimate = None
        if estimate is not None and estimate >= run.compaction.threshold_tokens:
            try:
                current_messages = await _compact_loop_context(
                    run,
                    generate_chat_completion=generate_chat_completion,
                    request=request,
                    user_obj=user,
                    model_id=model_id,
                    current_messages=current_messages,
                    event_emitter=event_emitter,
                )
            except _SummaryFailure as failure:
                log.error("%s", failure)
                return str(failure)

    final_request = dict(
        generate_chat_completion=generate_chat_completion,
        request=request,
        user_obj=user,
        model_id=model_id,
        agent_requests=agent_requests,
        filter_pipeline=filter_pipeline,
        current_messages=current_messages,
        trailing_message={"role": "user", "content": final_instruction},
        merge_trailing_into_last_user=False,
        metadata=final_metadata,
        check_reader=False,
        neutralize_tool_choice=True,
        final_answer=True,
    )
    error, response, _form_data, _fingerprint = await _send_loop_request(
        run, **final_request
    )
    if error is not None:
        return error

    error_msg = format_chat_completion_error(response)
    if error_msg is not None:
        return error_msg

    def _final_message_text(candidate: Any) -> tuple[Optional[str], bool]:
        if not isinstance(candidate, dict):
            return None, False
        choices = candidate.get("choices", [])
        if not choices or not isinstance(choices[0], Mapping):
            return None, False
        message = choices[0].get("message", {})
        if not isinstance(message, Mapping):
            return None, False
        content = message.get("content", "")
        return (
            content if isinstance(content, str) else None,
            bool(message.get("tool_calls")),
        )

    content, has_tool_calls = _final_message_text(response)
    if has_tool_calls:
        error, response, _form_data, _fingerprint = await _send_loop_request(
            run, **final_request, tools=None
        )
        if error is not None:
            return error
        error_msg = format_chat_completion_error(response)
        if error_msg is not None:
            return error_msg
        content, _has_tool_calls = _final_message_text(response)
    if content:
        return content

    if stopped:
        return "Sub-agent stopped using tools without providing a final response."
    return "Sub-agent reached maximum iterations without providing a final response."


async def load_sub_agent_tools(
    request: Request,
    user: Any,
    valves: Any,
    metadata: dict,
    model: dict,
    extra_params: dict,
    self_tool_id: Optional[str],
) -> tuple[dict, dict]:
    """Load regular, MCP, terminal, direct, and builtin tools for sub-agent.

    Thin wrapper around ``shared.tool_loader.build_tools_dict`` that
    parses sub_agent's ``AVAILABLE_TOOL_IDS`` / ``EXCLUDED_TOOL_IDS``
    valves, adds ``self_tool_id`` to the exclusion set to prevent the
    sub-agent from recursing into its own plugin, and pre-resolves the
    terminal binding / direct tool servers so the canonical helper
    doesn't re-read ``request.body()``.
    """
    metadata = metadata or {}
    extra_params = extra_params or {}
    debug = bool(getattr(valves, "DEBUG", False))

    terminal_id = await resolve_terminal_id_from_request_and_metadata(
        request=request,
        metadata=metadata,
        debug=debug,
    )
    direct_tool_servers = await resolve_direct_tool_servers_from_request_and_metadata(
        metadata=metadata,
        request=request,
        debug=debug,
    )

    available_tool_ids: list[str] = []
    if metadata.get("tool_ids"):
        available_tool_ids = list(metadata.get("tool_ids", []))

    if debug:
        log.info(f"[SubAgent] AVAILABLE_TOOL_IDS valve: '{valves.AVAILABLE_TOOL_IDS}'")
        log.info(f"[SubAgent] Available tool_ids from metadata: {available_tool_ids}")
        log.info(f"[SubAgent] self_tool_id: {self_tool_id}")
        log.info(f"[SubAgent] resolved terminal_id: {terminal_id}")
        log.info(
            f"[SubAgent] resolved direct tool servers: {len(direct_tool_servers)}"
        )

    excluded: set = set()
    if valves.EXCLUDED_TOOL_IDS.strip():
        excluded = {
            tid.strip() for tid in valves.EXCLUDED_TOOL_IDS.split(",") if tid.strip()
        }

    # Always exclude this tool itself to prevent infinite recursion
    if not self_tool_id:
        log.warning(
            "[SubAgent] self_tool_id is None, cannot exclude self from tool list. "
            "Recursion prevention may not work."
        )
    else:
        excluded.add(self_tool_id)

    if debug:
        log.info(f"[SubAgent] EXCLUDED_TOOL_IDS valve: '{valves.EXCLUDED_TOOL_IDS}'")
        if excluded:
            log.info(f"[SubAgent] Excluded tool IDs (including self): {sorted(excluded)}")

    if valves.AVAILABLE_TOOL_IDS.strip():
        tool_id_list = [
            tid.strip() for tid in valves.AVAILABLE_TOOL_IDS.split(",") if tid.strip()
        ]
        if debug:
            log.info(f"[SubAgent] Using AVAILABLE_TOOL_IDS valve: {tool_id_list}")
    else:
        tool_id_list = available_tool_ids
        if debug:
            log.info(
                f"[SubAgent] Using all available tool_ids from metadata: {tool_id_list}"
            )

    return await build_tools_dict(
        request=request,
        model=model,
        metadata=metadata,
        user=user,
        valves=valves,
        extra_params=extra_params,
        tool_id_list=tool_id_list,
        excluded_tool_ids=excluded,
        resolved_terminal_id=terminal_id,
        resolved_direct_tool_servers=direct_tool_servers,
    )


# ============================================================================
# Tools class
# ============================================================================


class Tools:
    """Sub-Agent tool for autonomous task completion."""

    class Valves(BaseModel):
        DEFAULT_MODEL: str = Field(
            default="",
            description="Default model ID for sub-agent tasks. Leave empty to use the same model as the main conversation.",
        )
        MAX_ITERATIONS: int = Field(
            default=50,
            ge=0,
            description=(
                "Maximum number of tool-call iterations per sub-agent task. "
                "Set to 0 for no iteration limit."
            ),
        )
        AVAILABLE_TOOL_IDS: str = Field(
            default="",
            description=(
                "[Advanced] Comma-separated list of tool IDs available to sub-agents. "
                "Leave empty (recommended) to use only tools enabled in the chat UI. "
                "When set, ONLY these tools are available (overrides chat UI tool selection). "
                "This controls regular tools only; builtin tools (web search, memory, etc.) "
                "are controlled separately by the ENABLE_*_TOOLS toggles below. "
                "WARNING: Mismatched tool sets between main AI and sub-agent can cause failures - "
                "the main AI may instruct the sub-agent to use tools it doesn't have. "
                "Tool server IDs (e.g., MCPO/OpenAPI) require 'server:' prefix (e.g., 'server:context7'). "
                "To find exact tool IDs, enable DEBUG, enable the desired tools in the chat UI, "
                "invoke the sub-agent, and check server logs for '[SubAgent] Available tool_ids from metadata'."
            ),
        )
        EXCLUDED_TOOL_IDS: str = Field(
            default="",
            description=(
                "Comma-separated list of tool IDs to exclude from sub-agents (e.g., this tool itself to prevent recursion). "
                "This controls regular tools only; to disable builtin tools, use the ENABLE_*_TOOLS toggles. "
                "If unsure about tool IDs or exclusion behavior, enable DEBUG and check server logs."
            ),
        )
        APPLY_INLET_FILTERS: bool = Field(
            default=True,
            description="Apply inlet and request filters (e.g., user_info_injector) to sub-agent model requests. Outlet filters are never applied to sub-agent responses.",
        )

        # Builtin tool category toggles
        ENABLE_TIME_TOOLS: bool = Field(
            default=True,
            description=(
                "Enable time utilities (get_current_timestamp). "
                "NOTE for all ENABLE_*_TOOLS toggles: These can only disable builtin tools; "
                "they cannot enable tools that are disabled by global admin settings, "
                "model capabilities, or chat UI features (e.g., web search)."
            ),
        )
        ENABLE_WEB_TOOLS: bool = Field(
            default=True,
            description="Enable web search tools (search_web, fetch_url).",
        )
        ENABLE_IMAGE_TOOLS: bool = Field(
            default=True,
            description="Enable image generation and editing tools (generate_image).",
        )
        ENABLE_VIDEO_TOOLS: bool = Field(
            default=True,
            description="Enable the video generation tool (generate_video).",
        )
        ENABLE_FILE_TOOLS: bool = Field(
            default=True,
            description=(
                "Enable Core tools for listing, searching, reading, and showing files attached to the current chat "
                "(list_chat_files, query_chat_files, grep_chat_files, view_file, display_file). Files exposed through "
                "attached knowledge remain controlled by ENABLE_KNOWLEDGE_TOOLS; if it provides view_file or "
                "display_file, that viewer can still open chat attachments by ID even with ENABLE_FILE_TOOLS off."
            ),
        )
        ENABLE_KNOWLEDGE_TOOLS: bool = Field(
            default=True,
            description="Enable knowledge base tools (list/search/query knowledge bases and files).",
        )
        ENABLE_CHAT_TOOLS: bool = Field(
            default=True,
            description="Enable chat history tools (search_chats, view_chat).",
        )
        ENABLE_USERS_TOOLS: bool = Field(
            default=True,
            description="Enable the user directory search tool (search_users).",
        )
        ENABLE_MEMORY_TOOLS: bool = Field(
            default=True,
            description=(
                "Enable memory tools (search_memories, list_memory_paths, read_memory_path, list_memories, "
                "update_memory)."
            ),
        )
        ENABLE_NOTES_TOOLS: bool = Field(
            default=True,
            description="Enable notes tools (search_notes, manage_note).",
        )
        ENABLE_CANVAS_TOOLS: bool = Field(
            default=True,
            description="Enable canvas tools (search_canvases, manage_canvas).",
        )
        ENABLE_ARTIFACT_TOOLS: bool = Field(
            default=True,
            description="Enable artifact tools (search_artifacts, manage_artifact).",
        )
        ENABLE_CHANNELS_TOOLS: bool = Field(
            default=True,
            description="Enable channels tools (search_channels, search_channel_messages, etc.).",
        )
        ENABLE_TERMINAL_TOOLS: bool = Field(
            default=True,
            description=(
                "Enable Open Terminal tools for the machine selected in the chat "
                "(e.g., run_command, list_files, read_file, write_file, display_file)."
            ),
        )
        ENABLE_CODE_INTERPRETER_TOOLS: bool = Field(
            default=True,
            description="Enable code interpreter tools (execute_code).",
        )
        ENABLE_PROGRAM_TOOLS: bool = Field(
            default=True,
            description="Enable the programmatic tool calling tool (run_program).",
        )
        ENABLE_SKILLS_TOOLS: bool = Field(
            default=True,
            description="Pass the parent conversation's skills to the sub-agent and allow the skill reading tools (view_skill, read_skill_file, grep_skill_files). The sub-agent gets the parent's <skill> blocks and <available_skills> list; when the parent's model has skill tools and so got only the list, a sub-agent whose model has skill tools gets the list and the skills the chat activated as tool results instead, as Open WebUI gives them to a delegated task. If its model has no skill tools, it gets the chat's skills inlined the way Open WebUI does for such a model instead. When off, the sub-agent gets no skills or skill tools.",
        )
        ENABLE_SKILLS_WRITE_TOOLS: bool = Field(
            default=False,
            description=(
                "Enable skill writing tools (update_skill_files, create_skill). "
                "Off by default because they change saved skills. Requires ENABLE_SKILLS_TOOLS."
            ),
        )
        ENABLE_TOOL_CREATION_TOOLS: bool = Field(
            default=False,
            description=(
                "Enable workspace tool creation (create_tool or manage_tool). "
                "With manage_tool, agents can also view the source code of tools the user can edit "
                "and update those tools. This applies even if the setting was already on. "
                "Off by default because saving a tool runs its code on the server."
            ),
        )
        ENABLE_MODEL_TOOLS: bool = Field(
            default=False,
            description=(
                "Enable the workspace model tool (manage_model). "
                "Off by default because it creates and updates workspace models."
            ),
        )
        ENABLE_SUBAGENT_TOOLS: bool = Field(
            default=False,
            description=(
                "Enable Core subagent tools (delegate_task, timer, send_message). Off by default because delegated "
                "sub-agents use the parent conversation's tools rather than this agent's restrictions, "
                "timer can schedule future work for the parent chat, and send_message "
                "can post to the user's other chats and start replies there."
            ),
        )
        ENABLE_TODO_TOOLS: bool = Field(
            default=True,
            description=(
                "Enable the to-do checklist tool (write_todos). In pre-0.6.18 versions ENABLE_TASK_TOOLS "
                "controlled this checklist, so if you had turned it off, turn this off."
            ),
        )
        ENABLE_FOLDER_TASK_TOOLS: bool = Field(
            default=True,
            description="Enable folder task tools (search_tasks, manage_task).",
        )
        ENABLE_AUTOMATION_TOOLS: bool = Field(
            default=True,
            description="Enable automation tools (create/update/list/toggle/delete automations).",
        )
        ENABLE_CALENDAR_TOOLS: bool = Field(
            default=True,
            description="Enable calendar tools (search/create/update/delete calendar events).",
        )
        ENABLE_NOTIFICATION_TOOLS: bool = Field(
            default=True,
            description=(
                "Enable Core notification tools (notify), which send messages to the user's configured "
                "notification target."
            ),
        )
        MAX_PARALLEL_AGENTS: int = Field(
            default=5,
            description="Maximum number of sub-agents to run in parallel via run_parallel_sub_agents. To fully disable parallel execution, comment out the run_parallel_sub_agents method.",
        )
        ENABLE_CONTEXT_COMPACTION: bool = Field(
            default=True,
            description=(
                "Compact the sub-agent's internal context by summarizing older loop "
                "rounds once the estimated input tokens reach "
                "CONTEXT_COMPACTION_TOKEN_THRESHOLD. If you disable this, lower "
                "MAX_ITERATIONS accordingly - without compaction, long tool-heavy "
                "loops can exhaust the model context window. Compaction and "
                "LARGE_TOOL_RESULT_MODE work independently."
            ),
        )
        CONTEXT_COMPACTION_TOKEN_THRESHOLD: int = Field(
            default=80000,
            ge=1000,
            description=(
                "Estimated input-token threshold that triggers context compaction "
                "inside a sub-agent loop (same default as Open WebUI Core's "
                "CONTEXT_COMPACTION_TOKEN_THRESHOLD)."
            ),
        )
        COMPACTION_SUMMARY_MODEL: str = Field(
            default="",
            description=(
                "Model ID used for compaction summaries. Leave empty (recommended) to "
                "use the sub-agent's model, which helps preserve prompt caching where possible. "
                "Summary requests include tool definitions and tool-call history; "
                "the selected model must accept both."
            ),
        )
        LARGE_TOOL_RESULT_MODE: Literal["ref_exec", "truncate", "raw"] = Field(
            default="ref_exec",
            description=(
                "How oversized tool results are sent to the model. "
                "ref_exec (default): send a head/tail preview; the sub-agent can read omitted "
                "content during the same task. If the agent_ref_exec reader is unavailable for the "
                "initial request, raw mode is used for the entire task and an error is logged. "
                "truncate: send a head/tail preview without read-back. raw: send the full result. "
                "Independent of ENABLE_CONTEXT_COMPACTION."
            ),
        )
        LARGE_TOOL_RESULT_THRESHOLD_TOKENS: int = Field(
            default=10000,
            ge=1000,
            description=(
                "Tool results at or above this many tokens, or larger than 64 KiB, "
                "are handled by LARGE_TOOL_RESULT_MODE (ref_exec or truncate). raw "
                "ignores this setting."
            ),
        )
        STATUS_TRUNCATE_CHARS: int = Field(
            default=120,
            ge=0,
            description=(
                "Maximum length of each per-step status line (assistant text, tool calls, tool "
                "arguments, tool results); full-width characters count as 2. Open WebUI stores and "
                "renders every status in full, so long lines enlarge the database and slow down the "
                "expanded status history. Tool results sent to the sub-agent are not affected. "
                "0 = no limit."
            ),
        )
        ITERATION_NOTE_ROLE: Literal["user", "system"] = Field(
            default="user",
            description=(
                "Role used for the per-iteration meta note appended to each sub-agent request "
                "(e.g. '[Iteration 2/5]'). Default 'user' keeps the system message at the beginning "
                "of the conversation, preserving prompt caching and avoiding 'System message must be at "
                "the beginning' errors reported by some chat templates or inference APIs. "
                "Set to 'system' to restore the pre-0.5.2 behaviour (the meta note is appended as a "
                "standalone system message at the end of each request) — use this if the new default "
                "causes any regression with your model; note that it may re-trigger the system-position error."
            ),
        )
        DEBUG: bool = Field(
            default=False,
            description="Enable debug logging.",
        )
        pass

    class UserValves(BaseModel):
        SYSTEM_PROMPT: str = Field(
            default="""\
You are a sub-agent operating autonomously to complete a delegated task.

CRITICAL RULES:
1. You MUST complete the task fully without asking the user for confirmation or clarification.
2. Continue working autonomously until the task is 100% complete.
3. Use available tools proactively to gather information and perform actions.
4. If you encounter obstacles, try alternative approaches before giving up.
5. If your messages contain [Iteration N/M] notes, your tool call iterations are limited. Complete the task before reaching the limit.

RESPONSE REQUIREMENTS:
- Provide a comprehensive final answer to the main agent.
- Include evidence and reasoning that supports your conclusions.
- If the task cannot be completed, explain what was attempted, why it failed, and provide actionable next steps the main agent should take.""",
            description="System prompt for sub-agent tasks.",
        )
        APPROVE_AGENT_TOOL_CALLS_ONCE: bool = Field(
            default=False,
            description=(
                "Let approving this tool's call also approve the tool calls its sub-agents make. "
                "Off: each of their tool calls follows the chat's tool permissions, "
                "so Ask asks about each call they make directly and Auto checks each. "
                "On: once this tool's call is approved, or passes the Auto check without asking, its sub-agents run their tool calls without asking; "
                "the next call of this tool and the chat's other tool calls are still checked. "
                "Stays on for your later chats until you turn it off."
            ),
        )
        pass

    def __init__(self):
        self.valves = self.Valves()

    async def run_sub_agent(
        self,
        description: str,
        prompt: str,
        __user__: Optional[dict] = None,
        __request__: Optional[Request] = None,
        __model__: Optional[dict] = None,
        __metadata__: Optional[dict] = None,
        __id__: Optional[str] = None,
        __event_emitter__: Optional[Callable[[dict], Any]] = None,
        __event_call__: Optional[Callable[[dict], Any]] = None,
        __chat_id__: Optional[str] = None,
        __message_id__: Optional[str] = None,
        __oauth_token__: Optional[dict] = None,
        __messages__: Optional[list] = None,
    ) -> str:
        """
        Delegate a task to a sub-agent for autonomous completion.

        MANDATORY: If a task requires 3+ steps of investigation or complex analysis,
        you MUST NOT perform it yourself. Delegate to this tool immediately.
        Only handle simple 1-2 tool call tasks yourself. When in doubt, delegate.

        The sub-agent runs in a fresh context with NO access to the current
        conversation history — include all necessary context in the prompt.
        It has the same tools and executes them in a loop until completion,
        returning only the final result to keep the main conversation clean.

        :param description: Brief task summary shown to the user as status text, and it should be written in the user's language.
        :param prompt: Detailed instructions for the sub-agent; this can be written in any language that best suits the task.
        :return: Sub-agent's final response after task completion
        """
        __event_emitter__ = order_file_events(__event_emitter__, __metadata__, __request__)
        if __request__ is None:
            return json.dumps(
                {"error": "Request context not available. Cannot run sub-agent."}
            )

        if __user__ is None:
            return json.dumps(
                {"error": "User context not available. Cannot run sub-agent."}
            )

        # Import here to avoid issues when not running in Open WebUI
        from open_webui.models.users import UserModel

        user = UserModel(**__user__)

        # Get user valves
        raw_user_valves = (__user__ or {}).get("valves", {})
        user_valves = coerce_user_valves(raw_user_valves, self.UserValves)

        # Extract skills from parent conversation messages.
        # __messages__ is injected via get_tools/get_updated_tool_function.
        skill_manifest = extract_skill_manifest(__messages__)
        user_skill_tags = extract_user_skill_tags(__messages__)

        # Determine model ID
        # Priority: DEFAULT_MODEL (valve) > current model, as Core's delegate_task takes it
        # (the model this response is sent to, then the chat's model) > task model (__model__)
        model_id = self.valves.DEFAULT_MODEL
        if not model_id and __metadata__:
            model_id = __metadata__.get("model_id") or (__metadata__.get("model") or {}).get("id", "")
        if not model_id and __model__:
            model_id = __model__.get("id", "")

        if not model_id:
            return json.dumps(
                {
                    "error": "No model ID available. Set DEFAULT_MODEL in Valves if the issue persists."
                }
            )

        common_extra_params = {
            "__user__": __user__,
            "__event_emitter__": __event_emitter__,
            "__event_call__": follow_core_session(__event_call__, __metadata__),
            "__request__": __request__,
            "__metadata__": isolate_chat_context(reply_citation_metadata(__metadata__)),
            "__chat_id__": __chat_id__,
            "__message_id__": __message_id__,
            "__oauth_token__": __oauth_token__,
            "__files__": (__metadata__ or {}).get("files") or [],
            "__skill_ids__": extract_skill_ids(__messages__),
            APPROVE_ONCE_PARAM: user_valves.APPROVE_AGENT_TOOL_CALLS_ONCE,
        }

        mcp_clients = {}
        try:
            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"Starting sub-agent: {description}",
                            "done": False,
                        },
                    }
                )

            try:
                filter_pipeline = await resolve_model_filter_pipeline(
                    self.valves.APPLY_INLET_FILTERS,
                    __request__,
                    model_id,
                    common_extra_params["__metadata__"].get("filter_ids", []),
                    user,
                    task_route_messages(prompt),
                )
            except Exception as e:
                log.exception(f"Error resolving the sub-agent model: {e}")
                if __event_emitter__:
                    await __event_emitter__(
                        {"type": "status", "data": {"description": f"Sub-agent error: {e}", "done": True}}
                    )
                return json.dumps({"error": f"Could not use model {model_id}: {e}"}, ensure_ascii=False)
            resolved_model = filter_pipeline["model"]
            common_extra_params["__model__"] = resolved_model
            common_extra_params["__metadata__"]["model_id"] = filter_pipeline["model_id"]
            tools_dict, mcp_clients = await load_sub_agent_tools(
                request=__request__,
                user=user,
                valves=self.valves,
                metadata=common_extra_params["__metadata__"],
                model=resolved_model,
                extra_params=common_extra_params,
                self_tool_id=__id__,
            )

            parent_skills: list[str] = []
            if self.valves.ENABLE_SKILLS_TOOLS:
                if user_skill_tags:
                    parent_skills.extend(user_skill_tags)
                if skill_manifest:
                    parent_skills.append(skill_manifest)
            system_content = merge_prompt_sections(user_valves.SYSTEM_PROMPT)

            messages = [
                {"role": "system", "content": system_content},
                {"role": "user", "content": prompt},
            ]

            if __event_emitter__:
                tool_count = len(tools_dict)
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"Sub-agent started with {tool_count} tools available",
                            "done": False,
                        },
                    }
                )

            # Run the sub-agent loop
            try:
                result = await run_sub_agent_loop(
                    request=__request__,
                    user=user,
                    model_id=model_id,
                    messages=messages,
                    tools_dict=tools_dict,
                    max_iterations=self.valves.MAX_ITERATIONS,
                    event_emitter=__event_emitter__,
                    extra_params=common_extra_params,
                    filter_pipeline=filter_pipeline,
                    skills=parent_skills,
                    iteration_note_role=self.valves.ITERATION_NOTE_ROLE,
                    compaction=LoopCompactionOptions(
                        enabled=self.valves.ENABLE_CONTEXT_COMPACTION,
                        threshold_tokens=self.valves.CONTEXT_COMPACTION_TOKEN_THRESHOLD,
                        summary_model=self.valves.COMPACTION_SUMMARY_MODEL,
                    ),
                    large_results=LargeToolResultOptions(
                        mode=self.valves.LARGE_TOOL_RESULT_MODE,
                        threshold_tokens=self.valves.LARGE_TOOL_RESULT_THRESHOLD_TOKENS,
                    ),
                    status_truncate_chars=self.valves.STATUS_TRUNCATE_CHARS,
                )
            except Exception as e:
                log.exception(f"Error in sub-agent execution: {e}")
                result = f"Sub-agent error: {e}"

            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"Sub-agent completed: {description}",
                            "done": True,
                        },
                    }
                )

            return json.dumps(
                {
                    "note": "The user does NOT see this result directly - only you (the main agent) can see it.",
                    "result": result,
                },
                ensure_ascii=False,
            )
        except asyncio.CancelledError:
            await _emit_sub_agent_cancellation(
                __event_emitter__, f"Sub-agent cancelled: {description}"
            )
            raise
        finally:
            await cleanup_mcp_clients(mcp_clients)

    async def run_parallel_sub_agents(
        self,
        tasks: list[SubAgentTaskItem],
        __user__: Optional[dict] = None,
        __request__: Optional[Request] = None,
        __model__: Optional[dict] = None,
        __metadata__: Optional[dict] = None,
        __id__: Optional[str] = None,
        __event_emitter__: Optional[Callable[[dict], Any]] = None,
        __event_call__: Optional[Callable[[dict], Any]] = None,
        __chat_id__: Optional[str] = None,
        __message_id__: Optional[str] = None,
        __oauth_token__: Optional[dict] = None,
        __messages__: Optional[list] = None,
    ) -> str:
        """
        Run multiple independent sub-agent tasks in parallel (concurrently).

        Use this instead of calling run_sub_agent multiple times when you have
        2 or more tasks that do NOT depend on each other's results.
        All tasks share the same model and tools but each runs in a fresh
        context with NO access to the conversation history, so include all
        necessary context in each prompt. They execute simultaneously and
        finish much faster than sequential calls.
        Craft each prompt as you would for run_sub_agent (role, context,
        specific instructions, expected output format, etc.).

        Example: [
            {"description": "Research topic A", "prompt": "You are a research specialist. ..."},
            {"description": "Analyze data B", "prompt": "You are a data analyst. ..."}
        ]

        :param tasks: List of task objects using the SubAgentTaskItem schema.
        :return: JSON with "results" array in the same order as tasks.
                 Each element has "description" and either "result" or "error".
        """
        __event_emitter__ = order_file_events(__event_emitter__, __metadata__, __request__)
        if __request__ is None:
            return json.dumps(
                {"error": "Request context not available. Cannot run sub-agents."},
                ensure_ascii=False,
            )

        if __user__ is None:
            return json.dumps(
                {"error": "User context not available. Cannot run sub-agents."},
                ensure_ascii=False,
            )

        if isinstance(tasks, list) and len(tasks) > self.valves.MAX_PARALLEL_AGENTS:
            return json.dumps(
                {
                    "error": f"tasks count ({len(tasks)}) exceeds MAX_PARALLEL_AGENTS ({self.valves.MAX_PARALLEL_AGENTS})",
                    "max_parallel_agents": self.valves.MAX_PARALLEL_AGENTS,
                },
                ensure_ascii=False,
            )

        validated_tasks, tasks_error = normalize_parallel_sub_agent_tasks(tasks)
        if tasks_error is not None:
            return tasks_error

        if not validated_tasks:
            return json.dumps({"error": "tasks array is empty"}, ensure_ascii=False)

        # Import here to avoid issues when not running in Open WebUI
        from open_webui.models.users import UserModel

        user = UserModel(**__user__)

        # Get user valves
        raw_user_valves = (__user__ or {}).get("valves", {})
        user_valves = coerce_user_valves(raw_user_valves, self.UserValves)

        # Extract skills from parent conversation (same as run_sub_agent)
        skill_manifest = extract_skill_manifest(__messages__)
        user_skill_tags = extract_user_skill_tags(__messages__)

        # Determine model ID
        # Priority: DEFAULT_MODEL (valve) > current model, as Core's delegate_task takes it
        # (the model this response is sent to, then the chat's model) > task model (__model__)
        model_id = self.valves.DEFAULT_MODEL
        if not model_id and __metadata__:
            model_id = __metadata__.get("model_id") or (__metadata__.get("model") or {}).get("id", "")
        if not model_id and __model__:
            model_id = __model__.get("id", "")

        if not model_id:
            return json.dumps(
                {
                    "error": "No model ID available. Set DEFAULT_MODEL in Valves if the issue persists."
                },
                ensure_ascii=False,
            )

        # NOTE: __chat_id__ / __message_id__ are intentionally shared across
        # all parallel tasks.  They reference the *parent* conversation message
        # that triggered this tool call; sub-agents build their own internal
        # message history.  Creating fake per-task IDs would be incorrect
        # because no such messages exist in the DB.
        common_extra_params = {
            "__user__": __user__,
            "__event_emitter__": __event_emitter__,
            "__event_call__": follow_core_session(__event_call__, __metadata__),
            "__request__": __request__,
            "__metadata__": reply_citation_metadata(__metadata__),
            "__chat_id__": __chat_id__,
            "__message_id__": __message_id__,
            "__oauth_token__": __oauth_token__,
            "__files__": (__metadata__ or {}).get("files") or [],
            "__skill_ids__": extract_skill_ids(__messages__),
            APPROVE_ONCE_PARAM: user_valves.APPROVE_AGENT_TOOL_CALLS_ONCE,
        }

        task_mapping = ", ".join(
            f"[{i + 1}] {task['description']}" for i, task in enumerate(validated_tasks)
        )
        # Share tools and loaded context per effective model while each task
        # keeps its own Arena selection and filter pipeline.
        tools_cache: dict[str, tuple[dict, dict]] = {}
        all_mcp_clients: list[dict] = []

        async def ensure_tools(filter_pipeline: dict):
            effective_model_id = filter_pipeline["model_id"]
            cached = tools_cache.get(effective_model_id)
            if cached is not None:
                return cached
            loader_extra_params = {
                **common_extra_params,
                "__model__": filter_pipeline["model"],
                "__metadata__": {
                    **common_extra_params["__metadata__"],
                    "model_id": effective_model_id,
                },
            }
            tools_dict, mcp_clients = await load_sub_agent_tools(
                request=__request__,
                user=user,
                valves=self.valves,
                metadata=loader_extra_params["__metadata__"],
                model=filter_pipeline["model"],
                extra_params=loader_extra_params,
                self_tool_id=__id__,
            )
            if mcp_clients:
                all_mcp_clients.append(mcp_clients)
            cached = (tools_dict, loader_extra_params)
            tools_cache[effective_model_id] = cached
            return cached

        try:
            # MCP sessions must be opened and closed by this same parent task.
            prepared_tasks = []
            for _task in validated_tasks:
                try:
                    filter_pipeline = await resolve_model_filter_pipeline(
                        self.valves.APPLY_INLET_FILTERS,
                        __request__,
                        model_id,
                        common_extra_params["__metadata__"].get("filter_ids", []),
                        user,
                        task_route_messages(_task["prompt"]),
                    )
                    prepared_tasks.append((filter_pipeline, await ensure_tools(filter_pipeline)))
                except Exception as e:
                    prepared_tasks.append(e)

            parent_skills: list[str] = []
            if self.valves.ENABLE_SKILLS_TOOLS:
                if user_skill_tags:
                    parent_skills.extend(user_skill_tags)
                if skill_manifest:
                    parent_skills.append(skill_manifest)
            parallel_system_content = merge_prompt_sections(user_valves.SYSTEM_PROMPT)
            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"Running {len(validated_tasks)} sub-agents: {task_mapping}",
                            "done": False,
                        },
                    }
                )

            async def run_single_task(task_index: int, task: dict) -> dict:
                task_description = task["description"]
                task_prompt = task["prompt"]

                async def indexed_event_emitter(event: dict):
                    if not __event_emitter__:
                        return

                    if (
                        isinstance(event, dict)
                        and event.get("type") == "status"
                        and isinstance(event.get("data"), dict)
                    ):
                        prefixed_data = dict(event["data"])
                        original_description = prefixed_data.get("description", "")
                        if original_description:
                            prefixed_data["description"] = (
                                f"[{task_index}] {original_description}"
                            )
                        await __event_emitter__({"type": "status", "data": prefixed_data})
                        return

                    await __event_emitter__(event)

                try:
                    prepared = prepared_tasks[task_index - 1]
                    if isinstance(prepared, Exception):
                        raise prepared
                    filter_pipeline, (tools_dict, loaded_extra_params) = prepared
                    extra_params = {
                        **loaded_extra_params,
                        "__model__": filter_pipeline["model"],
                        "__metadata__": isolate_chat_context(
                            loaded_extra_params["__metadata__"]
                        ),
                        "__event_emitter__": indexed_event_emitter
                        if __event_emitter__
                        else None,
                    }

                    result = await run_sub_agent_loop(
                        request=__request__,
                        user=user,
                        model_id=model_id,
                        messages=[
                            {"role": "system", "content": parallel_system_content},
                            {"role": "user", "content": task_prompt},
                        ],
                        tools_dict=tools_dict,
                        max_iterations=self.valves.MAX_ITERATIONS,
                        event_emitter=indexed_event_emitter if __event_emitter__ else None,
                        extra_params=extra_params,
                        filter_pipeline=filter_pipeline,
                        skills=parent_skills,
                        iteration_note_role=self.valves.ITERATION_NOTE_ROLE,
                        compaction=LoopCompactionOptions(
                            enabled=self.valves.ENABLE_CONTEXT_COMPACTION,
                            threshold_tokens=self.valves.CONTEXT_COMPACTION_TOKEN_THRESHOLD,
                            summary_model=self.valves.COMPACTION_SUMMARY_MODEL,
                        ),
                        large_results=LargeToolResultOptions(
                            mode=self.valves.LARGE_TOOL_RESULT_MODE,
                            threshold_tokens=self.valves.LARGE_TOOL_RESULT_THRESHOLD_TOKENS,
                        ),
                        status_truncate_chars=self.valves.STATUS_TRUNCATE_CHARS,
                    )
                    return {"description": task_description, "result": result}
                except Exception as e:
                    log.exception(
                        f"Error in parallel sub-agent [{task_index}] {task_description}: {e}"
                    )
                    error_msg = str(e) or type(e).__name__
                    return {"description": task_description, "error": error_msg}

            task_coroutines = [
                run_single_task(i + 1, task) for i, task in enumerate(validated_tasks)
            ]
            gathered_results = await asyncio.gather(
                *task_coroutines, return_exceptions=True
            )

            processed_results = []
            for i, result in enumerate(gathered_results):
                if isinstance(result, BaseException):
                    processed_results.append(
                        {
                            "description": validated_tasks[i]["description"],
                            "error": str(result) or type(result).__name__,
                        }
                    )
                else:
                    processed_results.append(result)

            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"Sub-agents completed: {task_mapping}",
                            "done": True,
                        },
                    }
                )

            return json.dumps(
                {
                    "note": "The user does NOT see this result directly - only you (the main agent) can see it.",
                    "results": processed_results,
                },
                ensure_ascii=False,
            )
        except asyncio.CancelledError:
            await _emit_sub_agent_cancellation(
                __event_emitter__, f"Parallel sub-agent run cancelled: {task_mapping}"
            )
            raise
        finally:
            await cleanup_mcp_clients(*all_mcp_clients)
