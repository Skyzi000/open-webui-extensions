"""
title: Multi Model Council
description: Run a multi-model council decision with majority vote. Each council member operates independently, can use tools (web search, knowledge bases, etc.) for analysis, and returns their vote with reasoning.
author: https://github.com/skyzi000
version: 0.1.39
license: MIT
required_open_webui_version: 0.7.0

Requirements:
- Must run in the Open WebUI server process: it does not load with the Tool Sandbox on
  (Admin Settings > Features > Tool Sandbox)
"""

# === GENERATED FILE - DO NOT EDIT ===
# Source: src/owui_ext/tools/multi_model_council.py
# Regenerate with: uv run python scripts/build_release.py --target multi_model_council
# Future imports: (none)
# See release.toml for target definitions.

import copy
import json
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple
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

# --- inlined from src/owui_ext/shared/event_emitter.py (owui_ext.shared.event_emitter) ---
from typing import Any, Callable, Optional
class EventEmitter:
    def __init__(self, event_emitter: Optional[Callable[[dict], Any]]):
        self.event_emitter = event_emitter

    async def emit(
        self,
        description: str,
        status: str,
        done: bool,
    ) -> None:
        if self.event_emitter:
            await self.event_emitter(
                {
                    "type": "status",
                    "data": {
                        "status": status,
                        "description": description,
                        "done": done,
                    },
                }
            )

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

# --- inlined from src/owui_ext/shared/models.py (owui_ext.shared.models) ---
import re
from typing import Any
from fastapi import Request
async def _models_maybe_await(value: Any) -> Any:
    if hasattr(value, "__await__"):
        return await value
    return value


async def check_resolved_model_access(request: Request, requested_id: str, model: dict, user: Any) -> None:
    """Apply Core's access checks to a member's resolved route."""
    from open_webui.env import BYPASS_MODEL_ACCESS_CONTROL, VERSION

    if user.role != "user" or BYPASS_MODEL_ACCESS_CONTROL:
        return
    if getattr(request.state, "direct", False) and model is getattr(request.state, "model", None):
        return
    requested = request.app.state.MODELS.get(requested_id) or {}

    from open_webui.utils.models import check_model_access

    if requested.get("owned_by") == "arena":
        await _models_maybe_await(check_model_access(user, requested))
        if model.get("id") == requested_id:
            return
        release = re.match(r"v?(\d+)\.(\d+)\.(\d+)", VERSION)
        if release is None:
            raise ValueError(f"Cannot determine Arena access rules for Core version {VERSION!r}")
        if tuple(map(int, release.groups())) < (0, 8, 11):
            return

    await _models_maybe_await(check_model_access(user, model))


async def _visible_shared_models(request: Request, user: Any) -> tuple[list[dict], set[str]]:
    from open_webui.utils.models import get_all_models, get_filtered_models

    all_models = await get_all_models(request, refresh=False, user=user)

    filtered = []
    for model in all_models:
        if "pipeline" in model and model["pipeline"].get("type") == "filter":
            continue
        filtered.append(model)

    models = await _models_maybe_await(get_filtered_models(filtered, user))
    return models, {model["id"] for model in all_models}


async def _include_tether_models(models: list[dict], shared: set[str], user: Any) -> list[dict]:
    try:
        from open_webui.routers.openai import get_tether_models
    except ImportError:
        return models
    # A shared model wins its id even where this user may not open it, as Core resolves that id to the shared model.
    return [*models, *(model for model in (await get_tether_models(user)).values() if model["id"] not in shared)]


async def get_available_models(request: Request, user: Any) -> list[dict]:
    """Return the models visible to *user* without its filter pipelines, the user's Tether models last."""
    models, shared = await _visible_shared_models(request, user)
    return await _include_tether_models(models, shared, user)


async def validate_model_ids(request: Request, user: Any, model_ids: list[str]) -> tuple[list[str], set[str]]:
    """Resolve requested model IDs, listing all alternatives only if an ID is unavailable."""
    models, shared = await _visible_shared_models(request, user)
    available_ids = set(extract_model_ids(models))
    unknown_ids = [model_id for model_id in model_ids if model_id not in available_ids]
    if not unknown_ids:
        return unknown_ids, available_ids

    try:
        from open_webui.routers.openai import get_tether_model
    except ImportError:
        return unknown_ids, available_ids
    for model_id in dict.fromkeys(unknown_ids):
        if model_id not in shared and await get_tether_model(request, user, model_id):
            available_ids.add(model_id)
    unknown_ids = [model_id for model_id in unknown_ids if model_id not in available_ids]
    if unknown_ids:
        available_ids = set(extract_model_ids(await _include_tether_models(models, shared, user)))
    return unknown_ids, available_ids


def extract_model_ids(models: list[dict]) -> list[str]:
    """Extract unique non-empty string IDs from *models* in source order."""
    ids: list[str] = []
    seen: set[str] = set()
    for model in models:
        model_id = model.get("id")
        if not isinstance(model_id, str):
            continue
        model_id = model_id.strip()
        if model_id and model_id not in seen:
            seen.add(model_id)
            ids.append(model_id)
    return ids

# --- inlined from src/owui_ext/shared/parsing.py (owui_ext.shared.parsing) ---
import json
from typing import Optional
def safe_json_loads(text: str) -> Optional[dict]:
    """Parse JSON, falling back to the largest ``{...}`` substring on failure.

    LLM responses often surround the JSON object with prose ("Here's the
    answer: {..}"). The fallback grabs the slice between the first ``{`` and
    the last ``}`` and retries; if that also fails we give up.
    """
    if not text:
        return None
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        candidate = text[start : end + 1]
        try:
            return json.loads(candidate)
        except Exception:
            return None
    return None


def normalize_text(value: Optional[str]) -> str:
    if not value:
        return ""
    return str(value).strip()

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

# --- inlined from src/owui_ext/shared/async_utils.py (owui_ext.shared.async_utils) ---
async def maybe_await(value):
    if hasattr(value, "__await__"):
        return await value
    return value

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

# --- inlined from src/owui_ext/shared/voting.py (owui_ext.shared.voting) ---
from typing import List
def compute_vote_tally(votes: List[str]) -> dict:
    tally = {"A": 0, "B": 0, "abstain": 0}
    for vote in votes:
        if vote in tally:
            tally[vote] += 1
    return tally


def decide_majority(tally: dict) -> str:
    if tally.get("A", 0) > tally.get("B", 0):
        return "A"
    if tally.get("B", 0) > tally.get("A", 0):
        return "B"
    if tally.get("A", 0) == tally.get("B", 0) and tally.get("A", 0) > 0:
        return "tie"
    return "no_decision"

log = logging.getLogger(__name__)


# ============================================================================
# Helper functions (outside class - AI cannot invoke these)
# ============================================================================


def parse_model_ids(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw_items = value.split(",")
    elif isinstance(value, list):
        raw_items = value
    else:
        raw_items = [value]

    seen = set()
    result: List[str] = []
    for item in raw_items:
        if item is None:
            continue
        text = normalize_text(item)
        if not text:
            continue
        if text not in seen:
            seen.add(text)
            result.append(text)
    return result


def build_council_system_prompt(base_prompt: str, include_sources: bool) -> str:
    sources_note = (
        "Include all sources from your research in the sources array."
        if include_sources
        else "If you did not use external sources, leave sources as an empty array."
    )

    council_prompt = (
        "You are an independent council member evaluating a decision proposal.\n\n"
        "CRITICAL RULES:\n"
        "1. Operate independently and do NOT assume other members' opinions.\n"
        "2. Use available tools proactively if they help your analysis.\n"
        "3. Return ONLY a JSON object as your final response.\n"
        "4. You have limited tool call iterations. Use them wisely.\n\n"
        "FINAL RESPONSE FORMAT (JSON only):\n"
        "- vote: 'A', 'B', or 'abstain'\n"
        "- reasoning: detailed explanation for your vote\n"
        "- benefits: array of short bullet phrases for the chosen option\n"
        "- risks: array of short bullet phrases for the chosen option\n"
        "- sources: array of {title, url} objects\n\n"
        f"{sources_note}"
    )

    base_prompt = normalize_text(base_prompt)
    if base_prompt:
        return f"{base_prompt}\n\n{council_prompt}"
    return council_prompt


def build_council_user_prompt(
    proposition: str,
    prerequisites: str,
    option_a: str,
    option_b: str,
) -> str:
    return (
        "Decision Context:\n"
        f"- Proposition: {proposition}\n"
        f"- Prerequisites: {prerequisites or 'None'}\n"
        f"- Option A: {option_a}\n"
        f"- Option B: {option_b}\n\n"
        "Instructions:\n"
        "1. Analyze the proposition and compare Option A vs Option B.\n"
        "2. If the decision is unclear or information is insufficient, abstain.\n"
        "3. Provide your final JSON response."
    )


def normalize_member_result(parsed: Optional[dict], fallback_reason: str) -> dict:
    if not isinstance(parsed, dict):
        return {
            "vote": "abstain",
            "reasoning": fallback_reason,
            "benefits": [],
            "risks": [],
            "sources": [],
        }

    vote_raw = normalize_text(parsed.get("vote", "")).upper()
    if vote_raw not in {"A", "B", "ABSTAIN"}:
        vote_raw = "ABSTAIN"

    reasoning = normalize_text(parsed.get("reasoning")) or fallback_reason

    benefits = parsed.get("benefits", [])
    if not isinstance(benefits, list):
        benefits = []
    else:
        benefits = [normalize_text(item) for item in benefits if normalize_text(item)]

    risks = parsed.get("risks", [])
    if not isinstance(risks, list):
        risks = []
    else:
        risks = [normalize_text(item) for item in risks if normalize_text(item)]

    sources = parsed.get("sources", [])
    normalized_sources = []
    if isinstance(sources, list):
        for source in sources:
            if isinstance(source, dict):
                title = normalize_text(source.get("title"))
                url = normalize_text(source.get("url"))
                if title or url:
                    normalized_sources.append({"title": title, "url": url})

    return {
        "vote": "abstain" if vote_raw == "ABSTAIN" else vote_raw,
        "reasoning": reasoning,
        "benefits": benefits,
        "risks": risks,
        "sources": normalized_sources,
    }


async def run_agent_loop(
    request: Request,
    user: Any,
    model_id: str,
    messages: List[dict],
    tools_dict: dict,
    max_iterations: int,
    extra_params: dict,
    filter_pipeline: dict,
    agent_name: str,
    skills: list[str],
    status_truncate_chars: int,
    event_emitter: Optional[Callable] = None,
) -> str:
    generate_chat_completion = core_chat_completion(extra_params)

    agent_requests = AgentRequests(
        tools_dict or {}, extra_params, await model_custom_tools(request, filter_pipeline)
    )

    current_messages = await agent_requests.prepare(
        filter_pipeline,
        request,
        {
            "model": model_id,
            "messages": copy.deepcopy(list(messages)),
            "stream": False,
            "metadata": {
                "task": "multi_model_council",
                "filter_ids": extra_params.get("__metadata__", {}).get("filter_ids", []),
            },
        },
        skills,
    )
    tools_dict, extra_params = agent_requests.tools_dict, agent_requests.extra_params
    iteration = 0

    while iteration < max_iterations:
        iteration += 1

        if event_emitter:
            await event_emitter(
                {
                    "type": "status",
                    "data": {
                        "description": f"[{agent_name}] Step {iteration}/{max_iterations}: Thinking...",
                        "done": False,
                    },
                }
            )

        iteration_info = f"[Iteration {iteration}/{max_iterations}]"
        if iteration == max_iterations:
            iteration_info += " This is your FINAL tool call opportunity. Provide your final JSON response now."

        form_data = await agent_requests.next_form(
            filter_pipeline,
            copy.deepcopy(current_messages)
            + [{"role": "system", "content": iteration_info}],
        )

        try:
            response = await generate_chat_completion(
                request=agent_requests.chat_request,
                form_data=form_data,
                user=user,
                bypass_filter=True,
            )
        except Exception as exc:
            log.exception(f"Error in council agent completion: {exc}")
            raise RuntimeError(f"Error during council agent execution: {exc}") from exc

        error_msg = format_chat_completion_error(response)
        if error_msg is not None:
            raise RuntimeError(error_msg)

        if isinstance(response, dict):
            choices = response.get("choices", [])
            if not isinstance(choices, list) or not choices:
                raise RuntimeError("No response from model")

            first_choice = choices[0]
            if not isinstance(first_choice, dict):
                raise RuntimeError("Unexpected response format")

            message = first_choice.get("message", {})
            if not isinstance(message, dict):
                message = {}

            content, tool_calls = take_tool_calls(
                {**first_choice, "message": message}, form_data, agent_requests.tool_state
            )
            if not isinstance(tool_calls, list):
                tool_calls = []

            # Emit status with LLM response content
            if event_emitter and content:
                await event_emitter(
                    {
                        "type": "status",
                        "data": {
                            "description": truncate_status(
                                f"[{agent_name}] Step {iteration}: {content.replace(chr(10), ' ')}",
                                status_truncate_chars,
                            ),
                            "done": False,
                        },
                    }
                )

            if not tool_calls:
                if event_emitter:
                    await event_emitter(
                        {
                            "type": "status",
                            "data": {
                                "description": f"[{agent_name}] Analysis complete.",
                                "done": False,
                            },
                        }
                    )
                return content or ""

            # Emit status with tool calls summary
            if event_emitter:
                tool_names = [tc.get("function", {}).get("name", "unknown") for tc in tool_calls]
                await event_emitter(
                    {
                        "type": "status",
                        "data": {
                            "description": truncate_status(
                                f"[{agent_name}] Step {iteration}: Calling {', '.join(tool_names)}",
                                status_truncate_chars,
                            ),
                            "done": False,
                        },
                    }
                )

            current_messages.append(assistant_turn(message, content, tool_calls, extra_params))

            tool_images = []
            for tool_call in tool_calls:
                tool_name = tool_call.get("function", {}).get("name", "unknown")
                tool_args_raw = tool_call.get("function", {}).get("arguments", "{}")

                if event_emitter:
                    tool_args_display = (
                        str(tool_args_raw).replace(chr(10), " ")
                        if tool_args_raw
                        else "{}"
                    )
                    await event_emitter(
                        {
                            "type": "status",
                            "data": {
                                "description": truncate_status(
                                    f"[{agent_name}] Executing {tool_name}({tool_args_display})",
                                    status_truncate_chars,
                                ),
                                "done": False,
                            },
                        }
                    )

                result = await execute_tool_call(
                    tool_call,
                    tools_dict,
                    {
                        **extra_params,
                        "__messages__": current_messages,
                    },
                    event_emitter=event_emitter,
                    state=agent_requests.tool_state,
                )

                # Emit status with tool result preview
                tool_images.extend(result.get("images", []))
                if event_emitter:
                    result_text = (result["content"] or "(empty)").replace(chr(10), " ")
                    await event_emitter(
                        {
                            "type": "status",
                            "data": {
                                "description": truncate_status(
                                    f"[{agent_name}] {tool_name} returned: {result_text}",
                                    status_truncate_chars,
                                ),
                                "done": False,
                            },
                        }
                    )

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

    if event_emitter:
        await event_emitter(
            {
                "type": "status",
                "data": {
                    "description": (
                        f"[{agent_name}] Tool use stopped, finalizing..."
                        if agent_requests.tool_state.stop_reason
                        else f"[{agent_name}] Max iterations ({max_iterations}) reached, finalizing..."
                    ),
                    "done": False,
                },
            }
        )

    form_data = await agent_requests.final_form(
        filter_pipeline,
        copy.deepcopy(current_messages),
        final_answer_instruction(
            agent_requests.tool_state,
            "Maximum tool iterations reached. Provide your final answer based on gathered information.",
        ),
    )

    try:
        response = await generate_chat_completion(
            request=agent_requests.chat_request,
            form_data=form_data,
            user=user,
            bypass_filter=True,
        )
    except Exception as exc:
        log.exception(f"Error getting final council agent response: {exc}")
        raise RuntimeError(f"Error during council agent execution: {exc}") from exc
    error_msg = format_chat_completion_error(response)
    if error_msg is not None:
        raise RuntimeError(error_msg)
    if isinstance(response, dict):
        choices = response.get("choices", [])
        if isinstance(choices, list) and choices:
            first_choice = choices[0]
            if isinstance(first_choice, dict):
                message = first_choice.get("message", {})
                if isinstance(message, dict):
                    return message.get("content", "")

    if agent_requests.tool_state.stop_reason:
        return "Council agent stopped using tools without providing a final response."
    return "Council agent reached maximum iterations without providing a final response."


# ============================================================================
# Tools class
# ============================================================================


class Tools:
    """Multi-model council tool."""

    class Valves(BaseModel):
        DEFAULT_MODELS: str = Field(
            default="",
            description="Comma-separated default model IDs. If empty, models must be provided in the call.",
        )
        MAX_ITERATIONS: int = Field(
            default=6,
            description="Maximum tool-call iterations per council member.",
        )
        AVAILABLE_TOOL_IDS: str = Field(
            default="",
            description=(
                "[Advanced] Comma-separated list of regular tool IDs available to council members. "
                "Leave empty (recommended) to use regular tools enabled in the chat UI. "
                "This controls regular tools only; builtin tools are controlled by the ENABLE_*_TOOLS "
                "toggles below, terminal tools by ENABLE_TERMINAL_TOOLS, and direct/OpenAPI tool "
                "servers by the current chat metadata."
            ),
        )
        EXCLUDED_TOOL_IDS: str = Field(
            default="",
            description=(
                "Comma-separated list of regular tool IDs to exclude from council members. "
                "This controls regular tools only; to disable builtin tools, use the ENABLE_*_TOOLS toggles."
            ),
        )
        APPLY_INLET_FILTERS: bool = Field(
            default=True,
            description="Apply inlet and request filters (e.g., user_info_injector) to council member model requests.",
        )

        # Builtin tool category toggles
        ENABLE_TIME_TOOLS: bool = Field(
            default=True,
            description="Enable time utilities (get_current_timestamp).",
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
            description=(
                "Pass the parent conversation's skills to council members and "
                "allow the skill reading tools (view_skill, read_skill_file, "
                "grep_skill_files). Each member gets the parent's <skill> blocks "
                "and <available_skills> list; when the parent's "
                "model has skill tools and so got only the list, a member whose "
                "model has skill tools gets the list and the skills the chat "
                "activated as tool results instead, as Open WebUI gives them to a "
                "delegated task. A member whose model has no skill "
                "tools gets the chat's skills inlined the way Open WebUI does for "
                "such a model instead. When off, members get no skills or "
                "skill tools."
            ),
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
                "Enable the to-do checklist tool (write_todos). In pre-0.1.38 versions ENABLE_TASK_TOOLS "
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
        STATUS_TRUNCATE_CHARS: int = Field(
            default=120,
            ge=0,
            description=(
                "Maximum length of each agent status line (assistant text, tool calls, tool "
                "arguments, tool results); full-width characters count as 2. Open WebUI stores and "
                "renders every status in full, so long lines enlarge the database and slow down the "
                "expanded status history. Tool results sent to agents are not affected. 0 = no limit."
            ),
        )
        DEBUG: bool = Field(
            default=False,
            description="Enable debug logging and raw outputs.",
        )
        pass

    class UserValves(BaseModel):
        SYSTEM_PROMPT: str = Field(
            default="""\
You are a council member tasked with making an independent decision.

CRITICAL RULES:
1. You MUST decide independently without relying on other members.
2. Use tools when they can improve decision quality.
3. Respond ONLY with the required JSON format.
4. Keep your reasoning grounded and concise.""",
            description="Base system prompt for council members.",
        )
        INCLUDE_SOURCES: bool = Field(
            default=True,
            description="Include sources in member outputs when web research is used.",
        )
        APPROVE_AGENT_TOOL_CALLS_ONCE: bool = Field(
            default=False,
            description=(
                "Let approving this tool's call also approve the tool calls its council members make. "
                "Off: each of their tool calls follows the chat's tool permissions, "
                "so Ask asks about each call they make directly and Auto checks each. "
                "On: once this tool's call is approved, or passes the Auto check without asking, its council members run their tool calls without asking; "
                "the next call of this tool and the chat's other tool calls are still checked. "
                "Stays on for your later chats until you turn it off."
            ),
        )
        pass

    def __init__(self):
        self.valves = self.Valves()

    async def list_models(
        self,
        query: str = "",
        __user__: Optional[dict] = None,
        __request__: Optional[Request] = None,
    ) -> str:
        """
        List model IDs available to the current user.

        :param query: Optional search string to filter models by ID or name; examples include "gpt", "claude", "gemini", and "ollama", and an empty string returns all available models.

        :return: JSON string: {"models": ["id1", "id2", ...]}
        """
        if __request__ is None:
            return json.dumps(
                {
                    "error": "Request context not available.",
                    "action": "Ensure __request__ is provided by Open WebUI.",
                },
                ensure_ascii=False,
            )

        if __user__ is None:
            return json.dumps(
                {
                    "error": "User context not available.",
                    "action": "Ensure __user__ is provided by Open WebUI.",
                },
                ensure_ascii=False,
            )

        from open_webui.models.users import UserModel

        user = UserModel(**__user__)

        try:
            models = await get_available_models(__request__, user)
            model_ids = extract_model_ids(models)

            query_text = normalize_text(query).lower()
            if query_text:
                filtered_ids = []
                for model in models:
                    model_id = normalize_text(model.get("id"))
                    model_name = normalize_text(model.get("name"))
                    if query_text in model_id.lower() or query_text in model_name.lower():
                        if model_id:
                            filtered_ids.append(model_id)
                model_ids = filtered_ids

            return json.dumps({"models": model_ids}, ensure_ascii=False)
        except Exception as exc:
            log.exception(f"Error listing models: {exc}")
            return json.dumps(
                {
                    "error": "Failed to list models.",
                    "detail": str(exc),
                    "action": "Retry or check server logs for details.",
                },
                ensure_ascii=False,
            )

    async def council_decide(
        self,
        proposition: str,
        option_a: str,
        option_b: str,
        prerequisites: Optional[str] = None,
        models: Optional[str] = None,
        __user__: Optional[dict] = None,
        __request__: Optional[Request] = None,
        __model__: Optional[dict] = None,
        __metadata__: Optional[dict] = None,
        __messages__: Optional[list] = None,
        __id__: Optional[str] = None,
        __event_emitter__: Callable[[dict], Any] = None,  # type: ignore
        __event_call__: Callable[[dict], Any] = None,  # type: ignore
        __chat_id__: Optional[str] = None,
        __message_id__: Optional[str] = None,
        __oauth_token__: Optional[dict] = None,
    ) -> str:
        """
        Run a multi-model council decision with majority vote.

        :param proposition: The decision question to analyze (required).
        :param option_a: First option to evaluate (required).
        :param option_b: Second option to evaluate (required).
        :param prerequisites: Optional constraints and assumptions.
        :param models: Optional model ID list as a comma-separated string; example: "gpt-5.2, claude-4-5-sonnet, gemini-2.5-pro", and if omitted or empty, DEFAULT_MODELS (Valves) is used.

        :return: JSON string with:
        - decision: "A" | "B" | "tie" | "no_decision"
        - vote_tally: {"A": n, "B": n, "abstain": n}
        - members: per-model outputs; a member that failed to run counts as an abstention and has an "error" naming the cause
        - error: With an action and the members, instead of the above, when every member failed
        """
        __event_emitter__ = order_file_events(__event_emitter__, __metadata__, __request__)
        emitter = EventEmitter(__event_emitter__)

        if __request__ is None:
            return json.dumps(
                {
                    "error": "Request context not available.",
                    "action": "Ensure __request__ is provided by Open WebUI.",
                },
                ensure_ascii=False,
            )

        if __user__ is None:
            return json.dumps(
                {
                    "error": "User context not available.",
                    "action": "Ensure __user__ is provided by Open WebUI.",
                },
                ensure_ascii=False,
            )

        from open_webui.models.users import UserModel
        user = UserModel(**__user__)
        request = __request__
        metadata = reply_citation_metadata(__metadata__)
        raw_user_valves = (__user__ or {}).get("valves", {})
        user_valves = coerce_user_valves(raw_user_valves, self.UserValves)
        resolved_terminal_id = ""
        resolved_direct_tool_servers: List[dict] = []

        include_sources = bool(user_valves.INCLUDE_SOURCES)

        # Normalize inputs
        prop = normalize_text(proposition)
        prereq = normalize_text(prerequisites)
        opt_a = normalize_text(option_a)
        opt_b = normalize_text(option_b)

        # Validate required fields
        missing = []
        if not prop:
            missing.append("proposition")
        if not opt_a:
            missing.append("option_a")
        if not opt_b:
            missing.append("option_b")
        if missing:
            return json.dumps(
                {
                    "error": "Missing required fields for council decision.",
                    "missing": missing,
                    "action": "Provide proposition, option_a, and option_b parameters.",
                },
                ensure_ascii=False,
            )

        # Resolve model IDs
        provided_models = parse_model_ids(models)
        default_models = parse_model_ids(self.valves.DEFAULT_MODELS)

        model_ids = provided_models or default_models
        if not model_ids:
            try:
                available_models = await get_available_models(__request__, user)
                available_ids = extract_model_ids(available_models)
            except Exception:
                available_ids = []

            return json.dumps(
                {
                    "error": "No model IDs provided.",
                    "action": "Provide two or more model IDs in models.",
                    "available_models": available_ids,
                },
                ensure_ascii=False,
            )

        if len(model_ids) < 2:
            try:
                available_models = await get_available_models(__request__, user)
                available_ids = extract_model_ids(available_models)
            except Exception:
                available_ids = []

            return json.dumps(
                {
                    "error": "At least two model IDs are required.",
                    "provided_models": model_ids,
                    "available_models": available_ids,
                    "action": "Provide two or more model IDs in models.",
                },
                ensure_ascii=False,
            )

        # Validate model IDs before execution
        try:
            unknown_ids, available_ids = await validate_model_ids(__request__, user, model_ids)
        except Exception as exc:
            log.exception(f"Error checking available models: {exc}")
            return json.dumps(
                {
                    "error": "Failed to validate model IDs.",
                    "detail": str(exc),
                    "action": "Retry or check server logs for details.",
                },
                ensure_ascii=False,
            )

        if unknown_ids:
            return json.dumps(
                {
                    "error": "Unknown model IDs.",
                    "unknown_models": unknown_ids,
                    "available_models": sorted(list(available_ids)),
                    "action": "Pick model IDs from available_models or call list_models().",
                },
                ensure_ascii=False,
            )

        if bool(getattr(self.valves, "ENABLE_TERMINAL_TOOLS", True)):
            resolved_terminal_id = await resolve_terminal_id_from_request_and_metadata(
                request=request,
                metadata=metadata,
                debug=bool(getattr(self.valves, "DEBUG", False)),
            )
            if resolved_terminal_id:
                metadata.update(machine_id=resolved_terminal_id, terminal_id=resolved_terminal_id)

        resolved_direct_tool_servers = await resolve_direct_tool_servers_from_request_and_metadata(
            request=request,
            metadata=metadata,
            debug=bool(getattr(self.valves, "DEBUG", False)),
        )
        if resolved_direct_tool_servers:
            metadata["tool_servers"] = resolved_direct_tool_servers

        extra_params = {
            "__user__": __user__,
            "__event_emitter__": __event_emitter__,
            "__event_call__": follow_core_session(__event_call__, __metadata__),
            "__request__": request,
            "__model__": __model__,
            "__metadata__": metadata,
            "__chat_id__": __chat_id__,
            "__message_id__": __message_id__,
            "__oauth_token__": __oauth_token__,
            "__files__": metadata.get("files") or [],
            "__skill_ids__": extract_skill_ids(__messages__),
            APPROVE_ONCE_PARAM: user_valves.APPROVE_AGENT_TOOL_CALLS_ONCE,
        }

        # Determine tool IDs (same flow as sub_agent, but MAGI-style execution)
        available_tool_ids = []
        if metadata.get("tool_ids"):
            available_tool_ids = list(metadata.get("tool_ids", []))

        if self.valves.AVAILABLE_TOOL_IDS.strip():
            tool_id_list = [
                tid.strip()
                for tid in self.valves.AVAILABLE_TOOL_IDS.split(",")
                if tid.strip()
            ]
        else:
            tool_id_list = available_tool_ids

        excluded_tool_ids = set()
        if self.valves.EXCLUDED_TOOL_IDS.strip():
            excluded_tool_ids = {
                tid.strip()
                for tid in self.valves.EXCLUDED_TOOL_IDS.split(",")
                if tid.strip()
            }

        if __id__:
            excluded_tool_ids.add(__id__)

        base_system_prompt = build_council_system_prompt(
            base_prompt=user_valves.SYSTEM_PROMPT,
            include_sources=include_sources,
        )
        user_prompt = build_council_user_prompt(prop, prereq, opt_a, opt_b)

        skills_enabled = bool(getattr(self.valves, "ENABLE_SKILLS_TOOLS", True))
        skill_manifest = extract_skill_manifest(__messages__) if skills_enabled else ""
        user_skill_tags = extract_user_skill_tags(__messages__) if skills_enabled else []
        parent_skills = [skill for skill in (*user_skill_tags, skill_manifest) if skill]

        await emitter.emit(
            description=f"Council Starting: {prop}",
            status="agents_starting",
            done=False,
        )

        all_mcp_clients: list[dict] = []

        async def prepare_member(member_model_id: str) -> tuple[dict, dict, dict]:
            filter_pipeline = await resolve_model_filter_pipeline(
                self.valves.APPLY_INLET_FILTERS,
                request,
                member_model_id,
                metadata.get("filter_ids", []),
                user,
                task_route_messages("\n".join(filter(None, (prop, prereq, opt_a, opt_b)))),
            )
            member_model = filter_pipeline["model"]
            await check_resolved_model_access(request, member_model_id, member_model, user)

            member_metadata = {**isolate_chat_context(metadata), "model_id": filter_pipeline["model_id"]}
            member_extra_params = {
                **extra_params,
                "__model__": member_model,
                "__metadata__": member_metadata,
            }

            tools_dict, mcp_clients = await build_tools_dict(
                request=request,
                model=member_model,
                metadata=member_metadata,
                user=user,
                valves=self.valves,
                extra_params=member_extra_params,
                tool_id_list=tool_id_list,
                excluded_tool_ids=excluded_tool_ids,
                resolved_terminal_id=resolved_terminal_id,
                resolved_direct_tool_servers=resolved_direct_tool_servers,
            )
            # Retain clients before skill registration can fail or be cancelled.
            if mcp_clients:
                all_mcp_clients.append(mcp_clients)
            if skills_enabled and skill_manifest:
                await register_view_skill(tools_dict, request, member_extra_params)
            return filter_pipeline, tools_dict, member_extra_params

        async def run_single_member(
            member_model_id: str, prepared: tuple[dict, dict, dict] | Exception
        ) -> Tuple[str, str, dict]:
            """Run one council member and return (model_id, raw_output, parsed_result)."""
            if isinstance(prepared, Exception):
                raise prepared
            filter_pipeline, tools_dict, member_extra_params = prepared

            content = await run_agent_loop(
                request=__request__,
                user=user,
                model_id=member_model_id,
                messages=[
                    {"role": "system", "content": base_system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                tools_dict=tools_dict,
                max_iterations=self.valves.MAX_ITERATIONS,
                extra_params=member_extra_params,
                agent_name=member_model_id,
                event_emitter=__event_emitter__,
                status_truncate_chars=self.valves.STATUS_TRUNCATE_CHARS,
                filter_pipeline=filter_pipeline,
                skills=parent_skills,
            )

            parsed = safe_json_loads(content)
            return member_model_id, content, parsed or {}

        import asyncio

        try:
            # MCP scopes must be entered and exited by this same parent task.
            prepared_members = []
            for member_model_id in model_ids:
                try:
                    prepared = await prepare_member(member_model_id)
                except Exception as exc:
                    prepared = exc
                prepared_members.append((member_model_id, prepared))
            results = await asyncio.gather(
                *(run_single_member(*prepared) for prepared in prepared_members),
                return_exceptions=True,
            )
        finally:
            await cleanup_mcp_clients(*all_mcp_clients)

        members: Dict[str, dict] = {}
        raw_outputs: Dict[str, str] = {}
        failures: Dict[str, str] = {}

        for idx, result in enumerate(results):
            model_id = model_ids[idx] if idx < len(model_ids) else "unknown"
            if isinstance(result, BaseException):
                log.exception(f"Council member failed ({model_id}): {result}")
                cause = truncate_text(str(result), 180)
                failures[model_id] = cause
                members[model_id] = {
                    **normalize_member_result(None, f"Execution failed: {cause}"),
                    "error": cause,
                }
                if self.valves.DEBUG:
                    raw_outputs[model_id] = f"Error: {result}"
                await emitter.emit(
                    description=truncate_status(
                        f"[{model_id}] Failed: {cause}", self.valves.STATUS_TRUNCATE_CHARS
                    ),
                    status="in_progress",
                    done=False,
                )
                continue

            member_id, content, parsed = result
            raw_outputs[member_id] = content

            if not parsed:
                failure_reason = "Invalid or non-JSON response from model."
                content_text = normalize_text(content)
                if content_text:
                    failure_reason = f"Non-JSON response: {truncate_text(content_text, 180)}"
                members[member_id] = normalize_member_result(
                    None,
                    failure_reason,
                )
                continue

            members[member_id] = normalize_member_result(
                parsed,
                "Invalid response structure from model.",
            )

        votes = []
        for model_id in model_ids:
            vote = normalize_text(members.get(model_id, {}).get("vote", "")).upper()
            if vote not in {"A", "B", "ABSTAIN"}:
                vote = "ABSTAIN"
            votes.append("abstain" if vote == "ABSTAIN" else vote)

        tally = compute_vote_tally(votes)
        decision = decide_majority(tally)

        if len(failures) == len(model_ids):
            causes = "; ".join(dict.fromkeys(failures.values()))
            await emitter.emit(
                description=truncate_status(
                    f"Council Failed: all {len(model_ids)} members failed ({causes})",
                    self.valves.STATUS_TRUNCATE_CHARS,
                ),
                status="error",
                done=True,
            )
            return json.dumps(
                {
                    "error": "All council members failed.",
                    "members": members,
                    "action": "Check each member's error, then retry or use other models.",
                },
                ensure_ascii=False,
            )

        failed_members = [model_id for model_id in model_ids if model_id in failures]
        decision_text = opt_a if decision == "A" else opt_b if decision == "B" else decision
        await emitter.emit(
            description=f"Council Complete: {decision_text}"
            + (f" ({', '.join(failed_members)} failed)" if failed_members else ""),
            status="complete",
            done=True,
        )

        response_payload = {
            "decision": decision,
            "vote_tally": tally,
            "members": members,
        }

        if self.valves.DEBUG:
            response_payload["raw_outputs"] = raw_outputs

        return json.dumps(response_payload, ensure_ascii=False)
