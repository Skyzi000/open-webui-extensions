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

import copy
import json
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

from fastapi import Request
from pydantic import BaseModel, Field

from owui_ext.shared.agent_requests import (
    APPROVE_ONCE_PARAM,
    AgentRequests,
    core_chat_completion,
    follow_core_session,
)
from owui_ext.shared.completion_response import format_chat_completion_error
from owui_ext.shared.event_emitter import EventEmitter
from owui_ext.shared.inlet_filters import resolve_model_filter_pipeline, task_route_messages
from owui_ext.shared.mcp_tools import cleanup_mcp_clients
from owui_ext.shared.models import check_resolved_model_access, extract_model_ids, get_available_models, validate_model_ids
from owui_ext.shared.parsing import normalize_text, safe_json_loads
from owui_ext.shared.prompt_utils import (
    model_custom_tools,
    truncate_text,
)
from owui_ext.shared.skills import (
    extract_skill_ids,
    extract_skill_manifest,
    extract_user_skill_tags,
    isolate_chat_context,
    register_view_skill,
)
from owui_ext.shared.status_text import truncate_status
from owui_ext.shared.tool_execution import (
    append_tool_result_images,
    assistant_turn,
    execute_direct_tool_call,
    execute_tool_call,
    final_answer_instruction,
    order_file_events,
    process_tool_result,
    reply_citation_metadata,
    take_tool_calls,
)
from owui_ext.shared.tool_loader import build_tools_dict
from owui_ext.shared.tool_servers import (
    resolve_direct_tool_servers_from_request_and_metadata,
    resolve_terminal_id_from_request_and_metadata,
)
from owui_ext.shared.valves import coerce_user_valves
from owui_ext.shared.voting import compute_vote_tally, decide_majority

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
