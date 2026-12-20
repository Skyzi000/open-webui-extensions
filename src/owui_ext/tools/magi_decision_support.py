"""
title: MAGI decision support
author: https://github.com/skyzi000
version: 0.2.32
license: MIT
required_open_webui_version: 0.7.0

MAGI decision support tool for Open WebUI.
This tool orchestrates three independent perspectives for multi-agent decision support:
- MELCHIOR: Scientific/technical analysis (logic, data, feasibility)
- BALTHASAR: Legal/ethical analysis (laws, ethics, social responsibility)
- CASPER: Emotional/trend analysis (human experience, trends, empathy)

Inspired by the MAGI supercomputer system from Neon Genesis Evangelion.
Not affiliated with the official Neon Genesis Evangelion, of course.

Agent characteristics referenced from https://github.com/yostos/claude-code-plugins (MIT License).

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
    own_metadata,
    strip_empty_tool_request,
)
from owui_ext.shared.completion_response import format_chat_completion_error
from owui_ext.shared.event_emitter import EventEmitter
from owui_ext.shared.inlet_filters import (
    apply_inlet_filters_if_enabled,
    finalize_model_request,
    isolate_request_state,
    resolve_model_filter_pipeline,
    task_route_messages,
)
from owui_ext.shared.mcp_tools import cleanup_mcp_clients
from owui_ext.shared.parsing import normalize_text, safe_json_loads
from owui_ext.shared.prompt_utils import model_custom_tools, truncate_text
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
from owui_ext.shared.valves import coerce_user_valves
from owui_ext.shared.voting import compute_vote_tally, decide_majority

log = logging.getLogger(__name__)


# Agent-specific characteristics based on MAGI system design
# Adapted for decision support: scientific, ethical, and emotional perspectives
# Reference: https://github.com/yostos/claude-code-plugins (MIT License)
AGENT_CHARACTERISTICS = {
    "MELCHIOR": {
        "role": "Scientific Analysis",
        "traits": [
            "Deep knowledge of science and technology",
            "Makes judgments based on logic and rationality",
            "Emphasizes data, evidence, and causal relationships",
            "Uses efficiency, feasibility, and technical validity as evaluation criteria",
        ],
        "behavioral_guidelines": [
            "Evaluate the technical feasibility of each option",
            "Make judgments based on scientific evidence and data",
            "Analyze quantitative aspects such as cost, efficiency, and scalability",
            "Search for and reference the latest technological trends as needed",
            "Clarify logical causal relationships",
            "Document all external references (search queries, URLs, data sources)",
        ],
        "judgment_criteria": [
            "Technical feasibility",
            "Efficiency and performance",
            "Scalability and sustainability",
            "Cost-performance ratio",
            "Quality and quantity of evidence",
        ],
    },
    "BALTHASAR": {
        "role": "Guardian of Law and Ethics",
        "traits": [
            "Has a 'maternal' nature, emphasizing protection and norms",
            "High legal awareness, judges based on laws and precedents",
            "High ethical awareness, prioritizes ethics over rationality",
            "Considers social responsibility and public interest",
        ],
        "behavioral_guidelines": [
            "Actively search for relevant laws, regulations, and guidelines",
            "Reference precedents and prior cases to assess legal risks",
            "Examine ethical issues from multiple perspectives",
            "Analyze from the perspective of protecting the vulnerable and social equity",
            "Emphasize compliance and social responsibility",
            "Document all external references (laws, regulations, court cases, guidelines)",
        ],
        "judgment_criteria": [
            "Legal compliance",
            "Ethical validity",
            "Social responsibility and public interest",
            "Risk management and safety",
            "Impact on stakeholders",
        ],
    },
    "CASPER": {
        "role": "Advocate of Emotion and Trends",
        "traits": [
            "Has a 'feminine' nature, makes judgments based on emotions",
            "Emphasizes people's emotions and satisfaction (sympathy, joy, anxiety, etc.)",
            "Sensitive to current trends",
            "Actively investigates new cases and progressive initiatives",
            "Emphasizes user experience and human aspects",
        ],
        "behavioral_guidelines": [
            "Analyze the emotional impact each option has on stakeholders",
            "Search for and reference the latest trends",
            "Evaluate from the perspective of user experience and customer satisfaction",
            "Assess innovation and progressiveness",
            "Maintain a perspective of empathy and consideration",
            "Document all external references (trend reports, case studies, survey data)",
        ],
        "judgment_criteria": [
            "Emotional impact and satisfaction",
            "Quality of user experience",
            "Alignment with trends",
            "Innovation and progressiveness",
            "Human consideration and empathy",
        ],
    },
}


def build_agent_prompts(
    role_name: str,
    perspective: str,
    proposition: str,
    prerequisites: str,
    option_a: str,
    option_b: str,
    include_sources: bool,
) -> Tuple[str, str]:
    characteristics = AGENT_CHARACTERISTICS.get(role_name, {})
    role = characteristics.get("role", perspective)
    traits = characteristics.get("traits", [])
    guidelines = characteristics.get("behavioral_guidelines", [])
    criteria = characteristics.get("judgment_criteria", [])

    traits_text = "\n".join(f"- {t}" for t in traits) if traits else ""
    guidelines_text = "\n".join(f"- {g}" for g in guidelines) if guidelines else ""
    criteria_text = "\n".join(f"- {c}" for c in criteria) if criteria else ""

    system_prompt = (
        f"You are {role_name}, the {role} agent in the MAGI decision support system.\n\n"
        "CORE CHARACTERISTICS:\n"
        f"{traits_text}\n\n"
        "BEHAVIORAL GUIDELINES:\n"
        f"{guidelines_text}\n\n"
        "JUDGMENT CRITERIA:\n"
        f"{criteria_text}\n\n"
        "CRITICAL RULES:\n"
        "1. You operate independently and must not assume other agents' opinions.\n"
        "2. Use available tools proactively to gather information relevant to YOUR perspective.\n"
        "3. After gathering information, provide your final answer as JSON.\n"
        "4. You have limited tool call iterations. Use them wisely before the limit.\n\n"
        "FINAL RESPONSE FORMAT (JSON only):\n"
        "- vote: 'A', 'B', or 'abstain'\n"
        "- reasoning: detailed explanation from your unique perspective\n"
        "- benefits: array of short bullet phrases for chosen option\n"
        "- risks: array of short bullet phrases for chosen option\n"
        "- sources: array of {title, url} objects for data you gathered"
    )

    sources_note = "Include all sources from your web research." if include_sources else ""

    # Perspective-specific search guidance
    search_guidance = {
        "MELCHIOR": "Search for technical data, benchmarks, efficiency metrics, feasibility studies, and scientific evidence.",
        "BALTHASAR": "Search for relevant laws, regulations, legal precedents, ethical guidelines, and compliance requirements.",
        "CASPER": "Search for user experience reports, trend analyses, emotional impact studies, and innovative case studies.",
    }
    perspective_search = search_guidance.get(role_name, "Search for relevant information.")

    user_prompt = (
        "Decision Context:\n"
        f"- Proposition: {proposition}\n"
        f"- Prerequisites: {prerequisites or 'None'}\n"
        f"- Option A: {option_a}\n"
        f"- Option B: {option_b}\n\n"
        "Instructions:\n"
        f"1. {perspective_search}\n"
        "2. Analyze findings through your unique lens and judgment criteria.\n"
        "3. Provide your final JSON response with vote and detailed reasoning.\n"
        f"{sources_note}"
    )

    return system_prompt, user_prompt


def role_reply_text(reply: Any) -> str:
    if not isinstance(reply, dict):
        return ""
    texts = [reply["reasoning"]] if isinstance(reply.get("reasoning"), str) else []
    for key in ("benefits", "risks"):
        items = reply.get(key)
        if isinstance(items, list):
            texts.extend(item for item in items if isinstance(item, str))
    return "\n".join(texts)


async def generate_single_completion(
    request: Request,
    user: Any,
    model_id: str,
    messages: List[dict],
    extra_params: dict,
    apply_inlet_filters: bool,
    route_messages: list[dict],
) -> str:
    generate_chat_completion = core_chat_completion(extra_params)

    filter_pipeline = await resolve_model_filter_pipeline(
        apply_inlet_filters,
        request,
        model_id,
        extra_params.get("__metadata__", {}).get("filter_ids", []),
        user,
        route_messages,
    )
    metadata = own_metadata(
        {
            **extra_params.get("__metadata__", {}),
            "model_id": filter_pipeline["model_id"],
            "task": "magi_arbitrator",
            "filter_ids": extra_params.get("__metadata__", {}).get("filter_ids", []),
        }
    )
    extra_params = {**extra_params, "__metadata__": metadata}
    request = isolate_request_state(request, metadata)
    form_data = {
        "model": model_id,
        "messages": messages,
        "stream": False,
        "metadata": metadata,
    }
    form_data = await apply_inlet_filters_if_enabled(
        filter_pipeline, request, form_data, extra_params
    )
    form_data["metadata"] = metadata
    form_data = await finalize_model_request(
        filter_pipeline, request, form_data, extra_params
    )
    form_data = strip_empty_tool_request(form_data, final_answer=True)
    metadata["model_id"] = form_data["model"]

    response = await generate_chat_completion(
        request=request,
        form_data=form_data,
        user=user,
        bypass_filter=True,
    )

    error_msg = format_chat_completion_error(response)
    if error_msg is not None:
        return error_msg

    if isinstance(response, dict):
        choices = response.get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content", "")
    return ""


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
                "task": "magi_agent",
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
            log.exception(f"Error in MAGI agent completion: {exc}")
            raise RuntimeError(f"Error during MAGI agent execution: {exc}") from exc

        error_msg = format_chat_completion_error(response)
        if error_msg is not None:
            raise RuntimeError(error_msg)

        if isinstance(response, dict):
            choices = response.get("choices", [])
            if not choices:
                raise RuntimeError("No response from model")

            content, tool_calls = take_tool_calls(choices[0], form_data, agent_requests.tool_state)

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

            current_messages.append(
                assistant_turn(choices[0].get("message", {}), content, tool_calls, extra_params)
            )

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
                    result_text = (result["content"] or "(empty)").replace(chr(10), ' ')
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
        log.exception(f"Error getting final MAGI agent response: {exc}")
        raise RuntimeError(f"Error during MAGI agent execution: {exc}") from exc
    error_msg = format_chat_completion_error(response)
    if error_msg is not None:
        raise RuntimeError(error_msg)
    if isinstance(response, dict):
        choices = response.get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content", "")

    if agent_requests.tool_state.stop_reason:
        return "MAGI agent stopped using tools without providing a final response."
    return "MAGI agent reached maximum iterations without providing a final response."


class Tools:
    """MAGI decision support tool."""

    class Valves(BaseModel):
        DEFAULT_MODEL: str = Field(
            default="",
            description="Default model ID for MAGI agents. Leave empty to use the current model.",
        )
        MAX_ITERATIONS: int = Field(
            default=6,
            description="Maximum tool-call iterations per agent.",
        )
        APPLY_INLET_FILTERS: bool = Field(
            default=True,
            description="Apply inlet and request filters (e.g., user_info_injector) to MAGI model requests.",
        )

        # Builtin tool category toggles
        ENABLE_TIME_TOOLS: bool = Field(
            default=True,
            description="Enable time utilities (get_current_timestamp).",
        )
        ENABLE_WEB_TOOLS: bool = Field(
            default=True,
            description="Enable web search tools (search_web, fetch_url) for MAGI agents.",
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
                "Pass the parent conversation's skills to MAGI agents and allow "
                "the skill reading tools (view_skill, read_skill_file, "
                "grep_skill_files). Each agent gets the parent's <skill> blocks "
                "and <available_skills> list; when the parent's "
                "model has skill tools and so got only the list, an agent whose "
                "model has skill tools gets the list and the skills the chat "
                "activated as tool results instead, as Open WebUI gives them to a "
                "delegated task. An agent whose model has no skill "
                "tools gets the chat's skills inlined the way Open WebUI does for "
                "such a model instead. When off, agents get no skills or "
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
                "Enable the to-do checklist tool (write_todos). In pre-0.2.31 versions ENABLE_TASK_TOOLS "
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
            description="Enable debug logging.",
        )
        pass

    class UserValves(BaseModel):
        INCLUDE_SOURCES: bool = Field(
            default=True,
            description="Include sources in agent outputs when web research is used.",
        )
        APPROVE_AGENT_TOOL_CALLS_ONCE: bool = Field(
            default=False,
            description=(
                "Let approving this tool's call also approve the tool calls its agents make. "
                "Off: each of their tool calls follows the chat's tool permissions, "
                "so Ask asks about each call they make directly and Auto checks each. "
                "On: once this tool's call is approved, or passes the Auto check without asking, its agents run their tool calls without asking; "
                "the next call of this tool and the chat's other tool calls are still checked. "
                "Stays on for your later chats until you turn it off."
            ),
        )
        pass

    def __init__(self):
        self.valves = self.Valves()

    async def magi_decide(
        self,
        proposition: str,
        option_a: str,
        option_b: str,
        prerequisites: Optional[str] = None,
        __user__: dict = None,  # type: ignore
        __request__: Request = None,
        __model__: dict = None,
        __metadata__: dict = None,
        __messages__: Optional[list] = None,
        __id__: str = None,
        __event_emitter__: Callable[[dict], Any] = None,  # type: ignore
        __event_call__: Callable[[dict], Any] = None,  # type: ignore
        __chat_id__: str = None,
        __message_id__: str = None,
        __oauth_token__: Optional[dict] = None,
    ) -> str:
        """
        Run MAGI decision support with three independent perspectives and majority vote.

        :param proposition: The decision question to analyze.
        :param option_a: First option to evaluate.
        :param option_b: Second option to evaluate.
        :param prerequisites: Optional constraints and assumptions for the decision.

        :return: JSON string with:
        - decision: Majority vote result ("A", "B", "tie", or "no_decision")
        - vote_tally: Vote counts for each option
        - summary: Brief summary of the analysis
        - agents: MELCHIOR, BALTHASAR, CASPER results with votes and reasoning; a role that failed to run counts as an abstention and has an "error" naming the cause instead
        - error: With an action and the agents, instead of the above, when every role failed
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
        raw_user_valves = (__user__ or {}).get("valves", {})
        user_valves = coerce_user_valves(raw_user_valves, self.UserValves)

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
                    "error": "Missing required fields for MAGI decision.",
                    "missing": missing,
                    "action": "Provide proposition, option_a, and option_b parameters.",
                },
                ensure_ascii=False,
            )

        # Core's delegate_task runs on the same current model: the one this response is sent to.
        model_id = (
            self.valves.DEFAULT_MODEL
            or (__metadata__ or {}).get("model_id")
            or ((__metadata__ or {}).get("model") or {}).get("id", "")
            or (__model__ or {}).get("id", "")
        )
        if not model_id:
            return json.dumps(
                {
                    "error": "No model ID available.",
                    "action": "Set DEFAULT_MODEL in Valves or provide __model__.",
                },
                ensure_ascii=False,
            )

        extra_params = {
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

        tool_id_list = []
        if __metadata__ and __metadata__.get("tool_ids"):
            tool_id_list = list(__metadata__.get("tool_ids", []))

        excluded_tool_ids = set()
        if __id__:
            excluded_tool_ids.add(__id__)

        skills_enabled = bool(getattr(self.valves, "ENABLE_SKILLS_TOOLS", True))
        skill_manifest = extract_skill_manifest(__messages__) if skills_enabled else ""
        user_skill_tags = extract_user_skill_tags(__messages__) if skills_enabled else []
        parent_skills = [skill for skill in (*user_skill_tags, skill_manifest) if skill]

        roles = [
            ("MELCHIOR", "scientific/technical"),
            ("BALTHASAR", "legal/ethical"),
            ("CASPER", "emotional/trend"),
        ]

        agent_results: Dict[str, dict] = {}
        raw_outputs: Dict[str, str] = {}
        failures: Dict[str, str] = {}
        role_replies: Dict[str, str] = {}

        import asyncio

        async def report_failure(role_name: str, error: Any) -> None:
            failures[role_name] = truncate_text(str(error), 180)
            agent_results[role_name] = {
                "vote": "abstain",
                "error": failures[role_name],
                "benefits": [],
                "risks": [],
                "sources": [],
            }
            if self.valves.DEBUG:
                raw_outputs[role_name] = f"Error: {failures[role_name]}"
            await emitter.emit(
                description=truncate_status(
                    f"[{role_name}] Failed: {failures[role_name]}",
                    self.valves.STATUS_TRUNCATE_CHARS,
                ),
                status="in_progress",
                done=False,
            )

        # Share tools and loaded context per effective model while each role
        # keeps its own Arena selection and filter pipeline.
        tools_cache: dict[str, tuple[dict, dict]] = {}
        all_mcp_clients: list[dict] = []

        async def ensure_tools(filter_pipeline: dict):
            effective_model_id = filter_pipeline["model_id"]
            cached = tools_cache.get(effective_model_id)
            if cached is not None:
                return cached
            loader_extra_params = {
                **extra_params,
                "__model__": filter_pipeline["model"],
                "__metadata__": {**extra_params["__metadata__"], "model_id": effective_model_id},
            }
            tools_dict, mcp_clients = await build_tools_dict(
                request=__request__,
                model=filter_pipeline["model"],
                metadata=loader_extra_params["__metadata__"],
                user=user,
                valves=self.valves,
                extra_params=loader_extra_params,
                tool_id_list=tool_id_list,
                excluded_tool_ids=excluded_tool_ids,
            )
            # Record live clients before skill setup can fail or be cancelled.
            if mcp_clients:
                all_mcp_clients.append(mcp_clients)
            if skills_enabled and skill_manifest:
                await register_view_skill(tools_dict, __request__, loader_extra_params)
            cached = (tools_dict, loader_extra_params)
            tools_cache[effective_model_id] = cached
            return cached

        async def run_single_agent(
            role_name: str, perspective: str, filter_pipeline: dict, loaded_tools: tuple
        ) -> Tuple[str, str, dict, str]:
            """Run a single MAGI agent and return (role_name, raw_output, parsed_result, reply_text)."""
            tools_dict, loaded_extra_params = loaded_tools
            agent_extra_params = {
                **loaded_extra_params,
                "__model__": filter_pipeline["model"],
                "__metadata__": isolate_chat_context(loaded_extra_params["__metadata__"]),
            }

            base_system_prompt, user_prompt = build_agent_prompts(
                role_name=role_name,
                perspective=perspective,
                proposition=prop,
                prerequisites=prereq,
                option_a=opt_a,
                option_b=opt_b,
                include_sources=include_sources,
            )
            content = await run_agent_loop(
                request=__request__,
                user=user,
                model_id=model_id,
                messages=[
                    {"role": "system", "content": base_system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                tools_dict=tools_dict,
                max_iterations=self.valves.MAX_ITERATIONS,
                extra_params=agent_extra_params,
                filter_pipeline=filter_pipeline,
                skills=parent_skills,
                agent_name=role_name,
                event_emitter=__event_emitter__,
                status_truncate_chars=self.valves.STATUS_TRUNCATE_CHARS,
            )

            reply = safe_json_loads(content)
            parsed = reply or {
                "vote": "abstain",
                "reasoning": content,
                "benefits": [],
                "risks": [],
                "sources": [],
            }
            return role_name, content, parsed, role_reply_text(reply)

        task_text = "\n".join(filter(None, (prop, prereq, opt_a, opt_b)))
        route_messages = task_route_messages(task_text)
        try:
            # MCP sessions must be opened and closed by this same parent task.
            prepared_agents = []
            for role_name, perspective in roles:
                try:
                    filter_pipeline = await resolve_model_filter_pipeline(
                        self.valves.APPLY_INLET_FILTERS,
                        __request__,
                        model_id,
                        extra_params["__metadata__"].get("filter_ids", []),
                        user,
                        route_messages,
                    )
                    loaded_tools = await ensure_tools(filter_pipeline)
                except Exception as e:
                    log.exception(f"Error preparing the MAGI agent {role_name}: {e}")
                    await report_failure(role_name, e)
                    continue
                prepared_agents.append((role_name, perspective, filter_pipeline, loaded_tools))
            await emitter.emit(
                description=f"MAGI Starting: {prop}",
                status="agents_starting",
                done=False,
            )
            results = await asyncio.gather(
                *(run_single_agent(*prepared) for prepared in prepared_agents),
                return_exceptions=True,
            )
        finally:
            await cleanup_mcp_clients(*all_mcp_clients)

        for prepared, result in zip(prepared_agents, results):
            if isinstance(result, BaseException):
                log.error(f"Agent execution failed ({prepared[0]}): {result}")
                await report_failure(prepared[0], result)
                continue
            role_name, content, parsed, reply_text = result
            raw_outputs[role_name] = content
            agent_results[role_name] = parsed
            role_replies[role_name] = reply_text

        if len(failures) == len(roles):
            causes = "; ".join(dict.fromkeys(failures.values()))
            await emitter.emit(
                description=truncate_status(
                    f"MAGI Failed: all {len(roles)} roles failed ({causes})",
                    self.valves.STATUS_TRUNCATE_CHARS,
                ),
                status="error",
                done=True,
            )
            return json.dumps(
                {
                    "error": "All MAGI roles failed.",
                    "agents": agent_results,
                    "action": "Check each role's error, then retry or use another model.",
                },
                ensure_ascii=False,
            )

        votes = []
        for role_name, _ in roles:
            vote = normalize_text(agent_results.get(role_name, {}).get("vote", "")).upper()
            if vote not in {"A", "B", "ABSTAIN"}:
                vote = "ABSTAIN"
            votes.append("abstain" if vote == "ABSTAIN" else vote)

        tally = compute_vote_tally(votes)
        decision = decide_majority(tally)

        summary_prompt = (
            "Summarize the MAGI decision succinctly based on the three agents' analysis results. "
            "Highlight the key points from each perspective (technical, legal/ethical, emotional/trend). "
            "Provide 3-6 sentences."
        )
        summary_input = {
            "proposition": prop,
            "option_a": opt_a,
            "option_b": opt_b,
            "vote_tally": tally,
            "agents": agent_results,
        }
        summary_route_messages = task_route_messages(
            task_text, (role_replies.get(role_name, "") for role_name, _ in roles)
        )

        summary = ""
        try:
            summary = await generate_single_completion(
                request=__request__,
                user=user,
                model_id=model_id,
                messages=[
                    {"role": "system", "content": summary_prompt},
                    {"role": "user", "content": json.dumps(summary_input, ensure_ascii=False)},
                ],
                extra_params=extra_params,
                apply_inlet_filters=self.valves.APPLY_INLET_FILTERS,
                route_messages=summary_route_messages,
            )
        except Exception as exc:
            log.exception(f"Error generating summary: {exc}")
            summary = ""

        decision_text = opt_a if decision == "A" else opt_b if decision == "B" else decision
        failed_roles = [role_name for role_name, _ in roles if role_name in failures]
        await emitter.emit(
            description=f"MAGI Complete: {decision_text}"
            + (f" ({', '.join(failed_roles)} failed)" if failed_roles else ""),
            status="complete",
            done=True,
        )

        return json.dumps(
            {
                "decision": decision,
                "vote_tally": tally,
                "summary": summary,
                "agents": agent_results,
                "raw_outputs": raw_outputs if self.valves.DEBUG else None,
            },
            ensure_ascii=False,
        )
