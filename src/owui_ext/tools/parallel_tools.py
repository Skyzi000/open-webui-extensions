"""
title: Parallel Tools
author: skyzi000
version: 0.2.18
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

import asyncio
import ast
import importlib.util
import json
import logging
from typing import Any, Callable, List, Optional

from fastapi import Request
from pydantic import BaseModel, Field

from owui_ext.shared.tool_execution import (
    CITATION_TOOLS,
    RUN_PROGRAM_TOOL_ID,
    attach_displayed_upload,
    cite_tool_result,
    core_version,
    emit_terminal_tool_event,
    execute_direct_tool_call,
    filter_tool_arguments,
    is_terminal_tool,
    mark_saved_image_files,
    order_file_events,
    process_tool_result,
    quote_arguments_core_raises_on,
    resolve_call_tool,
    resolve_display_file_tool,
    split_tool_result_files,
    structure_terminal_file_tool_result,
    tool_bound_to,
)
from owui_ext.shared.builtin_tools import BUILTIN_TOOL_CATEGORIES, NESTED_EXCLUDED_BUILTIN_IDS, VALVE_TO_CATEGORY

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


# Core 0.14.0 reads the tool IDs, types and MCP clients of a code action's tools from ``__metadata__["tools"]``.
MANAGE_AUTOMATION_TOOL_ID = "builtin:manage_automation"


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
        filtered_args = filter_tool_arguments(tool, tool_args)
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
