"""Nested agent loops follow real Core for request state, prompts, Tool Search, skills and embeds."""

import asyncio
import collections
import copy
import hashlib
import importlib
import itertools
import importlib.util
import inspect
import json
import re
import typing
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from core_features import (
    CONNECTIONS_SETTING, CORE_GIVES_EACH_REPLY_ITS_MODEL_ID, CORE_GIVES_NOTE_CHATS_ONLY_NOTE_TOOLS, CORE_PRE_RESOLVES_ARENA,
    CORE_KEEPS_CHANNEL_PROMPTS_FROM_SUB_AGENTS, CORE_SENDS_A_MODELS_CUSTOM_TOOLS, ID_KEY, ID_PREFIX, helper,
    machines, make_user, needs_arena_models, needs_direct_connections, needs_legacy_arena_access,
    needs_builtin_native_gate, needs_builtin_note_gate, needs_builtin_session_gate,
    needs_last_tool_result, needs_machines, needs_no_direct_connections, needs_reasoning_field, needs_router_models,
    needs_routing_before_the_payload, needs_send_message, needs_tether_models,
    needs_users_tools, needs_video_tools, needs_visualizations, patch_core_machines, saved_user,
)
from open_webui.tools import builtin
from terminal_server import terminal_server
from tether_device import tether_device

import llm_review
import multi_model_council
import parallel_tools
import sub_agent

AGENT_MODULES = ["sub_agent", "llm_review", "magi_decision_support", "multi_model_council"]
LOOKUP_DESCRIPTION = "Look up one record by its key. " * 20

needs_tool_search = pytest.mark.skipif(
    importlib.util.find_spec("open_webui.utils.tool_search") is None,
    reason="Core before 0.12.0 has no Tool Search",
)
needs_core_skill_tools = pytest.mark.skipif(
    not hasattr(builtin, "read_skill_file"),
    reason="Core before 0.12.0 registers no skill tools in get_builtin_tools",
)
HAS_CALL_TOOL = importlib.util.find_spec("open_webui.utils.tool_search") is not None and hasattr(
    importlib.import_module("open_webui.utils.tool_search"), "resolve_tool_call"
)
needs_call_tool = pytest.mark.skipif(not HAS_CALL_TOOL, reason="Core before 0.12.2 has no call_tool")
needs_tool_call_metadata = pytest.mark.skipif(
    importlib.util.find_spec("open_webui.utils.tool_calling") is None,
    reason="Core before 0.13.1 has no tool-call labels or argument preparation",
)
HIDDEN_SKILL_CONTEXT = hasattr(importlib.import_module("open_webui.utils.middleware"), "preload_skills")
SKILL_READ_TOOLS = {name for name in ("view_skill", "read_skill_file", "grep_skill_files") if hasattr(builtin, name)}
SKILL_MANIFEST = (
    "<available_skills>\n<skill>\n<id>skill</id>\n<name>Writer</name>\n"
    "<description></description>\n</skill>\n</available_skills>"
)


def make_request(model=None):
    return SimpleNamespace(
        state=SimpleNamespace(internal=False), body=AsyncMock(return_value=b"{}"),
        app=SimpleNamespace(state=SimpleNamespace(MODELS={"model": model} if model else {})),
    )


def loop_tools():
    async def lookup(query: str = ""):
        return "found"

    async def ping():
        return "pong"

    return {
        name: {
            "callable": fn, "type": "tool", "tool_id": "records",
            "spec": {"name": name, "description": description, "parameters": {
                "type": "object", "properties": {"query": {"type": "string"}} if name == "lookup" else {},
            }},
        }
        for name, fn, description in (("lookup", lookup, LOOKUP_DESCRIPTION), ("ping", ping, "Ping."))
    }


def tool_call(name, arguments=None, call_id=None):
    return {"choices": [{"message": {"content": "", "tool_calls": [{
        "id": call_id or name, "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments or {})},
    }]}}]}


def raw_tool_call(name, arguments):
    response = tool_call(name)
    response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = arguments
    return response


def system_text(form_data):
    return "\n".join(
        content if isinstance(content, str) else json.dumps(content)
        for content in (message["content"] for message in form_data["messages"] if message["role"] == "system")
    )


def tool_names(form_data):
    return {tool["function"]["name"] for tool in form_data.get("tools") or [] if "function" in tool}


async def run_loop(
    monkeypatch, module_name, responses, *, tools, extra_params=None, messages=None, max_iterations=None, **kwargs,
):
    from open_webui.utils import chat
    from open_webui.utils.misc import add_or_update_system_message

    module = importlib.import_module(module_name)
    sent = []
    if module_name == "llm_review" and "submission_tool_names" not in kwargs:
        tools = {
            **tools,
            "submit_draft": module.make_submission_tool(
                spec=module.build_submit_draft_spec(phase="compose", include_sources=False), capture={},
            ),
        }
        kwargs["submission_tool_names"] = {"submit_draft"}
        responses = list(responses)
        content = responses[-1]["choices"][0]["message"]["content"]
        responses[-1] = tool_call("submit_draft", {"draft": content})
        responses[-1]["choices"][0]["message"]["content"] = content
    kwargs.setdefault("event_emitter", AsyncMock())
    kwargs.setdefault("skills", ())

    async def complete(*, request, form_data, user, bypass_filter):
        sent.append(copy.deepcopy(form_data))
        # Core applies the model's own system prompt to the request in place.
        add_or_update_system_message("Model prompt.", form_data["messages"])
        return responses[len(sent) - 1]

    monkeypatch.setattr(chat, "generate_chat_completion", complete)
    request = make_request()
    user = make_user()
    extra_params = {
        "__request__": request, "__user__": user.model_dump(), "__metadata__": {},
        **(extra_params or {}),
    }
    messages = messages or [{"role": "user", "content": "Find the record"}]
    filter_pipeline = await module.resolve_model_filter_pipeline(
        False, request, "model", extra_params["__metadata__"].get("filter_ids", []), user, messages
    )
    kwargs = dict(
        request=request, user=user, model_id="model", tools_dict=tools,
        messages=messages, filter_pipeline=filter_pipeline,
        max_iterations=max_iterations or len(responses),
        extra_params=extra_params, **kwargs,
    )
    if module_name == "sub_agent":
        kwargs.setdefault("iteration_note_role", "user")
        kwargs.setdefault("compaction", module.LoopCompactionOptions())
        kwargs.setdefault("large_results", module.LargeToolResultOptions())
        kwargs.setdefault("status_truncate_chars", 0)
        result = await module.run_sub_agent_loop(**kwargs)
    else:
        if module_name != "llm_review":
            kwargs.setdefault("status_truncate_chars", 0)
        result = await module.run_agent_loop(**kwargs, agent_name="agent")
    return result, sent, extra_params


@pytest.fixture
def tool_search(monkeypatch):
    from open_webui.models.config import Config

    settings = {
        "chat.tool_search.enable": True, "chat.tool_search.defer_threshold": 400,
        "chat.tool_search.always_loaded": [], "chat.tool_search.defer_builtin_tools": False,
        "chat.tool_search.list_tools": False,
    }
    monkeypatch.setattr(Config, "get", AsyncMock(side_effect=lambda key, default=None: settings.get(key, default)))
    monkeypatch.setattr(Config, "get_many", AsyncMock(side_effect=lambda *keys: {key: settings.get(key) for key in keys}))


async def test_nested_completions_do_not_share_request_state():
    from starlette.requests import Request

    request = Request({"type": "http", "app": object(), "state": {"direct": False}})
    request._body = b"{}"

    metadata = {"model_id": "child"}
    isolated = sub_agent.isolate_request_state(request, metadata)
    isolated.state.direct = True
    isolated.state.model = {"id": "child"}

    assert request.state.direct is False
    assert not hasattr(request.state, "model")
    assert isolated.state.metadata is metadata
    assert not hasattr(request.state, "metadata")
    assert isolated.app is request.app
    assert await isolated.body() == b"{}"


@pytest.mark.parametrize("parallel", [False, True])
async def test_sub_agent_tool_runs_with_the_null_filter_ids_of_a_tool_approval_resume(monkeypatch, parallel):
    from open_webui.utils import chat

    monkeypatch.setattr(chat, "generate_chat_completion", AsyncMock(
        return_value={"choices": [{"message": {"content": "done"}}]}
    ))
    model = {"id": "model"}
    kwargs = {
        "__request__": make_request(model), "__user__": make_user().model_dump(), "__model__": model,
        "__metadata__": {
            "filter_ids": None, "chat_id": "local:resume", "session_id": "browser", "tool_servers": [],
        },
    }
    work = {"description": "Task", "prompt": "Work"}
    tool = sub_agent.Tools()

    if parallel:
        results = json.loads(await tool.run_parallel_sub_agents(tasks=[work], **kwargs))["results"]
        assert [item["result"] for item in results] == ["done"]
    else:
        assert json.loads(await tool.run_sub_agent(**work, **kwargs))["result"] == "done"


@pytest.mark.parametrize("module_name", AGENT_MODULES)
@pytest.mark.parametrize("server_prompts", [[], ["Server prompt."]])
async def test_system_prompts_do_not_accumulate_across_iterations(monkeypatch, module_name, server_prompts):
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Ping twice"}]
    original = copy.deepcopy(messages)

    result, sent, _ = await run_loop(
        monkeypatch, module_name,
        [tool_call("ping"), tool_call("ping"), {"choices": [{"message": {"content": "done"}}]}],
        tools=loop_tools(), messages=messages,
        extra_params={"__direct_tool_server_system_prompts__": server_prompts},
    )

    assert result == "done"
    for form_data in sent:
        text = system_text(form_data)
        assert (text.count("Be brief."), text.count("Server prompt."), text.count("Model prompt.")) == (
            1, len(server_prompts), 0,
        )
    assert messages == original


@needs_tool_search
@pytest.mark.parametrize("module_name", AGENT_MODULES)
async def test_agent_loops_apply_core_tool_search(monkeypatch, tool_search, module_name):
    result, sent, extra_params = await run_loop(
        monkeypatch, module_name,
        [tool_call("search_tools", {"query": "lookup"}), tool_call("lookup", {"query": "key"}),
         {"choices": [{"message": {"content": "done"}}]}],
        tools=loop_tools(),
    )

    assert result == "done"
    for form_data in sent:
        assert {"ping", "search_tools"} <= tool_names(form_data)
        assert "lookup" not in tool_names(form_data)
        assert system_text(form_data).count("<available_tools>") == 1
    tool_results = [message["content"] for message in sent[2]["messages"] if message["role"] == "tool"]
    assert LOOKUP_DESCRIPTION.strip() in tool_results[0]
    assert tool_results[1] == "found"
    assert "__direct_tool_server_system_prompts__" not in extra_params
    if module_name == "sub_agent":
        assert "agent_ref_exec" in tool_names(sent[0])
        assert "<name>agent_ref_exec</name>" not in system_text(sent[0])


@needs_tool_search
async def test_llm_review_submission_tools_stay_loaded_and_final_request_has_no_manifest(monkeypatch, tool_search):
    capture = {"payload": None}
    tools = loop_tools()
    tools["submit_draft"] = llm_review.make_submission_tool(
        spec=llm_review.build_submit_draft_spec(phase="compose", include_sources=True), capture=capture,
    )
    assert len(json.dumps(tools["submit_draft"]["spec"])) > 400

    _, sent, _ = await run_loop(
        monkeypatch, "llm_review",
        [tool_call("ping"), tool_call("submit_draft", {"draft": "Final draft"})],
        tools=tools, max_iterations=1, submission_tool_names={"submit_draft"},
    )

    assert tool_names(sent[0]) == {"ping", "search_tools", "submit_draft", *["call_tool"] * HAS_CALL_TOOL}
    assert "<available_tools>" in system_text(sent[0])
    assert "<name>submit_draft</name>" not in system_text(sent[0])
    assert tool_names(sent[1]) == {"submit_draft"}
    assert "<available_tools>" not in system_text(sent[1])
    assert capture["payload"]["draft"] == "Final draft"


@needs_tool_search
@pytest.mark.parametrize("module_name", ["magi_decision_support", "multi_model_council"])
async def test_final_request_follows_core_and_keeps_the_manifest_only_with_its_tools(monkeypatch, tool_search, module_name):
    _, sent, _ = await run_loop(
        monkeypatch, module_name,
        [tool_call("ping"), {"choices": [{"message": {"content": "done"}}]}],
        tools=loop_tools(), max_iterations=1,
        extra_params={"__direct_tool_server_system_prompts__": ["Server prompt."]},
    )

    loop_request, final_request = sent
    assert "<available_tools>" in system_text(loop_request)
    assert system_text(final_request).count("Server prompt.") == 1
    assert final_request["messages"][-1] == {"role": "user", "content": AT_ITERATION_LIMIT}
    if FINAL_ANSWER_KEEPS_TOOLS:
        assert final_request["tools"] == loop_request["tools"]
        assert final_request["tool_choice"] == "none"
        assert "<available_tools>" in system_text(final_request)
    else:
        assert "tools" not in final_request and "tool_choice" not in final_request
        assert "<available_tools>" not in system_text(final_request)


@needs_tool_search
async def test_sub_agent_final_retry_without_tools_has_no_tool_search_manifest(monkeypatch, tool_search):
    result, sent, _ = await run_loop(
        monkeypatch, "sub_agent",
        [tool_call("ping"), tool_call("ping"), {"choices": [{"message": {"content": "done"}}]}],
        tools=loop_tools(), max_iterations=1,
        extra_params={"__direct_tool_server_system_prompts__": ["Server prompt."]},
    )

    loop_request, final_request, retry = sent
    assert result == "done"
    assert tool_names(final_request) == tool_names(loop_request)
    assert system_text(final_request) == system_text(loop_request)
    assert final_request["messages"][-1] == {"role": "user", "content": SUB_AGENT_AT_ITERATION_LIMIT}
    assert final_request.get("tool_choice") == ("none" if FINAL_ANSWER_KEEPS_TOOLS else None)
    assert not retry.get("tools")
    assert "<available_tools>" not in system_text(retry)
    assert system_text(retry).count("Server prompt.") == 1


@needs_tool_search
@pytest.mark.parametrize("as_parts", [False, True])
async def test_sub_agent_summary_retry_without_tools_has_no_tool_search_manifest(tool_search, as_parts):
    from open_webui.utils.tool_search import apply_tool_search

    searched = {"messages": []}
    await apply_tool_search(searched, {}, loop_tools())
    system = f"Be brief.\n\n{searched['messages'][0]['content']}"
    body = {
        "model": "model",
        "metadata": {"model_id": "model"},
        "tools": [{"type": "function", "function": loop_tools()["ping"]["spec"]}],
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": system}] if as_parts else system},
            {"role": "user", "content": "Summarize"},
        ],
    }
    original = copy.deepcopy(body)
    sent = []

    async def complete(*, request, form_data, user, bypass_filter):
        sent.append(form_data)
        return [tool_call("ping"), {"choices": [{"message": {"content": "summary"}}]}][len(sent) - 1]

    summary = await sub_agent._request_loop_summary(
        generate_chat_completion=complete, request=make_request(), user_obj=make_user(), summary_body=body,
    )

    assert summary == "summary"
    assert sent[0] == original
    assert "tools" not in sent[1]
    assert json.dumps(sent[1]["messages"]).count("available_tools") == 0
    assert "Be brief." in json.dumps(sent[1]["messages"])
    assert body == original


@needs_tool_search
async def test_parallel_reuses_the_chat_search_tools(monkeypatch, tool_search):
    from open_webui.utils.tool_search import apply_tool_search

    metadata = {}
    chat_tools = loop_tools()
    assert await apply_tool_search({"messages": []}, metadata, chat_tools) == {"lookup"}
    metadata["tools"] = chat_tools

    result = await parallel_tools.Tools().run_tools_parallel(
        [parallel_tools.ToolCallItem(name="search_tools", args={"query": "lookup"})],
        __request__=make_request(), __user__=make_user().model_dump(), __metadata__=metadata,
    )

    assert json.loads(result)["results"][0]["result"]["tools"][0]["name"] == "lookup"


@needs_call_tool
async def test_parallel_runs_call_tool_with_the_chat_dispatcher(monkeypatch, tool_search):
    from open_webui.utils.tool_search import apply_tool_search

    metadata = {}
    chat_tools = loop_tools()
    await apply_tool_search({"messages": []}, metadata, chat_tools)
    metadata["tools"] = chat_tools

    result = await parallel_tools.Tools().run_tools_parallel(
        [
            parallel_tools.ToolCallItem(
                name="call_tool", args={"tool_name": "lookup", "params": json.dumps({"query": "key"})},
            ),
            parallel_tools.ToolCallItem(name="call_tool", args={"tool_name": "missing", "params": "{}"}),
        ],
        __request__=make_request(), __user__=make_user().model_dump(), __metadata__=metadata,
    )

    found, missing = json.loads(result)["results"]
    assert (found["tool_name"], found["result"]) == ("lookup", "found")
    assert missing["result"].startswith("Error: Tool \"missing\" is not available")


async def test_llm_review_final_keeps_embeds_stored_while_it_is_being_sent():
    from open_webui.models.chats import ChatForm, Chats
    from open_webui.models.users import Users
    from open_webui.socket.main import get_event_emitter

    await Users.insert_new_user("embed-user", "Embed User", "embed@example.com", role="admin")
    message = {"id": "message", "role": "assistant", "content": ""}
    await Chats.insert_new_chat("embed-chat", "embed-user", ChatForm(chat={
        "history": {"messages": {"message": message}, "currentId": "message"},
    }))
    emitter = await get_event_emitter({"user_id": "embed-user", "chat_id": "embed-chat", "message_id": "message"})
    open_gate, at_gate = asyncio.Event(), asyncio.Event()
    open_gate.set()

    async def gated(event):
        if not open_gate.is_set():
            at_gate.set()
            await open_gate.wait()
        await emitter(event)

    first, second = [
        llm_review.EventEmitter(
            raw, enabled=True, message_id="message", chat_id="embed-chat", render_markdown=False,
        )
        for raw in (gated, emitter)
    ]
    for run in (first, second):
        await run.init_rich(topic="Topic", total_steps=1, agents=[])

    open_gate.clear()
    finishing = asyncio.create_task(first.finalize(summary={"topic": "FINAL-A", "num_rounds": 1, "agents": []}))
    await at_gate.wait()
    await second.finalize(summary={"topic": "FINAL-B", "num_rounds": 1, "agents": []})
    await emitter({"type": "embeds", "data": {"embeds": ["<div>sibling tool</div>"]}})
    open_gate.set()
    await finishing

    stored = await Chats.get_message_metadata("embed-chat", "message", "embeds")
    assert "<div>sibling tool</div>" in stored
    assert [sum(final in embed for embed in stored) for final in ("FINAL-A", "FINAL-B")] == [1, 1]


@pytest.fixture
def skill_tools(monkeypatch):
    from open_webui.models.config import Config

    monkeypatch.setattr(Config, "get_many", AsyncMock(return_value={}))
    monkeypatch.setattr(Config, "get", AsyncMock(
        side_effect=lambda key, default=None: {} if key == "user.permissions" else default
    ))
    model = {"id": "model", "info": {"meta": {"builtinTools": {
        category: False for category in ("time", "user_input", "knowledge", "chats", "tasks", "todos")
    }}}}

    async def load(module, valves, metadata=None, role="admin"):
        metadata = metadata if metadata is not None else {}
        metadata.update({"chat_id": "local:skill-test", "session_id": "browser", "tool_servers": []})
        request = make_request(model)
        user = make_user(role).model_dump()
        tools, _ = await module.build_tools_dict(
            request=request, model=model, metadata=metadata, user=make_user(role), valves=valves,
            extra_params={
                "__request__": request, "__user__": user, "__metadata__": metadata, "__skill_ids__": ["skill"],
            },
            tool_id_list=[], excluded_tool_ids=set(), resolved_terminal_id=None,
            resolved_direct_tool_servers=[],
        )
        return tools, request, user

    return load


@needs_core_skill_tools
@pytest.mark.parametrize("module_name", AGENT_MODULES)
@pytest.mark.parametrize("read, write, expected", [
    (True, None, SKILL_READ_TOOLS),
    (True, True, SKILL_READ_TOOLS | {"update_skill_files", "create_skill"}),
    (False, True, set()),
])
async def test_skill_write_tools_need_their_own_valve(skill_tools, module_name, read, write, expected):
    module = importlib.import_module(module_name)
    valves = module.Tools.Valves(ENABLE_SKILLS_TOOLS=read)
    if write is not None:
        valves.ENABLE_SKILLS_WRITE_TOOLS = write

    tools, _, _ = await skill_tools(module, valves)

    assert (SKILL_READ_TOOLS | {"update_skill_files", "create_skill"}) & set(tools) == expected


@pytest.mark.parametrize("module_name", AGENT_MODULES)
@pytest.mark.parametrize("loadable", [True, False])
async def test_skill_manifest_is_passed_only_with_a_tool_that_loads_it(monkeypatch, module_name, loadable):
    tools = loop_tools()
    if loadable:
        tools["view_skill"] = {**tools["ping"], "type": "builtin", "spec": {**tools["ping"]["spec"], "name": "view_skill"}}
    manifest = "<available_skills>\n<skill>\n<name>Writer</name>\n</skill>\n</available_skills>"
    inline = '<skill name="Editor">\nEdit well.\n</skill>'

    _, sent, _ = await run_loop(
        monkeypatch, module_name, [{"choices": [{"message": {"content": "done"}}]}], tools=tools,
        messages=[{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
        skills=[inline, manifest],
    )

    system = sent[0]["messages"][0]["content"]
    assert ("<available_skills>" in system) is loadable
    if loadable:
        assert system == f"Be brief.\n{inline}\n{manifest}"


@needs_core_skill_tools
async def test_only_the_parallel_child_that_views_a_skill_pins_its_version(monkeypatch):
    from open_webui.models.skills import SkillForm, Skills

    def respond(body):
        if "Read the skill" in str(body["messages"]) and "view_skill" in body["tools"] and not called(body, "view_skill"):
            return tool_call("view_skill", {"id": "writer"})
        return answer(body)

    parent_metadata = {**ENTRY_METADATA, "chat_context": {"params": {"temperature": 0.2}}}
    skill = await Skills.insert_new_skill("loop-user", SkillForm(id="writer", name="Writer", content="Write well."))
    try:
        sent, _, _ = await run_entry(
            monkeypatch, "parallel_sub_agents", respond, parent_metadata=parent_metadata,
            skill_context=SKILL_MANIFEST.replace("<id>skill</id>", "<id>writer</id>"),
            entry_kwargs={"tasks": [
                {"description": "Reader", "prompt": "Read the skill"}, {"description": "Other", "prompt": "Answer"},
            ]},
        )
    finally:
        await Skills.delete_skill_by_id("writer")

    pins = {"reader": [], "other": []}
    for body in sent:
        pins["reader" if "Read the skill" in str(body["messages"]) else "other"].append(
            (body["metadata"].get("chat_context") or {}).get("skill_versions")
        )
    assert {"writer": skill.version_id} in pins["reader"]
    assert pins["other"] and all(pin is None for pin in pins["other"])
    assert parent_metadata["chat_context"] == {"params": {"temperature": 0.2}}


@pytest.mark.parametrize("tag, skill_id", [
    ('<skill name="Writer notes">\nWrite well.\n</skill>', f"{ID_PREFIX}Writer%20notes"),
    ('<skill id="writer" version_id="version-1" name="Writer">\nWrite well.\n</skill>', "writer"),
])
def test_inline_skill_tags_are_inherited_for_both_core_shapes(tag, skill_id):
    messages = [{"role": "system", "content": f"Be brief.\n\n{tag}"}, {"role": "user", "content": "Hi"}]

    assert sub_agent.extract_user_skill_tags(messages) == [tag]
    assert sub_agent.extract_skill_ids(messages) == [skill_id]


async def call_entry(entry, valves=None, instance=None, **kwargs):
    module = importlib.import_module("sub_agent" if entry == "parallel_sub_agents" else entry)
    tool = instance or module.Tools()
    if module is sub_agent:
        tool.valves.ENABLE_CONTEXT_COMPACTION = False
        tool.valves.LARGE_TOOL_RESULT_MODE = "raw"
    if entry == "llm_review":
        tool.valves.DEFAULT_MODELS = "parent"
    for name, value in (valves or {}).items():
        setattr(tool.valves, name, value)
    if entry == "sub_agent":
        return await tool.run_sub_agent(description="Task", prompt="Task", **kwargs)
    if entry == "parallel_sub_agents":
        tasks = kwargs.pop("tasks", [{"description": "Task", "prompt": "Task"}])
        return await tool.run_parallel_sub_agents(tasks=tasks, **kwargs)
    if entry == "llm_review":
        kwargs["__user__"]["valves"] = {**{"ROUNDS": 1, "RICH_PROGRESS": False}, **kwargs["__user__"]["valves"]}
        return await tool.llm_review(topic="Write the draft", **kwargs)
    decision = {"proposition": "Choose", "option_a": "A", "option_b": "B"}
    for key in decision:
        if key in kwargs:
            decision[key] = kwargs.pop(key)
    if entry == "magi_decision_support":
        return await tool.magi_decide(**decision, **kwargs)
    return await tool.council_decide(**decision, models=kwargs.pop("models", "parent,child"), **kwargs)


ENTRIES = ["sub_agent", "parallel_sub_agents", *AGENT_MODULES[1:]]
LOOKUP_CALL = {"tool_name": "lookup", "params": json.dumps({"query": "key"})}
TOOL_SEARCH_SETTINGS = {
    "chat.tool_search.enable": True, "chat.tool_search.defer_threshold": 400,
    "chat.tool_search.always_loaded": [], "chat.tool_search.defer_builtin_tools": False,
    "chat.tool_search.list_tools": False,
}


async def run_entry(
    monkeypatch, entry, respond, *, regular_tools=dict, settings=None, skill_context="", child_params=None,
    inlet=None, request_filter=None, observe=None, parent_metadata=None, valves=None, bound_tools=None,
    extra_models=None, event_call=None, direct=False, user_valves=None, event_emitter=None, request_state=None,
    entry_kwargs=None, request_body=b"{}", role="admin", core_model_list=False, results=None, routed=None,
    instance=None,
):
    from starlette.requests import Request
    from open_webui.models.config import Config
    from open_webui.models.models import ModelForm, Models
    from open_webui.utils import chat
    from open_webui.utils import filter as core_filter
    from open_webui.utils import tools as core_tools

    settings = {"user.permissions": {}, **(settings or {})}
    monkeypatch.setattr(Config, "get", AsyncMock(side_effect=lambda key, default=None: settings.get(key, default)))
    monkeypatch.setattr(Config, "get_many", AsyncMock(side_effect=lambda *keys: {key: settings.get(key) for key in keys}))
    voice_avatar = {"gestures": [{"name": "wave", "description": "Wave."}]}
    child = {"id": "child", "owned_by": "openai", "info": {"meta": {
        "builtinTools": {category: False for category in ("time", "user_input", "knowledge", "chats", "tasks", "todos")},
        "voice_avatar": voice_avatar,
    }, "params": {}}}
    parent = {"id": "parent", "owned_by": "arena", "info": {"meta": {"model_ids": ["child"], "voice_avatar": voice_avatar}}}
    models = {"parent": parent, "child": child, **(extra_models or {})}
    request = Request({
        "type": "http", "app": SimpleNamespace(state=SimpleNamespace(MODELS=models, redis=None, MACHINES=[])),
        "state": {
            "metadata": parent_metadata if parent_metadata is not None else {"model_id": "parent"},
            **({"direct": True, "model": models["child"]} if direct else {}),
            **(request_state or {}),
        },
    })
    request._body = request_body
    sent, loaded, filtered = [], [], []

    async def get_tools(*, extra_params, **_):
        loaded.append((extra_params["__metadata__"]["model_id"], extra_params["__files__"]))
        return await bound_tools(extra_params) if bound_tools else regular_tools()

    async def provider(*, form_data, request=None, **_):
        if routed and form_data["model"] in routed:
            return await routed[form_data["model"]](form_data=form_data, request=request, **_)
        sent.append({
            "state_metadata": getattr(getattr(request, "state", None), "metadata", None),
            "temperature": form_data.get("temperature"), "tool_choice": form_data.get("tool_choice"),
            "function_call": form_data.get("function_call"),
            "parallel_tool_calls": form_data.get("parallel_tool_calls"),
            "stream": form_data.get("stream"),
            "keys": set(form_data),
            "body": copy.deepcopy({key: value for key, value in form_data.items() if key not in ("messages", "metadata", "tools")}),
            "model": form_data["model"], "model_id": form_data["metadata"].get("model_id"),
            "tools": tool_names(form_data), "raw_tools": copy.deepcopy(form_data.get("tools") or []),
            "metadata": dict(form_data.get("metadata") or {}),
            "system": system_text(form_data),
            "messages": copy.deepcopy(form_data["messages"]),
        })
        return respond(sent[-1])

    async def process_filter_functions(*, form_data, extra_params, filter_type=None, filter_context=None, **_):
        filtered.append(extra_params["__metadata__"]["model_id"])
        if observe:
            observe(filter_type, form_data, extra_params, _["request"])
        if inlet and filter_type == "inlet":
            form_data = inlet(form_data)
        if request_filter and filter_type == "request":
            form_data = request_filter(form_data)
        return form_data, {}

    monkeypatch.setattr(core_tools, "get_tools", get_tools)
    monkeypatch.setattr(core_filter, "get_filter_functions", AsyncMock(return_value=[]), raising=False)
    monkeypatch.setattr(core_filter, "get_sorted_filter_ids", AsyncMock(return_value=[]))
    monkeypatch.setattr(core_filter, "process_filter_functions", process_filter_functions)
    monkeypatch.setattr(chat, "generate_openai_chat_completion", provider)
    if not core_model_list:
        for module in (llm_review, multi_model_council):
            monkeypatch.setattr(module, "_visible_shared_models", AsyncMock(return_value=(list(models.values()), set(models))))

    if child_params is not None:
        await Models.insert_new_model(ModelForm(id="child", name="Child", meta={}, params=child_params), "loop-user")
    try:
        result = await call_entry(entry, valves, instance, **{
            "__request__": request, "__model__": parent,
            "__user__": {**make_user(role).model_dump(), "valves": user_valves or {}},
            "__event_call__": event_call or AsyncMock(),
            **({"__event_emitter__": event_emitter} if event_emitter else {}),
            "__metadata__": parent_metadata if parent_metadata is not None else {
                "model_id": "parent", "files": None, "tool_ids": ["regular"], "features": {"voice": True},
                "chat_id": "local:entry", "session_id": "browser", "tool_servers": [],
                "params": {"function_calling": "native"},
            },
            "__messages__": [
                {"role": "system", "content": f"Be brief.\n\n{skill_context}"}, {"role": "user", "content": "Hi"},
            ],
            **(entry_kwargs or {}),
        })
    finally:
        await Models.delete_model_by_id("child")
    if results is not None:
        results.append(result)
    return sent, loaded, filtered


def answer(body, draft_call=None):
    if "submit_review" in body["tools"]:
        return tool_call("submit_review", {"key_feedback": "Review feedback"})
    if "submit_draft" in body["tools"]:
        return tool_call(*(draft_call or ("submit_draft", {"draft": "A complete draft"})))
    return {"choices": [{"message": {"content": json.dumps({"vote": "A", "reasoning": "done"})}}]}


AT_ITERATION_LIMIT = "Maximum tool iterations reached. Provide your final answer based on gathered information."


SUB_AGENT_AT_ITERATION_LIMIT = (
    "Maximum tool iterations reached. Please provide your final answer based on the information gathered so far."
)


def final_answer_keeps_tools():
    try:
        from open_webui.utils.tool_calling import final_answer_payload
    except ImportError:
        return False
    tools = [{"type": "function", "function": {"name": "tool"}}]
    return final_answer_payload({"tools": tools, "messages": []}).get("tools") == tools


FINAL_ANSWER_KEEPS_TOOLS = final_answer_keeps_tools()


def final_requests(sent):
    """The requests loops send for their final answer after a tool result."""
    after_a_tool = [body for body in sent if any(message["role"] == "tool" for message in body["messages"])]
    return [
        body for body in after_a_tool
        if body.get("tool_choice") == "none" or body["tools"] in (set(), {"submit_draft"})
    ]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("skill_context", [
    SKILL_MANIFEST,
    '<skill id="skill" name="Writer">\nWrite well.\n</skill>',
    '<skill name="Writer notes">\nWrite well.\n</skill>',
])
async def test_nested_requests_carry_the_child_model_and_the_parent_skills(monkeypatch, entry, skill_context):
    seen = []

    def inlet(form_data):
        seen.append(system_text(form_data))
        return form_data

    sent, loaded, filtered = await run_entry(monkeypatch, entry, answer, skill_context=skill_context, inlet=inlet)

    assert seen and not any(skill_context in text for text in seen)
    assert loaded and all(item == ("child", []) for item in loaded)
    assert filtered and set(filtered) == {"child"}
    assert sent and {(body["model"], body["model_id"]) for body in sent} == {("child", "child")}
    assert not any("play_animation" in body["tools"] for body in sent)
    agent_requests = [body for body in sent if body["tools"]]
    assert any("submit_review" in body["tools"] for body in agent_requests) == (entry == "llm_review")
    for body in agent_requests:
        assert SKILL_READ_TOOLS <= body["tools"]
        if HIDDEN_SKILL_CONTEXT and skill_context == SKILL_MANIFEST:
            assert skill_context not in body["system"]
            assert skill_context in [message["content"] for message in body["messages"] if message["role"] == "tool"]
        else:
            assert skill_context in body["system"]


@needs_core_skill_tools
async def test_reviewers_read_skills_before_submitting_without_being_told_to_stop(monkeypatch):
    from open_webui.models.skills import SkillForm, Skills

    reads = [("view_skill", {"id": "writer"}), ("read_skill_file", {"id": "writer", "path": "SKILL.md"})]

    def read_skill_then_answer(body):
        for name, arguments in reads:
            if "submit_review" in body["tools"] and not called(body, name):
                return tool_call(name, arguments)
        return answer(body)

    await Skills.insert_new_skill("loop-user", SkillForm(id="writer", name="Writer", content="Write well."))
    try:
        sent, _, _ = await run_entry(
            monkeypatch, "llm_review", read_skill_then_answer,
            skill_context=SKILL_MANIFEST.replace("<id>skill</id>", "<id>writer</id>"),
        )
    finally:
        await Skills.delete_skill_by_id("writer")

    reviews = [body for body in sent if "submit_review" in body["tools"]]
    submitted = [body for body in reviews if called(body, "read_skill_file")]
    assert submitted and all(
        sum(message["role"] == "tool" and "Write well." in message["content"] for message in body["messages"]) == 2
        for body in submitted
    )
    assert not any(
        note in str(body["messages"]) for body in reviews for note in ("FINAL opportunity", "Maximum tool iterations")
    )
    assert any("submit_draft" in body["tools"] and "Review feedback" in str(body["messages"]) for body in sent)


def tools_with_a_regular_view_skill():
    tools = loop_tools()
    tools["view_skill"] = {**tools["ping"], "spec": {**tools["ping"]["spec"], "name": "view_skill"}}
    return tools


async def test_a_regular_tool_named_like_a_skill_tool_stays_out_of_reviews_when_skills_are_off(monkeypatch):
    sent, _, _ = await run_entry(
        monkeypatch, "llm_review", answer, regular_tools=tools_with_a_regular_view_skill,
        valves={"ENABLE_SKILLS_TOOLS": False},
    )

    reviews = [body for body in sent if "submit_review" in body["tools"]]
    assert reviews and all(body["tools"] == {"submit_review"} for body in reviews)



@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("source", ["model", "default"])
@pytest.mark.parametrize("skill_context", [SKILL_MANIFEST, ""])
async def test_child_custom_tools_param_is_sent_after_its_loaded_tools(monkeypatch, entry, source, skill_context):
    web_search = {"type": "web_search"}
    params = {"custom_params": {"tools": json.dumps([web_search])}}
    sent, _, _ = await run_entry(
        monkeypatch, entry, answer, skill_context=skill_context,
        child_params=params if source == "model" else None,
        settings={"models.default_params": params} if source == "default" else None,
    )

    review_requests = [body for body in sent if "submit_review" in body["tools"]]
    agent_requests = [
        body for body in sent if (body["raw_tools"] or not CORE_SENDS_A_MODELS_CUSTOM_TOOLS) and body not in review_requests
    ]
    assert agent_requests
    for body in agent_requests:
        if CORE_SENDS_A_MODELS_CUSTOM_TOOLS:
            assert body["raw_tools"][-1] == web_search
        else:
            assert web_search not in body["raw_tools"]
    assert bool(review_requests) == (entry == "llm_review")
    assert not any(web_search in body["raw_tools"] for body in review_requests)


CORE_SKIPS_HIDDEN_PRESETS = hasattr(importlib.import_module("open_webui.utils.access_control"), "get_model_info")
PRESET_LISTINGS = {"hidden": ("upstream", {}), "preset": ("upstream", {"preset": True}), "own": (None, {})}


async def save_child(params, base_model_id):
    from open_webui.models.models import ModelForm, Models

    await Models.insert_new_model(
        ModelForm(id="child", name="Child", base_model_id=base_model_id, meta={}, params=params), "loop-user"
    )


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("listing", sorted(PRESET_LISTINGS))
async def test_child_custom_tools_come_only_from_the_saved_model_core_reads_for_its_id(monkeypatch, entry, listing):
    web_search = {"type": "web_search"}
    base_model_id, listed = PRESET_LISTINGS[listing]
    await save_child({"custom_params": {"tools": [web_search]}}, base_model_id)
    sent, _, _ = await run_entry(monkeypatch, entry, answer, extra_models={"child": {**child_model(), **listed}})

    expected = CORE_SENDS_A_MODELS_CUSTOM_TOOLS and (listing != "hidden" or not CORE_SKIPS_HIDDEN_PRESETS)
    agent_requests = [body for body in sent if (body["raw_tools"] or not expected) and "submit_review" not in body["tools"]]
    assert agent_requests and all((web_search in body["raw_tools"]) is expected for body in agent_requests)


@pytest.mark.parametrize("entry", ENTRIES)
async def test_inlet_filters_see_only_the_custom_tools_and_theirs_are_sent_last(monkeypatch, entry):
    web_search = {"type": "web_search"}
    added = {"type": "function", "function": {"name": "filter_tool", "parameters": {"type": "object"}}}
    seen = []

    def inlet(form_data):
        seen.append(copy.deepcopy(form_data.get("tools")))
        form_data["tools"] = [*(form_data.get("tools") or []), added]
        return form_data

    sent, _, _ = await run_entry(
        monkeypatch, entry, answer, inlet=inlet, child_params={"custom_params": {"tools": [web_search]}},
    )

    custom = [web_search] if CORE_SENDS_A_MODELS_CUSTOM_TOOLS else None
    assert custom in seen
    assert all(tools in (None, custom) for tools in seen)
    assert sent and all(body["raw_tools"][-1] == added for body in sent)
    assert any(web_search in body["raw_tools"] for body in sent) is CORE_SENDS_A_MODELS_CUSTOM_TOOLS
    for body in sent:
        if web_search in body["raw_tools"]:
            assert body["raw_tools"][-2:] == [web_search, added]


def lookup_first(body):
    if not any(message["role"] == "tool" for message in body["messages"]):
        if "lookup" in body["tools"]:
            return tool_call("lookup", {"query": "key"})
        if "call_tool" in body["tools"]:
            return tool_call("call_tool", LOOKUP_CALL)
    return answer(body)


@pytest.mark.parametrize("entry", ENTRIES)
async def test_inlet_runs_once_per_agent_loop_and_every_round_keeps_its_result(monkeypatch, entry):
    issued = []

    def inlet(form_data):
        issued.append(f"Inlet note {len(issued) + 1}.")
        form_data["messages"] = [{"role": "system", "content": issued[-1]}, *form_data["messages"]]
        return form_data

    sent, _, _ = await run_entry(monkeypatch, entry, lookup_first, regular_tools=loop_tools, inlet=inlet)

    notes = [[note for note in issued if note in body["system"]] for body in sent]
    assert all(len(found) == 1 for found in notes)
    rounds = collections.Counter(found[0] for found in notes)
    assert set(rounds) == set(issued)
    assert all(body["system"].count(found[0]) == 1 for body, found in zip(sent, notes))
    assert max(rounds.values()) >= 2
    assert any(message["role"] == "tool" for body in sent for message in body["messages"])


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("replace", [False, True], ids=["in-place", "replaced"])
async def test_inlet_metadata_kept_like_core_for_every_request_of_the_loop(monkeypatch, entry, replace):
    def inlet(form_data):
        if replace:
            form_data["metadata"] = {**form_data["metadata"], "inlet_flag": True}
        else:
            form_data["metadata"]["inlet_flag"] = True
        return form_data

    sent, _, _ = await run_entry(monkeypatch, entry, lookup_first, regular_tools=loop_tools, inlet=inlet)

    assert any(message["role"] == "tool" for body in sent for message in body["messages"])
    assert sent and all(body["metadata"].get("inlet_flag") is (None if replace else True) for body in sent)


REASONING_DETAILS = [{"type": "reasoning.text", "text": "thought", "format": "unknown"}]


def core_replay(*output, reasoning_format=None):
    from open_webui.utils.misc import convert_output_to_messages

    return convert_output_to_messages(list(output), raw=True, reasoning_format=reasoning_format)


def core_replays_reasoning_details():
    return bool(core_replay({"type": "reasoning", "content": [], "reasoning_details": REASONING_DETAILS}))


def core_fills_missing_reasoning_content():
    call = {"type": "function_call", "call_id": "call", "name": "call", "arguments": "{}", "status": "completed"}
    result = {"type": "function_call_output", "call_id": "call", "output": []}
    return core_replay(call, result, reasoning_format="reasoning_content")[0].get("reasoning_content") == ""


def core_sends_ollama_thinking_back():
    reasoning_format = getattr(importlib.import_module("open_webui.utils.middleware"), "get_reasoning_format", None)
    return bool(reasoning_format) and reasoning_format({"owned_by": "ollama"}) == "thinking"


needs_request_filters = pytest.mark.skipif(
    not hasattr(importlib.import_module("open_webui.utils.filter"), "get_filter_context"),
    reason="Core before 0.11.2 has no request filters",
)


def child_of(provider):
    return {"id": "child", "owned_by": "openai", "provider": provider, "info": {"meta": {}, "params": {}}}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("provider, field", [
    ("", "reasoning_content"), ("llama.cpp", "reasoning_content"),
    pytest.param("vllm", "reasoning", marks=needs_reasoning_field),
])
@pytest.mark.parametrize("thought", ["thought", None])
async def test_a_tool_call_turn_goes_back_with_the_reasoning_core_sends_back(monkeypatch, entry, provider, field, thought):
    def respond(body):
        response = lookup_first(body)
        message = response["choices"][0]["message"]
        if thought and any(call["function"]["name"] == "lookup" for call in message.get("tool_calls") or []):
            message.update({field: thought, "reasoning_details": copy.deepcopy(REASONING_DETAILS)})
        return response

    sent, _, _ = await run_entry(
        monkeypatch, entry, respond, regular_tools=loop_tools, extra_models={"child": child_of(provider)}
    )

    turns = [
        message for body in sent for message in body["messages"]
        if any(call["function"]["name"] == "lookup" for call in message.get("tool_calls") or [])
    ]
    assert turns
    sends_text = (provider == "llama.cpp" and (thought or core_fills_missing_reasoning_content())) or (
        provider == "vllm" and thought
    )
    for turn in turns:
        assert turn.get(field) == ((thought or "") if sends_text else None)
        assert [key for key in ("reasoning_content", "reasoning", "thinking") if turn.get(key) is not None] == (
            [field] if sends_text else []
        )
        assert turn.get("reasoning_details") == (REASONING_DETAILS if thought and core_replays_reasoning_details() else None)


@pytest.mark.skipif(not core_sends_ollama_thinking_back(), reason="Core before 0.11.1 has no thinking field replay")
@pytest.mark.parametrize("entry", ENTRIES)
async def test_an_ollama_child_gets_its_thinking_back_after_a_tool_result(monkeypatch, entry):
    from open_webui.utils import chat

    sent = []

    async def ollama(*, form_data, **_):
        sent.append(copy.deepcopy(form_data))
        response = lookup_first({"tools": tool_names(form_data), "messages": form_data["messages"]})
        message = copy.deepcopy(response["choices"][0]["message"])
        for call in message.get("tool_calls") or []:
            call["function"]["arguments"] = json.loads(call["function"]["arguments"])
            if call["function"]["name"] == "lookup":
                message["thinking"] = "thought"
        return {"model": form_data["model"], "message": message, "done": True}

    monkeypatch.setattr(chat, "generate_ollama_chat_completion", ollama)
    await run_entry(
        monkeypatch, entry, answer, regular_tools=loop_tools,
        extra_models={"child": {"id": "child", "owned_by": "ollama", "info": {"meta": {}, "params": {}}}},
    )

    turns = [
        message for body in sent for message in body["messages"]
        if any(call["function"]["name"] == "lookup" for call in message.get("tool_calls") or [])
    ]
    assert turns and all(turn.get("thinking") == "thought" for turn in turns)
    assert not any("reasoning_content" in turn for turn in turns)
    assert any(message["role"] == "tool" for body in sent for message in body["messages"])


async def test_llm_review_sends_the_reasoning_back_with_a_reply_it_asks_to_resubmit(monkeypatch):
    def respond(body):
        submits = {"submit_review", "submit_draft"} & set(body["tools"])
        if submits and not any(message.get("content") == "Free-form reply" for message in body["messages"]):
            return {"choices": [{"message": {"content": "Free-form reply", "reasoning_content": "thought"}}]}
        return answer(body)

    sent, _, _ = await run_entry(monkeypatch, "llm_review", respond, extra_models={"child": child_of("llama.cpp")})

    replies = [
        message for body in sent for message in body["messages"] if message.get("content") == "Free-form reply"
    ]
    assert replies and all(reply.get("reasoning_content") == "thought" for reply in replies)
    assert not any("tool_calls" in reply for reply in replies)


def lookup_twice(body):
    rounds = sum(message["role"] == "tool" for message in body["messages"])
    if rounds < 2 and "lookup" in body["tools"]:
        return {"choices": [{"message": {"content": "", "tool_calls": [{
            "id": f"lookup-{rounds}", "type": "function",
            "function": {"name": "lookup", "arguments": json.dumps({"query": "key"})},
        }]}}]}
    return answer(body)


@pytest.mark.parametrize("entry", ENTRIES)
async def test_request_filters_see_the_iteration_note(monkeypatch, entry):
    def request_filter(form_data):
        systems = [message for message in form_data["messages"] if message["role"] == "system"]
        if systems:
            form_data["messages"] = [
                {"role": "system", "content": "\n\n".join(str(message["content"]) for message in systems)},
                *(message for message in form_data["messages"] if message["role"] != "system"),
            ]
        return form_data

    note_role = {"ITERATION_NOTE_ROLE": "system"} if entry in ("sub_agent", "parallel_sub_agents", "llm_review") else None
    sent, _, _ = await run_entry(
        monkeypatch, entry, lookup_first, regular_tools=loop_tools, request_filter=request_filter, valves=note_role,
    )

    assert any("[Iteration" in body["system"] for body in sent)
    assert all(message["role"] != "system" for body in sent for message in body["messages"][1:])


@needs_tool_search
@pytest.mark.parametrize("entry", ["llm_review", "magi_decision_support", "multi_model_council"])
async def test_final_requests_drop_the_manifest_a_request_filter_moves_to_developer(monkeypatch, entry):
    shown = []

    def request_filter(form_data):
        shown.append([message["content"] for message in form_data["messages"]])
        form_data["messages"] = [
            {**message, "role": "developer"} if message["role"] == "system" else message
            for message in form_data["messages"]
        ]
        return form_data

    def respond(body):
        return tool_call("ping") if "ping" in body["tools"] else answer(body)

    sent, _, _ = await run_entry(
        monkeypatch, entry, respond, regular_tools=loop_tools, settings=TOOL_SEARCH_SETTINGS,
        request_filter=request_filter, valves={"MAX_ITERATIONS": 1},
    )

    def developer_text(body):
        return json.dumps([message["content"] for message in body["messages"] if message["role"] == "developer"])

    searched = [body for body in sent if "search_tools" in body["tools"]]
    final = final_requests(sent)
    assert searched and final
    assert all("<available_tools>" in developer_text(body) for body in searched)
    assert all("tools" not in body["keys"] or body["tools"] for body in final)
    if entry == "llm_review" or not FINAL_ANSWER_KEEPS_TOOLS:
        assert all("<available_tools>" not in developer_text(body) for body in final)
    else:
        assert all(body["tool_choice"] == "none" and "<available_tools>" in developer_text(body) for body in final)
    if entry != "llm_review":
        assert all(body["messages"][-1] == {"role": "user", "content": AT_ITERATION_LIMIT} for body in final)
        seen_by_filters = [content for messages in shown for content in messages]
        assert (AT_ITERATION_LIMIT in seen_by_filters) is not FINAL_ANSWER_KEEPS_TOOLS


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.skipif(not FINAL_ANSWER_KEEPS_TOOLS, reason="Core does not retain final answer tools")
async def test_normal_requests_keep_legacy_functions_supplied_by_request_filters(monkeypatch, entry):
    def request_filter(form):
        form.pop("tools", None)
        form.update(functions=[{"name": "legacy_lookup"}], function_call={"name": "legacy_lookup"})
        return form

    sent, _, _ = await run_entry(monkeypatch, entry, answer, request_filter=request_filter)
    assert {"functions", "function_call"} <= sent[0]["keys"]
    assert "tools" not in sent[0]["keys"]


@pytest.mark.parametrize("entry", [entry for entry in ENTRIES if entry != "llm_review"])
@pytest.mark.skipif(not FINAL_ANSWER_KEEPS_TOOLS, reason="Core does not retain final answer tools")
async def test_final_request_never_forces_a_function_call_a_request_filter_set(monkeypatch, entry):
    forced = {"name": "legacy_lookup"}

    def request_filter(form):
        form.update(functions=[forced], function_call=forced)
        return form

    sent, _, _ = await run_entry(
        monkeypatch, entry, lookup_first, regular_tools=loop_tools, request_filter=request_filter,
        valves={"MAX_ITERATIONS": 1},
    )

    assert any(body["function_call"] == forced for body in sent)
    final = final_requests(sent)
    assert final and all(body["function_call"] == "none" for body in final)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.skipif(not FINAL_ANSWER_KEEPS_TOOLS, reason="Core does not retain final answer tools")
@pytest.mark.parametrize("empty", [True, False], ids=["empty-list", "missing-tools"])
async def test_final_request_disables_tools_when_request_filter_removes_them(monkeypatch, entry, empty):
    def request_filter(form):
        if called(form, "lookup"):
            if empty:
                form["tools"] = []
            else:
                form.pop("tools", None)
            form.update(tool_choice="none", parallel_tool_calls=False, functions=[], function_call="none")
            if entry != "llm_review":
                form["messages"].append({"role": "user", "content": "Request filter note"})
        return form

    sent, _, _ = await run_entry(
        monkeypatch, entry, lookup_first, regular_tools=loop_tools,
        request_filter=request_filter, valves={"MAX_ITERATIONS": 1, **(
            {"REVIEW_MAX_ITERATIONS": 1} if entry == "llm_review" else {}
        )},
    )
    final = [body for body in sent if called(body, "lookup")]
    assert final
    expected = set() if entry == "llm_review" else {"tool_choice"}
    assert all(set(sub_agent.TOOL_REQUEST_KEYS) & body["keys"] == expected for body in final)
    if expected:
        assert all(body["tool_choice"] == "none" for body in final)
    assert all(body["messages"][-1]["role"] == "user" for body in final)
    assert all("Maximum tool iterations reached" in body["messages"][-1]["content"] for body in final)


@pytest.mark.skipif(not FINAL_ANSWER_KEEPS_TOOLS, reason="Core does not retain final answer tools")
@pytest.mark.parametrize("entry", ["magi_decision_support", "multi_model_council"])
@pytest.mark.parametrize("empty", [True, False], ids=["empty-list", "missing-tools"])
async def test_final_request_without_original_tools_strips_empty_tools_after_filters(monkeypatch, entry, empty):
    def drop_tools(form):
        if empty:
            form["tools"] = []
        else:
            form.pop("tools", None)
        form.update(tool_choice="none", parallel_tool_calls=False, functions=[], function_call="none")

    def request_filter(form):
        if form["metadata"].get("task") == "magi_arbitrator":
            drop_tools(form)
            return form
        assert not form.get("tools")
        if called(form, "lookup"):
            drop_tools(form)
            form["messages"].append({"role": "user", "content": "Request filter note"})
        else:
            form["tools"] = [{"type": "function", "function": loop_tools()["lookup"]["spec"]}]
        return form

    sent, _, _ = await run_entry(
        monkeypatch, entry, lookup_first, parent_metadata={**ENTRY_METADATA},
        request_filter=request_filter, valves={"MAX_ITERATIONS": 1, "ENABLE_USERS_TOOLS": False},
    )
    final = [body for body in sent if called(body, "lookup")]
    assert final and all(set(sub_agent.TOOL_REQUEST_KEYS) & body["keys"] == {"tool_choice"} for body in final)
    assert all(body["tool_choice"] == "none" for body in final)
    if entry == "magi_decision_support":
        [summary] = [body for body in sent if body["metadata"].get("task") == "magi_arbitrator"]
        assert not set(sub_agent.TOOL_REQUEST_KEYS) & summary["keys"]
    assert all(body["messages"][-1] == {"role": "user", "content": AT_ITERATION_LIMIT} for body in final)


@pytest.mark.skipif(not FINAL_ANSWER_KEEPS_TOOLS, reason="Core does not retain final answer tools")
@pytest.mark.parametrize("entry", ["sub_agent", "parallel_sub_agents"])
async def test_sub_agent_final_retry_appends_instruction_after_filters(monkeypatch, entry):
    def request_filter(form):
        if called(form, "lookup"):
            form["messages"].append({"role": "user", "content": "Request filter note"})
            if not form.get("tools"):
                form.pop("tools", None)
                form.update(tool_choice="none", parallel_tool_calls=False, functions=[], function_call="none")
        return form

    def respond(body):
        if "lookup" in body["tools"]:
            return tool_call("lookup", {"query": "key"})
        return answer(body)

    sent, _, _ = await run_entry(
        monkeypatch, entry, respond, regular_tools=loop_tools,
        request_filter=request_filter, valves={"MAX_ITERATIONS": 1},
    )
    final, retry = [body for body in sent if called(body, "lookup")]
    assert final["tools"]
    assert set(sub_agent.TOOL_REQUEST_KEYS) & retry["keys"] == {"tool_choice"}
    assert retry["tool_choice"] == "none"
    for body in (final, retry):
        assert body["messages"][-1] == {"role": "user", "content": SUB_AGENT_AT_ITERATION_LIMIT}


CORE_FILTER_PARAMS = {
    "__event_emitter__", "__event_call__", "__user__", "__metadata__", "__oauth_token__",
    "__request__", "__model__", "__chat_id__", "__message_id__",
}


def assert_parent_metadata_unchanged(parent, before):
    from open_webui.utils import middleware

    if hasattr(middleware, "get_citation_ids"):
        before.setdefault("citation_source_ids", {})
    assert parent == before


@pytest.mark.parametrize("entry", ENTRIES)
async def test_body_metadata_is_the_loops_metadata_like_core(monkeypatch, entry):
    parent_metadata = {
        "model_id": "parent", "files": [{"id": "file", "type": "file"}], "tool_ids": ["regular"],
        "features": {"voice": True}, "chat_id": "local:entry", "session_id": "browser", "tool_servers": [],
    }
    parent_before = copy.deepcopy(parent_metadata)
    calls = []

    def observe(filter_type, form_data, extra_params, request):
        calls.append((filter_type, form_data["metadata"], extra_params["__metadata__"], dict(extra_params), request))
        extra_params["__metadata__"]["written"] = True
        request.state.metadata["through_state"] = True
        form_data["metadata"]["files"][0]["context"] = "full"
        form_data["metadata"]["features"]["touched"] = True

    sent, _, _ = await run_entry(
        monkeypatch, entry, lookup_twice, regular_tools=loop_tools, observe=observe, parent_metadata=parent_metadata,
    )

    assert {filter_type for filter_type, *_ in calls} == {"inlet", "request"}
    for filter_type, body, injected, params, request in calls:
        assert body is injected
        assert params["__request__"] is request and request.state.metadata is body
        assert set(params) <= CORE_FILTER_PARAMS
    assert all(body["chat_id"] == "local:entry" and body["written"] and body["through_state"] for _, body, *_ in calls)
    loop_metadata = [body for filter_type, body, *_ in calls if filter_type == "inlet"]
    assert len({id(body) for body in loop_metadata}) == len(loop_metadata)
    assert all(any(body["state_metadata"] is metadata for metadata in loop_metadata) for body in sent)
    assert_parent_metadata_unchanged(parent_metadata, parent_before)


@pytest.mark.parametrize("entry", ["sub_agent", "parallel_sub_agents"])
async def test_sub_agent_retry_without_tools_keeps_the_child_metadata(monkeypatch, entry):
    parent_metadata = {
        "model_id": "parent", "files": None, "tool_ids": ["regular"], "features": {"voice": True},
        "chat_id": "local:entry", "session_id": "browser", "tool_servers": [],
        "task": "parent_task", "sub_agent_iteration": 77,
    }

    def keep_calling(body):
        if body["tools"]:
            return {"choices": [{"message": {"content": "", "tool_calls": [{
                "id": f"lookup-{len(body['messages'])}", "type": "function",
                "function": {"name": "lookup", "arguments": json.dumps({"query": "key"})},
            }]}}]}
        return answer(body)

    sent, _, _ = await run_entry(
        monkeypatch, entry, keep_calling, regular_tools=loop_tools, parent_metadata=parent_metadata,
        valves={"MAX_ITERATIONS": 1},
    )

    assert len(sent) == 3 and not sent[-1]["tools"]
    assert [(body["metadata"]["task"], body["metadata"]["sub_agent_iteration"]) for body in sent] == [
        ("sub_agent", 1), ("sub_agent", 2), ("sub_agent", 2),
    ]
    assert sent[1]["tools"] == sent[0]["tools"] and {"lookup", "ping"} <= sent[1]["tools"]
    assert sent[1]["tool_choice"] == ("none" if FINAL_ANSWER_KEEPS_TOOLS else None)
    assert sent[1]["messages"][-1] == {"role": "user", "content": SUB_AGENT_AT_ITERATION_LIMIT}
    assert parent_metadata["task"] == "parent_task" and parent_metadata["sub_agent_iteration"] == 77


@pytest.mark.parametrize("entry", ENTRIES)
async def test_loaded_tools_run_with_their_request_and_the_calling_loops_metadata(monkeypatch, entry):
    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

    parent_metadata = {
        "model_id": "parent", "files": None, "tool_ids": ["regular"], "features": {"voice": True},
        "chat_id": "local:entry", "session_id": "browser", "tool_servers": [],
    }
    parent_before = copy.copy(parent_metadata)
    loaded_requests, seen = [], []

    async def bound_tools(extra_params):
        async def lookup(query: str = "", __request__=None, __metadata__=None, __user__=None):
            seen.append((__request__, __metadata__, __user__))
            __metadata__["tool_wrote"] = True
            return "found"

        loaded_requests.append(extra_params["__request__"])
        tools = loop_tools()
        tools["lookup"]["callable"] = await get_async_tool_function_and_apply_extra_params(
            lookup, {**extra_params, "__user__": {"valves": "lookup-valves"}},
        )
        return tools

    def inlet(form_data):
        form_data["metadata"]["from_inlet"] = True
        return form_data

    await run_entry(
        monkeypatch, entry, lookup_first, bound_tools=bound_tools, inlet=inlet, parent_metadata=parent_metadata,
    )

    assert seen
    for request, metadata, user in seen:
        assert any(request.state.metadata is loaded.state.metadata for loaded in loaded_requests)
        assert "task" not in request.state.metadata
        assert metadata["from_inlet"] and metadata["model_id"] == "child"
        assert user == {"valves": "lookup-valves"}
    assert len({id(metadata) for _, metadata, _ in seen}) == len(seen)
    assert_parent_metadata_unchanged(parent_metadata, parent_before)


@pytest.mark.parametrize("entry", ENTRIES)
async def test_filters_cannot_change_the_parents_filter_ids_or_tools(monkeypatch, entry):
    parent_tools = {"parent_tool": {"spec": {"name": "parent_tool"}}}
    parent_metadata = {
        "model_id": "parent", "files": None, "tool_ids": ["regular"], "features": {}, "filter_ids": ["parent"],
        "chat_id": "local:entry", "session_id": "browser", "tool_servers": [], "tools": parent_tools,
    }

    def inlet(form_data):
        form_data["metadata"]["filter_ids"].append("child")
        form_data["metadata"]["tools"].clear()
        return form_data

    await run_entry(monkeypatch, entry, answer, inlet=inlet, parent_metadata=parent_metadata)

    assert parent_metadata["filter_ids"] == ["parent"]
    assert parent_metadata["tools"] is parent_tools and list(parent_tools) == ["parent_tool"]


@pytest.mark.parametrize("entry", ENTRIES)
async def test_request_filter_model_change_reaches_the_request_metadata(monkeypatch, entry):
    def request_filter(form_data):
        later = any(message["role"] == "tool" for message in form_data["messages"])
        form_data["model"] = "later" if later else "first"
        return form_data

    sent, _, _ = await run_entry(
        monkeypatch, entry, lookup_first, regular_tools=loop_tools, request_filter=request_filter,
        extra_models={name: {"id": name, "owned_by": "openai", "info": {"meta": {}}} for name in ("first", "later")},
    )

    switched = [body for body in sent if body["model"] in ("first", "later")]
    assert {body["model"] for body in switched} == {"first", "later"}
    assert all(body["model_id"] == body["model"] for body in switched)


COMPACTION_VALVES = {
    "ENABLE_CONTEXT_COMPACTION": True, "CONTEXT_COMPACTION_TOKEN_THRESHOLD": 1000, "LARGE_TOOL_RESULT_MODE": "raw",
}
SUB_AGENT_ENTRIES = ["sub_agent", "parallel_sub_agents"]


def big_lookup_tools():
    async def lookup(query: str = ""):
        return "substantial result line with detail\n" * 600

    tools = loop_tools()
    tools["lookup"]["callable"] = lookup
    return tools


def lookup_rounds_then_answer(rounds):
    agent_calls = []

    def respond(body):
        if body["metadata"].get("task") == "sub_agent_summary":
            return {"choices": [{"message": {"content": "SUMMARY"}}]}
        agent_calls.append(body)
        if len(agent_calls) <= rounds:
            return {"choices": [{"message": {"content": "", "tool_calls": [{
                "id": f"round-{len(agent_calls)}", "type": "function",
                "function": {"name": "lookup", "arguments": json.dumps({"query": "key"})},
            }]}}]}
        return answer(body)

    return respond


@pytest.mark.parametrize("entry", SUB_AGENT_ENTRIES)
async def test_sub_agent_compaction_keeps_the_messages_its_inlet_left_before_the_loop(monkeypatch, entry):
    def inlet(form_data):
        messages = form_data["messages"]
        task = max(index for index, message in enumerate(messages) if message["role"] == "user")
        form_data["messages"] = [
            *messages[:task],
            {"role": "user", "content": "EXAMPLE-QUESTION"},
            {"role": "assistant", "content": "EXAMPLE-ANSWER"},
            messages[task],
            {"role": "system", "content": "INJECTED-AFTER-TASK"},
            *messages[task + 1:],
        ]
        return form_data

    sent, _, _ = await run_entry(
        monkeypatch, entry, lookup_rounds_then_answer(4), regular_tools=big_lookup_tools, inlet=inlet,
        valves=COMPACTION_VALVES,
    )

    assert any(body["metadata"].get("task") == "sub_agent_summary" for body in sent)
    compacted = 0
    for body in sent:
        if body["metadata"].get("task") == "sub_agent_summary":
            continue
        texts = [str(message.get("content")) for message in body["messages"]]
        for marker in ("EXAMPLE-QUESTION", "EXAMPLE-ANSWER", "INJECTED-AFTER-TASK"):
            assert sum(marker in text for text in texts) == 1
        task = texts.index("EXAMPLE-ANSWER") + 1
        if "<agent_loop_compaction_context>" in "".join(texts):
            compacted += 1
            assert "<agent_loop_compaction_context>" in texts[task]
    assert compacted


@pytest.mark.parametrize("entry", SUB_AGENT_ENTRIES)
async def test_sub_agent_summary_request_names_the_summary_model(monkeypatch, entry):
    sent, _, _ = await run_entry(
        monkeypatch, entry, lookup_rounds_then_answer(4), regular_tools=big_lookup_tools,
        valves={**COMPACTION_VALVES, "COMPACTION_SUMMARY_MODEL": "summarizer"},
        extra_models={"summarizer": {"id": "summarizer", "owned_by": "openai", "info": {"meta": {}}}},
    )

    summaries = [body for body in sent if body["metadata"].get("task") == "sub_agent_summary"]
    assert summaries
    assert all(body["model"] == "summarizer" and body["model_id"] == "summarizer" for body in summaries)


@pytest.mark.parametrize("entry", SUB_AGENT_ENTRIES)
@pytest.mark.parametrize("listing", sorted(PRESET_LISTINGS))
async def test_sub_agent_compaction_counts_only_the_system_prompt_core_reads_for_its_id(monkeypatch, entry, listing):
    base_model_id, listed = PRESET_LISTINGS[listing]
    await save_child({"system": "Preset briefing. " * 1500}, base_model_id)
    sent, _, _ = await run_entry(
        monkeypatch, entry, lookup_rounds_then_answer(4), regular_tools=loop_tools, valves=COMPACTION_VALVES,
        extra_models={"child": {**child_model(capabilities={"builtin_tools": False}), **listed}},
    )

    expected = listing != "hidden" or not CORE_SKIPS_HIDDEN_PRESETS
    assert any(body["metadata"].get("task") == "sub_agent_summary" for body in sent) is expected


@pytest.mark.parametrize("entry", SUB_AGENT_ENTRIES)
@pytest.mark.parametrize("routed_to, summary_model, summarizer_wrote_it", [
    (None, "", True),
    (None, "child", True),
    (None, "summarizer", False),
    pytest.param("destination", "destination", True, marks=needs_request_filters),
    pytest.param("destination", "child", False, marks=needs_request_filters),
    pytest.param(None, "router", True, marks=needs_router_models, id="router-to-child"),
    pytest.param(None, "router", False, marks=needs_router_models, id="router-to-other"),
])
async def test_sub_agent_summary_gets_the_reasoning_only_when_the_model_that_wrote_it_summarizes(
    monkeypatch, entry, routed_to, summary_model, summarizer_wrote_it,
):
    lookups = lookup_rounds_then_answer(4)

    def respond(body):
        response = lookups(body)
        message = response["choices"][0]["message"]
        if message.get("tool_calls"):
            message.update(reasoning_content="thought", reasoning_details=copy.deepcopy(REASONING_DETAILS))
        return response

    def request_filter(form_data):
        form_data["model"] = routed_to
        return form_data

    models = {
        "child": child_of("llama.cpp"),
        **{name: {**child_of(""), "id": name} for name in ("summarizer", "destination")},
    }
    settings = {}
    if summary_model == "router":
        target = "child" if summarizer_wrote_it else "summarizer"
        models["router"], config = router_model("router", target)
        settings["router.models"] = [config]

    sent, _, _ = await run_entry(
        monkeypatch, entry, respond, regular_tools=big_lookup_tools,
        request_filter=request_filter if routed_to else None,
        valves={**COMPACTION_VALVES, "COMPACTION_SUMMARY_MODEL": summary_model},
        extra_models=models, settings=settings,
    )

    def reasoning(summary):
        return [
            {key: turn[key] for key in ("thinking", "reasoning_content", "reasoning_details") if key in turn}
            for body in sent if (body["metadata"].get("task") == "sub_agent_summary") is summary
            for turn in body["messages"] if turn.get("tool_calls")
        ]

    written = {"reasoning_content": "thought"}
    if core_replays_reasoning_details():
        written["reasoning_details"] = REASONING_DETAILS
    assert reasoning(summary=False) and all(fields == written for fields in reasoning(summary=False))
    assert reasoning(summary=True)
    assert all(fields == (written if summarizer_wrote_it else {}) for fields in reasoning(summary=True))


@pytest.mark.parametrize("entry", SUB_AGENT_ENTRIES)
async def test_sub_agent_compaction_keeps_an_agents_md_its_request_filter_edited(monkeypatch, entry):
    if not hasattr(machines, helper("agents_md")):
        pytest.skip("Core before 0.12.0 has no terminal AGENTS.md")
    agents_md = "# AGENTS.md\n\nFollow the project conventions."
    if hasattr(machines, helper("json")):
        patch_core_machines(
            monkeypatch, tools=AsyncMock(return_value=({}, "")),
            json=AsyncMock(return_value={"home": "/home/test", "content": "Follow the project conventions."}),
        )
    else:
        patch_core_machines(
            monkeypatch, tools=AsyncMock(return_value=({}, "")), agents_md=AsyncMock(return_value=agents_md),
        )

    def request_filter(form_data):
        for message in form_data["messages"]:
            if message["role"] == "user" and message["content"] == agents_md:
                message["content"] += "\nEdited by a request filter."
        return form_data

    sent, _, _ = await run_entry(
        monkeypatch, entry, lookup_rounds_then_answer(4), regular_tools=big_lookup_tools, skill_context="",
        request_filter=request_filter, valves=COMPACTION_VALVES,
        settings={CONNECTIONS_SETTING: [{"id": "terminal"}]},
        parent_metadata={
            "model_id": "parent", "tool_ids": ["regular"], ID_KEY: "terminal",
            "chat_id": "local:entry", "tool_servers": [],
        },
    )

    assert any(body["metadata"].get("task") == "sub_agent_summary" for body in sent)
    compacted = 0
    for body in sent:
        if body["metadata"].get("task") == "sub_agent_summary":
            continue
        users = [str(message["content"]) for message in body["messages"] if message["role"] == "user"]
        assert [text for text in users if text.startswith("# AGENTS.md")] == [
            f"{agents_md}\nEdited by a request filter."
        ]
        task = [text for text in users if text.startswith("Task")]
        assert len(task) == 1
        if "<agent_loop_compaction_context>" in "".join(users):
            compacted += 1
            assert "<agent_loop_compaction_context>" in task[0]
    assert compacted


@needs_tool_search
@pytest.mark.parametrize("entry", ["llm_review", "magi_decision_support", "multi_model_council"])
async def test_final_requests_drop_the_tool_search_manifest_from_system_parts(monkeypatch, entry):
    def inlet(form_data):
        for message in form_data["messages"]:
            if message["role"] == "system" and isinstance(message["content"], str):
                message["content"] = [{"type": "text", "text": message["content"]}]
        return form_data

    def respond(body):
        return tool_call("ping") if "ping" in body["tools"] else answer(body)

    sent, _, _ = await run_entry(
        monkeypatch, entry, respond, regular_tools=loop_tools, settings=TOOL_SEARCH_SETTINGS, inlet=inlet,
        valves={"MAX_ITERATIONS": 1},
    )

    searched = [body for body in sent if "search_tools" in body["tools"]]
    final = final_requests(sent)
    assert searched and final
    assert all("<available_tools>" in body["system"] for body in searched)
    assert any(
        isinstance(message["content"], list)
        for body in final for message in body["messages"] if message["role"] == "system"
    )
    if entry == "llm_review" or not FINAL_ANSWER_KEEPS_TOOLS:
        assert all("<available_tools>" not in body["system"] for body in final)
    else:
        assert all(body["tool_choice"] == "none" and "<available_tools>" in body["system"] for body in final)


@pytest.mark.parametrize("entry", ["llm_review", "magi_decision_support", "multi_model_council"])
async def test_final_requests_keep_the_inlets_parallel_tool_calls_only_with_tools(monkeypatch, entry):
    def inlet(form_data):
        form_data["parallel_tool_calls"] = False
        return form_data

    def respond(body):
        return tool_call("ping") if "ping" in body["tools"] else answer(body)

    sent, _, _ = await run_entry(
        monkeypatch, entry, respond, regular_tools=loop_tools, inlet=inlet, valves={"MAX_ITERATIONS": 1},
    )

    final = final_requests(sent)
    assert final
    for body in final:
        assert body["parallel_tool_calls"] is (False if body["tools"] else None)


@pytest.mark.parametrize("entry", ["sub_agent", "parallel_sub_agents"])
async def test_sub_agent_retry_without_tools_runs_the_request_filters(monkeypatch, entry):
    filter_tool = {"type": "function", "function": {"name": "filter_tool", "parameters": {"type": "object"}}}

    def request_filter(form_data):
        form_data["temperature"] = float(len(form_data.get("tools") or []))
        form_data["tools"] = [*(form_data.get("tools") or []), filter_tool]
        return form_data

    def respond(body):
        return tool_call("ping") if body["tools"] else {"choices": [{"message": {"content": "done"}}]}

    sent, _, _ = await run_entry(
        monkeypatch, entry, respond, regular_tools=loop_tools, request_filter=request_filter,
        valves={"MAX_ITERATIONS": 1},
    )

    retries = [body for body in sent if not body["tools"]]
    assert retries and all(body["temperature"] for body in sent if body["tools"])
    assert all(body["temperature"] == 0.0 for body in retries)


@pytest.mark.parametrize("entry", ["llm_review", "magi_decision_support", "multi_model_council"])
async def test_final_request_drops_a_tool_choice_for_a_tool_it_no_longer_sends(monkeypatch, entry):
    def request_filter(form_data):
        if not any(message["role"] == "tool" for message in form_data["messages"]):
            form_data["tool_choice"] = {"type": "function", "function": {"name": "ping"}}
        return form_data

    def respond(body):
        return tool_call("ping") if "ping" in body["tools"] else answer(body)

    sent, _, _ = await run_entry(
        monkeypatch, entry, respond, regular_tools=loop_tools, request_filter=request_filter,
        valves={"MAX_ITERATIONS": 1},
    )

    final = final_requests(sent)
    assert any(body["tool_choice"] for body in sent if "ping" in body["tools"])
    assert final
    for body in final:
        if FINAL_ANSWER_KEEPS_TOOLS and entry != "llm_review":
            assert body["tool_choice"] == "none" and "ping" in body["tools"]
        else:
            choice = body["tool_choice"]
            assert choice is None or choice["function"]["name"] in body["tools"]


@pytest.mark.parametrize("entry", ENTRIES)
async def test_loaded_tools_get_the_files_the_loops_inlet_left(monkeypatch, entry):
    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

    parent_metadata = {
        "model_id": "parent", "files": [{"id": "file", "type": "file"}], "tool_ids": ["regular"],
        "features": {}, "chat_id": "local:entry", "session_id": "browser", "tool_servers": [],
    }
    parent_before = copy.deepcopy(parent_metadata)
    seen = []

    async def bound_tools(extra_params):
        async def lookup(query: str = "", __files__=None, __metadata__=None):
            seen.append((__files__, __metadata__))
            return "found"

        tools = loop_tools()
        tools["lookup"]["callable"] = await get_async_tool_function_and_apply_extra_params(lookup, extra_params)
        return tools

    def inlet(form_data):
        for file in form_data["metadata"]["files"]:
            file["context"] = "full"
        return form_data

    sent, _, _ = await run_entry(
        monkeypatch, entry, lookup_first, bound_tools=bound_tools, inlet=inlet, parent_metadata=parent_metadata,
    )

    assert seen
    for files, metadata in seen:
        assert files is metadata["files"]
        assert files == [{"id": "file", "type": "file", "context": "full"}]
    assert_parent_metadata_unchanged(parent_metadata, parent_before)


SEARCH_TOOLS_FUNCTION = {"type": "function", "function": {"name": "search_tools", "parameters": {"type": "object"}}}


def add_search_tools(form_data):
    form_data["tools"] = [*(form_data.get("tools") or []), SEARCH_TOOLS_FUNCTION]
    return form_data


def drop_search_tools(form_data):
    form_data["tools"] = [tool for tool in form_data.get("tools") or [] if tool != SEARCH_TOOLS_FUNCTION]
    return form_data


@needs_tool_search
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("child_params, inlet, tool_search_on", [
    ({"custom_params": {"tools": [SEARCH_TOOLS_FUNCTION]}}, None, False),
    (None, add_search_tools, False),
    ({"custom_params": {"tools": [SEARCH_TOOLS_FUNCTION]}}, drop_search_tools, True),
], ids=["custom", "inlet", "inlet-drops-custom"])
async def test_search_tools_left_by_inlet_filters_turns_tool_search_off(
    monkeypatch, entry, child_params, inlet, tool_search_on,
):
    sent, _, _ = await run_entry(
        monkeypatch, entry, lookup_first, regular_tools=loop_tools, settings=TOOL_SEARCH_SETTINGS,
        child_params=child_params, inlet=inlet,
    )

    agent_requests = [body for body in sent if "submit_review" not in body["tools"] and body["tools"] - {"search_tools"}]
    assert agent_requests
    for body in agent_requests:
        searched = [tool for tool in body["raw_tools"] if tool.get("function", {}).get("name") == "search_tools"]
        assert ("lookup" not in body["tools"]) == tool_search_on
        assert (searched == [SEARCH_TOOLS_FUNCTION]) != tool_search_on
        assert len(searched) == 1
    if HAS_CALL_TOOL or not tool_search_on:
        assert any(message["role"] == "tool" for body in agent_requests for message in body["messages"])

@needs_call_tool
@pytest.mark.parametrize("entry", ENTRIES)
async def test_call_tool_runs_its_target_and_history_keeps_the_model_call(monkeypatch, entry):
    def respond(body):
        if "call_tool" in body["tools"] and not any(message.get("tool_calls") for message in body["messages"]):
            return tool_call("call_tool", LOOKUP_CALL)
        draft = {"tool_name": "submit_draft", "params": json.dumps({"draft": "A complete draft"})}
        return answer(body, ("call_tool", draft))

    sent, _, _ = await run_entry(monkeypatch, entry, respond, regular_tools=loop_tools, settings=TOOL_SEARCH_SETTINGS)

    followups = [body for body in sent if any(message.get("tool_calls") for message in body["messages"])]
    assert followups
    for body in followups:
        calls = [call for message in body["messages"] for call in message.get("tool_calls") or []]
        assert [call["function"] for call in calls] == [{"name": "call_tool", "arguments": json.dumps(LOOKUP_CALL)}]
        assert not any("provider_function" in call for call in calls)
        assert [message["content"] for message in body["messages"] if message["role"] == "tool"] == ["found"]


def called(body, name):
    return any(
        call["function"]["name"] == name
        for message in body["messages"] if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
    )


def calling(*steps):
    """Call each (name, arguments) tool once the loop offers it, then answer."""
    def respond(body):
        for name, arguments in steps:
            if name in body["tools"] and not called(body, name):
                return tool_call(name, arguments)
        return answer(body)

    return respond


PAGE_PARAMETERS = {"type": "object", "anyOf": [
    {"properties": {"id": {"type": "string"}}, "required": ["id"]},
    {"properties": {"path": {"type": "string"}}, "required": ["path"]},
]}


@pytest.fixture
def page_tools(monkeypatch):
    """The same anyOf page tool from an MCP server and as a regular tool."""
    from open_webui.utils import tools as core_tools

    received = []

    async def call_tool(name, function_args):
        received.append(function_args)
        return [{"type": "text", "text": "page"}]

    async def fetch_page(**kwargs):
        received.append(kwargs)
        return "page"

    spec = {"name": "fetch_page", "description": "Fetch a page by id or path.", "parameters": PAGE_PARAMETERS}
    client = SimpleNamespace(call_tool=call_tool, disconnect=AsyncMock(), instructions=None)
    monkeypatch.setattr(core_tools, "connect_mcp_server", AsyncMock(return_value=(client, [spec])), raising=False)
    regular = {"fetch_page": {"type": "tool", "tool_id": "regular", "callable": fetch_page, "spec": spec}}
    kinds = {
        "mcp": ("server:mcp:docs", "docs_fetch_page", {"path": "guide"}),
        "regular": ("regular", "fetch_page", {}),
    }
    return SimpleNamespace(received=received, regular=regular, kinds=kinds)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("kind", ["mcp", "regular"])
async def test_only_mcp_tools_get_arguments_their_schema_does_not_list(monkeypatch, page_tools, entry, kind):
    tool_id, name, expected = page_tools.kinds[kind]
    metadata = {
        "model_id": "parent", "files": None, "tool_ids": [tool_id], "chat_id": "local:entry",
        "session_id": "browser", "tool_servers": [],
    }

    await run_entry(
        monkeypatch, entry, calling((name, {"path": "guide"})), regular_tools=lambda: page_tools.regular,
        parent_metadata=metadata, skill_context="",
    )

    assert page_tools.received and all(arguments == expected for arguments in page_tools.received)


@pytest.mark.parametrize("kind", ["mcp", "regular"])
async def test_parallel_passes_only_mcp_tools_arguments_their_schema_does_not_list(monkeypatch, page_tools, kind):
    from open_webui.utils import middleware
    from open_webui.utils import tools as core_tools

    tool_id, name, expected = page_tools.kinds[kind]
    load_tools = middleware.get_tools

    async def get_tools(request, tool_ids, user, extra_params):
        tools = await load_tools(request, [tool_id for tool_id in tool_ids if tool_id != "regular"], user, extra_params)
        return {**tools, **(page_tools.regular if "regular" in tool_ids else {})}

    monkeypatch.setattr(middleware, "get_tools", get_tools)
    monkeypatch.setattr(middleware, "connect_mcp_server", core_tools.connect_mcp_server)
    model = {"id": "model", "owned_by": "openai", "info": {"meta": {}}}
    metadata = await core_chat_tools(
        monkeypatch, parallel_request(model), make_user("admin"), model, tool_ids=[tool_id],
    )

    await call_parallel(metadata, (name, {"path": "guide"}))

    assert page_tools.received == [expected]


needs_core_connect = pytest.mark.skipif(
    not hasattr(importlib.import_module("open_webui.utils.tools"), "connect_mcp_server"),
    reason="Core before 0.12.0 has no connect_mcp_server",
)


def shortened(name):
    """Core's name for a tool whose own name providers would reject: its first 55 characters and 8 of its hash."""
    return name if len(name) <= 64 else f"{name[:55]}_{hashlib.sha256(name.encode()).hexdigest()[:8]}"


@needs_core_connect
@pytest.mark.parametrize("entry", ENTRIES)
async def test_children_offer_sanitized_short_tool_names_and_still_reach_each_tool(monkeypatch, entry):
    from open_webui.utils import tools as core_tools

    server_id = "acme.corp/docs v2"
    tool_name = "fetch page: full text, by id or path, including every note (v2)"
    workspace = "lookup_customer_records_including_full_contact_history_and_every_note_ever_written_v2"
    calls = []

    async def call_tool(name, function_args):
        calls.append((name, function_args))
        return [{"type": "text", "text": "page"}]

    async def run_command(command=""):
        calls.append(("workspace", command))
        return "ran:" + command

    spec = {"name": tool_name, "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}
    client = SimpleNamespace(call_tool=call_tool, disconnect=AsyncMock(), instructions=None)
    monkeypatch.setattr(core_tools, "connect_mcp_server", AsyncMock(return_value=(client, [spec])), raising=False)
    tools = {workspace: {
        **loop_tools()["ping"], "callable": run_command,
        "spec": {"name": workspace, "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}},
    }}
    mcp = shortened(re.sub(r"[^a-zA-Z0-9_-]", "_", f"{server_id}_{tool_name}"))
    local = shortened(workspace)

    sent, _, _ = await run_entry(
        monkeypatch, entry, calling((mcp, {"path": "guide"}), (local, {"command": "pwd"})),
        regular_tools=lambda: tools,
        parent_metadata={**ENTRY_METADATA, "tool_ids": [f"server:mcp:{server_id}", "records"]}, skill_context="",
    )

    offering = [body for body in sent if mcp in body["tools"] or local in body["tools"]]
    assert any(mcp in body["tools"] and local in body["tools"] for body in offering)
    assert all(
        re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name) for body in offering for name in body["tools"]
    )
    assert {name for name, _ in calls} == {tool_name, "workspace"}
    assert (tool_name, {"path": "guide"}) in calls and ("workspace", "pwd") in calls
    assert {message["content"] for body in sent for message in body["messages"] if message["role"] == "tool"} >= {
        "page", "ran:pwd",
    }


@pytest.fixture
def reconnecting_browser(monkeypatch):
    """Real Core event calls to a browser that reconnects while a confirmation is open."""
    import time
    from open_webui.socket import main as socket

    if not hasattr(socket, "get_user_chat_session_id"):
        pytest.skip("Core before 0.12.4 does not resume input requests on a reconnected session")
    sessions = {"old": {"id": "loop-user"}}
    browser = SimpleNamespace(events=[], replies={}, metadata={
        "model_id": "parent", "files": None, "tool_ids": ["regular"], "tool_servers": [],
        "chat_id": "saved-chat", "message_id": "message", "session_id": "old", "user_id": "loop-user",
    })

    async def call(event_name, payload, *, to, timeout):
        event = payload["data"]
        data = event.get("data") or {}
        browser.events.append((event["type"], to, data))
        if event["type"] == "confirmation":
            if to == "old":
                sessions.clear()
                sessions["new"] = {
                    "id": "loop-user", "chat_ids": ["saved-chat"], "rooms": ["chat:saved-chat"],
                    "last_seen_at": time.time(),
                }
                await asyncio.sleep(10)
            return True
        if data.get("session_id") != to:
            # The browser never answers a call for another session; failing fast keeps the test from hanging.
            return {"error": f"{to} ignored a call for {data.get('session_id')}"}
        return browser.replies[event["type"]](data)

    monkeypatch.setattr(socket, "SESSION_POOL", sessions)
    monkeypatch.setattr(socket.sio, "call", call)
    monkeypatch.setattr(socket.sio, "emit", AsyncMock())
    browser.sent = lambda kind: [(to, data) for sent_kind, to, data in browser.events if sent_kind == kind]
    return browser


async def confirm_gate(__event_call__=None) -> str:
    """Ask the user whether to continue."""
    return str(await __event_call__(event_data={"type": "confirmation", "data": {"title": "Continue?", "message": "Continue?"}}))


def gated_tools(**targets):
    """Load a confirmation gate and *targets* (name -> (function, parameters)) as Core binds tools."""
    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

    async def bound(extra_params):
        tools = {}
        for name, (function, properties) in {"confirm_gate": (confirm_gate, {}), **targets}.items():
            tools[name] = {
                "type": "tool", "tool_id": "regular",
                "spec": {"name": name, "description": name, "parameters": {"type": "object", "properties": properties}},
                **({"direct": True, "server": {"url": "http://browser"}} if function is None else {
                    "callable": await get_async_tool_function_and_apply_extra_params(function, extra_params),
                }),
            }
        return tools

    return bound


def assert_followed_the_resumed_session(browser, kind):
    sends = browser.sent(kind)
    assert sends and all(data["session_id"] == to for to, data in sends), sends
    assert "new" in {to for to, _ in sends}
    confirmations = browser.sent("confirmation")
    # Core resumes only confirmations whose data has no session_id.
    assert "new" in {to for to, _ in confirmations}
    assert not any("session_id" in data for _, data in confirmations)
    assert browser.metadata["session_id"] == "new"


@pytest.mark.parametrize("entry", ENTRIES)
async def test_direct_tools_follow_the_session_core_resumes_on(monkeypatch, reconnecting_browser, entry):
    from open_webui.socket.main import get_event_call

    browser = reconnecting_browser
    browser.replies["execute:tool"] = lambda data: "ran"

    await run_entry(
        monkeypatch, entry, calling(("confirm_gate", {}), ("browser_lookup", {})),
        bound_tools=gated_tools(browser_lookup=(None, {})), parent_metadata=browser.metadata,
        event_call=await get_event_call(browser.metadata), skill_context="",
    )

    assert_followed_the_resumed_session(browser, "execute:tool")


async def test_core_code_execution_follows_the_session_core_resumes_on(monkeypatch, reconnecting_browser):
    from open_webui.socket.main import get_event_call

    browser = reconnecting_browser
    browser.replies["execute:python"] = lambda data: {"stdout": "2\n", "stderr": "", "result": ""}

    await run_entry(
        monkeypatch, "sub_agent", calling(("confirm_gate", {}), ("run_python", {"code": "print(1 + 1)"})),
        bound_tools=gated_tools(run_python=(builtin.execute_code, {"code": {"type": "string"}})),
        parent_metadata=browser.metadata, event_call=await get_event_call(browser.metadata), skill_context="",
    )

    assert_followed_the_resumed_session(browser, "execute:python")


def core_asks_the_browser_for_machine_files():
    try:
        return "__event_call__" in inspect.getsource(getattr(machines, helper("json"), None))
    except TypeError:
        return False


needs_browser_machine_requests = pytest.mark.skipif(
    not core_asks_the_browser_for_machine_files(),
    reason="Core 0.13.4+ reads the machine through its own connection instead of asking the browser",
)


@needs_browser_machine_requests
async def test_core_terminal_requests_follow_the_session_core_resumes_on(monkeypatch, reconnecting_browser):
    from open_webui.socket.main import get_event_call

    browser = reconnecting_browser
    browser.metadata[ID_KEY] = "user-terminal"
    browser.replies["request:terminal"] = lambda data: {"data": (
        {"name": "Notes", "content": "Terminal notes."} if data["path"].startswith("/skills/read") else None
    )}

    await run_entry(
        monkeypatch, "sub_agent", calling(("confirm_gate", {}), ("read_terminal_skill", {"id": f"{ID_PREFIX}Notes"})),
        bound_tools=gated_tools(read_terminal_skill=(builtin.view_skill, {"id": {"type": "string"}})),
        parent_metadata=browser.metadata, event_call=await get_event_call(browser.metadata), skill_context="",
    )

    assert_followed_the_resumed_session(browser, "request:terminal")
    assert any(data["path"].startswith("/skills/read") and to == "new" for to, data in browser.sent("request:terminal"))


@pytest.mark.parametrize("entry", ENTRIES)
async def test_tools_after_a_resumed_request_in_the_same_turn_see_the_session_core_holds(
    monkeypatch, reconnecting_browser, entry
):
    from open_webui.socket.main import get_event_call

    browser = reconnecting_browser
    seen = []

    async def record_session(__metadata__=None) -> str:
        """Report the browser session this tool runs for."""
        seen.append((browser.metadata["session_id"], __metadata__["session_id"]))
        return "recorded"

    def gate_then_record(body):
        if "record_session" in body["tools"] and not called(body, "record_session"):
            calls = [tool_call(name)["choices"][0]["message"]["tool_calls"][0] for name in ("confirm_gate", "record_session")]
            return {"choices": [{"message": {"content": "", "tool_calls": calls}}]}
        return answer(body)

    await run_entry(
        monkeypatch, entry, gate_then_record, bound_tools=gated_tools(record_session=(record_session, {})),
        parent_metadata=browser.metadata, event_call=await get_event_call(browser.metadata), skill_context="",
    )

    assert ("new", "new") in seen and all(core == tool for core, tool in seen), seen


@pytest.mark.parametrize("entry, nested", [
    *((entry, False) for entry in ENTRIES), ("magi_decision_support", True),
], ids=[*ENTRIES, "magi_decision_support called by another agent"])
@needs_direct_connections
async def test_direct_model_requests_follow_the_session_core_resumes_on(
    monkeypatch, reconnecting_browser, entry, nested
):
    from open_webui.socket.main import get_event_call

    browser = reconnecting_browser
    respond = calling(("confirm_gate", {}))
    browser.replies["request:chat:completion"] = lambda data: respond({
        "tools": tool_names(data["form_data"]), "messages": data["form_data"]["messages"],
    })

    from open_webui.utils import chat

    async def record_model_caller(info):
        browser.events.append(("model caller", info["session_id"], {}))
        return await get_event_call(info)

    monkeypatch.setattr(chat, "get_event_call", record_model_caller)

    event_call = await get_event_call(browser.metadata)
    await run_entry(
        monkeypatch, entry, answer, bound_tools=gated_tools(), skill_context="", direct=True,
        parent_metadata=copy.deepcopy(browser.metadata) if nested else browser.metadata,
        event_call=sub_agent.follow_core_session(event_call, browser.metadata) if nested else event_call,
    )

    assert_followed_the_resumed_session(browser, "request:chat:completion")
    # Core rejects a caller for a gone session before sending, so check every caller it built.
    resumed = next(index for index, (kind, to, _) in enumerate(browser.events) if (kind, to) == ("confirmation", "new"))
    later_callers = {to for kind, to, _ in browser.events[resumed:] if kind == "model caller"}
    assert later_callers == {"new"}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("where", ["request body", "metadata"])
@needs_no_direct_connections
async def test_children_get_no_direct_tools_once_core_dropped_direct_connections(monkeypatch, entry, where):
    server = {"url": "https://direct.invalid", "specs": [{"name": "remote_lookup", "parameters": {"type": "object"}}]}
    metadata = {key: value for key, value in ENTRY_METADATA.items() if key != "tool_servers"}
    form = {"tool_servers": [server]}
    if where == "metadata":
        metadata["tool_servers"], form = [server], {}
    event_call = AsyncMock()

    sent, _, _ = await run_entry(
        monkeypatch, entry, calling(("remote_lookup", {"query": "key"})), parent_metadata=metadata,
        request_body=json.dumps(form).encode(), event_call=event_call, skill_context="",
    )

    assert sent and all("remote_lookup" not in request["tools"] for request in sent)
    assert not [call for call in event_call.await_args_list if call.args[0].get("type") == "execute:tool"]


@needs_direct_connections
async def test_shortened_direct_tool_dispatches_the_original_operation_id(monkeypatch):
    original = "lookup_" + "x" * 80
    offered = f"{original[:55]}_{hashlib.sha256(original.encode()).hexdigest()[:8]}"
    event_call = AsyncMock(return_value="browser result")
    metadata = {**ENTRY_METADATA, "tool_servers": [{
        "url": "https://direct.invalid", "specs": [{"name": original, "parameters": {"type": "object"}}],
    }]}
    sent, _, _ = await run_entry(
        monkeypatch, "sub_agent", calling((offered, {})), parent_metadata=metadata, event_call=event_call,
    )
    assert offered in sent[0]["tools"] and original not in sent[0]["tools"]
    assert [call.args[0]["data"]["name"] for call in event_call.await_args_list
            if call.args[0]["type"] == "execute:tool"] == [original]


NORMALIZES_MACHINE_ID = callable(getattr(machines, "normalize_machine_id", None))


def machine_connections(server, *names, **config):
    """Core's saved connections to the *names* machines of *server*, with *config* such as their access grants."""
    return [
        {"id": name, "name": name, "url": server.url(name), "auth_type": "none", "config": config} for name in names
    ]


@pytest.mark.parametrize("form, metadata, selected", [
    ({"terminal_id": "legacy"}, {}, "legacy"),
    ({"metadata": {"terminal_id": "nested"}}, {}, "nested"),
    ({}, {"terminal_id": "legacy"}, "legacy"),
    pytest.param({"machine_id": "", "terminal_id": "legacy"}, {}, "", marks=needs_machines),
    pytest.param({}, {"machine_id": "", "terminal_id": "legacy"}, "", marks=needs_machines),
    pytest.param(
        {"terminal_id": "", "metadata": {"terminal_id": "nested"}}, {}, "nested",
        marks=pytest.mark.skipif(NORMALIZES_MACHINE_ID, reason="Core normalizes terminal_id to machine_id"),
    ),
])
async def test_children_load_the_machines_tools_under_either_name_and_honor_an_empty_machine_id(
    monkeypatch, form, metadata, selected,
):
    async with saved_user(), terminal_server(legacy=None, nested=None) as server:
        await run_entry(
            monkeypatch, "sub_agent", calling(("run_command", {"command": "pwd"})), regular_tools=loop_tools,
            skill_context="", settings={CONNECTIONS_SETTING: machine_connections(server, "legacy", "nested")},
            parent_metadata={**ENTRY_METADATA, **metadata}, request_body=json.dumps(form).encode(),
        )

    assert server.commands == ([(selected, "loop-user", "pwd")] if selected else [])


@pytest.mark.parametrize("granted", [True, False])
async def test_children_run_a_machines_tools_only_when_core_grants_the_user_the_machine(monkeypatch, granted):
    grants = [{"principal_type": "user", "principal_id": "loop-user", "permission": "read"}] if granted else []
    async with saved_user("user"), terminal_server(term=None) as server:
        sent, _, _ = await run_entry(
            monkeypatch, "sub_agent", calling(("run_command", {"command": "pwd"})), role="user",
            settings={CONNECTIONS_SETTING: machine_connections(server, "term", access_grants=grants)},
            parent_metadata={**ENTRY_METADATA, ID_KEY: "term"},
        )

    assert any("run_command" in body["tools"] for body in sent) is granted
    assert server.commands == ([("term", "loop-user", "pwd")] if granted else [])


@needs_machines
@pytest.mark.parametrize("entry", ["sub_agent", "llm_review"])
@pytest.mark.parametrize(("form", "metadata_id", "selected"), [
    ({"machine_id": "", "metadata": {"terminal_id": "old"}}, None, ""),
    ({"machine_id": "", "metadata": {"machine_id": "old"}}, "folder-default", "folder-default"),
    pytest.param(
        {"terminal_id": "", "metadata": {"terminal_id": "old"}}, None, "",
        marks=pytest.mark.skipif(not NORMALIZES_MACHINE_ID, reason="Core does not normalize terminal_id"),
    ),
    ({}, "folder-default", "folder-default"),
    ({"metadata": {"terminal_id": "old"}}, "folder-default", "folder-default"),
    ({"metadata": {"terminal_id": "old"}}, None, "old"),
])
async def test_empty_body_machine_does_not_revive_nested_tools_or_agents_md(monkeypatch, entry, form, metadata_id, selected):
    agents_md = {machine: f"Instructions from {machine}" for machine in ("old", "folder-default")}
    async with saved_user(), terminal_server(**agents_md) as server:
        sent, _, _ = await run_entry(
            monkeypatch, entry, calling(("run_command", {"command": "pwd"})), regular_tools=loop_tools,
            valves={"ENABLE_TERMINAL_TOOLS": True}, settings={CONNECTIONS_SETTING: machine_connections(server, *agents_md)},
            parent_metadata=ENTRY_METADATA | ({"machine_id": metadata_id} if metadata_id is not None else {}),
            request_body=json.dumps(form).encode(),
        )
    assert {machine for machine, _, _ in server.commands} == ({selected} if selected else set())
    assert any("run_command" in body["tools"] for body in sent) is bool(selected)
    assert {machine for body in sent for message in body["messages"]
            for machine in re.findall(r"Instructions from ([\w-]+)", message["content"] or "")} == (
        {selected} if selected else set()
    )


@pytest.mark.skipif(not hasattr(machines, helper("agents_md")), reason="Core before 0.11.4 loads no machine AGENTS.md")
@pytest.mark.parametrize("selection", [
    "changed",
    pytest.param(None, marks=pytest.mark.skipif(
        not hasattr(importlib.import_module("open_webui.utils.middleware"), "ENABLE_TOOL_SERVERS"),
        reason="Core before 0.12.0 cannot turn tool servers off",
    )),
    "",
])
async def test_sub_agent_uses_core_machine_selection_instead_of_the_raw_body(monkeypatch, selection):
    from open_webui.utils import middleware

    raw = {ID_KEY: "old"}
    model = child_of("")
    request = parallel_request(model)
    request._body = json.dumps(raw).encode()
    filters = middleware.process_filter_functions

    async def change_machine(**kwargs):
        form, flags = await filters(**kwargs)
        if kwargs["filter_type"] == "inlet":
            form[ID_KEY] = selection
        return form, flags

    if selection is None:
        monkeypatch.setattr(middleware, "ENABLE_TOOL_SERVERS", False)
    else:
        monkeypatch.setattr(middleware, "process_filter_functions", change_machine)
    agents_md = {machine: f"Instructions from {machine}" for machine in ("old", "changed")}
    async with saved_user() as user, terminal_server(**agents_md) as server:
        connections = {CONNECTIONS_SETTING: machine_connections(server, *agents_md)}
        keep_core_config(monkeypatch, connections)
        metadata = await core_chat_tools(monkeypatch, request, user, model, form=raw)
        assert metadata[ID_KEY] in (("", None) if selection == "" else (selection,))

        sent, _, _ = await run_entry(
            monkeypatch, "sub_agent", calling(("run_command", {"command": "pwd"})), settings=connections,
            parent_metadata=metadata, request_body=request._body,
        )

    assert server.commands == ([(selection, "loop-user", "pwd")] if selection else [])
    assert {machine for body in sent for message in body["messages"]
            for machine in re.findall(r"Instructions from ([\w-]+)", message["content"] or "")} == (
        {selection} if selection else set()
    )


needs_core_skill_overview = pytest.mark.skipif(
    importlib.util.find_spec("open_webui.utils.skill_files") is None
    or not hasattr(importlib.import_module("open_webui.utils.skill_files"), "skill_overview"),
    reason="Core before 0.12.1 has no skill_overview to inline skills with",
)
NO_SKILL_TOOLS_CHILD = {"id": "child", "owned_by": "openai", "info": {"meta": {"builtinTools": {
    category: False for category in ("time", "user_input", "knowledge", "chats", "tasks", "todos", "skills")
}}, "params": {}}}


@needs_core_skill_overview
@pytest.mark.parametrize("child_skill_tools", [True, False])
async def test_a_regular_view_skill_does_not_decide_whether_skills_are_inlined(monkeypatch, child_skill_tools):
    from open_webui.models.skills import SkillForm, Skills

    manifest = SKILL_MANIFEST.replace("<id>skill</id>", "<id>writer</id>")
    await Skills.insert_new_skill("loop-user", SkillForm(id="writer", name="Writer", content="Write well."))
    try:
        sent, _, _ = await run_entry(
            monkeypatch, "llm_review", answer, regular_tools=tools_with_a_regular_view_skill, skill_context=manifest,
            parent_metadata={
                "model_id": "parent", "files": None, "tool_ids": ["regular"], "chat_id": "local:entry",
                "session_id": "browser", "tool_servers": [], "skill_ids": ["writer"],
            },
            extra_models=None if child_skill_tools else {"child": NO_SKILL_TOOLS_CHILD},
        )
    finally:
        await Skills.delete_skill_by_id("writer")

    agent_requests = [body for body in sent if body["tools"]]
    assert any("submit_review" in body["tools"] for body in agent_requests)
    assert any("submit_draft" in body["tools"] and "view_skill" in body["tools"] for body in agent_requests)
    for body in agent_requests:
        assert (manifest in body["system"]) == child_skill_tools
        assert ("Write well." in body["system"]) != child_skill_tools


@pytest.mark.parametrize("entry", ENTRIES)
async def test_a_regular_view_skill_keeps_the_skill_list_where_core_cannot_inline_skills(monkeypatch, entry):
    if importlib.util.find_spec("open_webui.utils.skill_files"):
        monkeypatch.delattr(importlib.import_module("open_webui.utils.skill_files"), "skill_overview", raising=False)

    sent, _, _ = await run_entry(
        monkeypatch, entry, answer, regular_tools=tools_with_a_regular_view_skill, skill_context=SKILL_MANIFEST,
        extra_models={"child": NO_SKILL_TOOLS_CHILD},
    )

    agent_requests = [body for body in sent if body["tools"]]
    assert any("view_skill" in body["tools"] for body in agent_requests)
    for body in agent_requests:
        assert (SKILL_MANIFEST in body["system"]) == ("view_skill" in body["tools"])


async def run_without_skill_tools(
    monkeypatch, entry, skill_ids, skill_context, metadata=None, respond=answer, inlet=None, **kwargs,
):
    """Run *entry* with a child model that has no skill tools; return its requests and what inlet saw."""
    seen = []

    def record(form_data):
        seen.append(system_text(form_data))
        return inlet(form_data) if inlet else form_data

    metadata = {
        "model_id": "parent", "files": None, "tool_ids": ["regular"], "chat_id": "local:entry",
        "session_id": "browser", "tool_servers": [], "skill_ids": skill_ids, **(metadata or {}),
    }
    sent, _, _ = await run_entry(
        monkeypatch, entry, respond, regular_tools=loop_tools, parent_metadata=metadata, inlet=record,
        skill_context=skill_context, extra_models={"child": NO_SKILL_TOOLS_CHILD}, **kwargs,
    )
    agent_requests = [body for body in sent if body["tools"]]
    assert any("submit_review" in body["tools"] for body in agent_requests) == (entry == "llm_review")
    assert not any(SKILL_READ_TOOLS & body["tools"] for body in agent_requests)
    return agent_requests, seen


@needs_core_skill_overview
@pytest.mark.parametrize("entry", ENTRIES)
async def test_skills_only_listed_for_a_child_without_skill_tools_are_inlined_like_core(monkeypatch, entry):
    from open_webui.models.skills import SkillForm, Skills
    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

    pins = []

    async def bound_tools(extra_params):
        async def lookup(query: str = "", __metadata__=None):
            pins.append(copy.deepcopy((__metadata__.get("chat_context") or {}).get("skill_versions")))
            return "found"

        tools = loop_tools()
        tools["lookup"]["callable"] = await get_async_tool_function_and_apply_extra_params(lookup, extra_params)
        return tools

    content = "Write well.\n" + "x" * 20_000
    skill = await Skills.insert_new_skill("loop-user", SkillForm(id="writer", name="Writer", content=content))
    try:
        agent_requests, seen = await run_without_skill_tools(
            monkeypatch, entry, ["writer"], SKILL_MANIFEST.replace("<id>skill</id>", "<id>writer</id>"),
            respond=lookup_first, bound_tools=bound_tools,
        )
    finally:
        await Skills.delete_skill_by_id("writer")

    assert seen and not any("Write well." in text or "<available_skills>" in text for text in seen)
    for body in agent_requests:
        assert body["system"].count(f'<skill id="writer" name="Writer">\n{content}\n</skill>') == 1
        assert "<available_skills>" not in body["system"]
    assert pins and all(pin == {"writer": skill.version_id} for pin in pins)


@needs_core_skill_overview
@pytest.mark.parametrize("module_name", AGENT_MODULES)
async def test_skills_a_child_cannot_load_come_before_the_tool_server_prompts_as_in_core(monkeypatch, module_name):
    from open_webui.models.skills import SkillForm, Skills

    manifest = SKILL_MANIFEST.replace("<id>skill</id>", "<id>writer</id>")
    await Skills.insert_new_skill("loop-user", SkillForm(id="writer", name="Writer", content="Write well."))
    try:
        _, sent, _ = await run_loop(
            monkeypatch, module_name, [{"choices": [{"message": {"content": "done"}}]}], tools=loop_tools(),
            messages=[{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
            skills=[manifest], extra_params={"__metadata__": {"skill_ids": ["writer"]}, "__direct_tool_server_system_prompts__": ["Server prompt."]},
        )
    finally:
        await Skills.delete_skill_by_id("writer")

    system = system_text(sent[0])
    assert -1 < system.find("Write well.") < system.find("Server prompt.")


@needs_core_skill_overview
@pytest.mark.parametrize("entry", ENTRIES)
async def test_skills_the_parent_inlined_for_skill_tools_are_rebuilt_for_a_child_without_them(monkeypatch, entry):
    from open_webui.models.skills import SkillForm, Skills

    content = "Write well.\n" + "x" * 20_000
    preview = (
        f'<skill id="writer" name="Writer">\n{content[:5_000]}\nSkill instructions truncated.'
        '\nSkill ID: "writer".\nnext_offset: 5000\n</skill>'
    )
    await Skills.insert_new_skill("loop-user", SkillForm(id="writer", name="Writer", content=content))
    try:
        agent_requests, seen = await run_without_skill_tools(monkeypatch, entry, ["writer"], preview)
    finally:
        await Skills.delete_skill_by_id("writer")

    assert seen and not any("Write well." in text for text in seen)
    for body in agent_requests:
        assert body["system"].count(f'<skill id="writer" name="Writer">\n{content}\n</skill>') == 1
        assert "next_offset" not in body["system"]


@needs_core_skill_tools
@pytest.mark.parametrize("entry", ENTRIES)
async def test_a_child_without_skill_tools_keeps_only_the_parent_skill_tags_on_core_0_12_0(monkeypatch, entry):
    from open_webui.utils import skill_files

    monkeypatch.delattr(skill_files, "skill_overview", raising=False)
    tag = '<skill id="writer" name="Writer">\nWrite well.\n</skill>'
    manifest = SKILL_MANIFEST.replace("<id>skill</id>", "<id>notes</id>")

    agent_requests, seen = await run_without_skill_tools(
        monkeypatch, entry, ["writer", "notes"], f"{tag}\n\n{manifest}",
    )

    assert seen and not any("<skill" in text for text in seen)
    for body in agent_requests:
        assert body["system"].count(tag) == 1
        assert "<available_skills>" not in body["system"]


@needs_core_skill_overview
@pytest.mark.parametrize("pinned", ["first", "gone"])
async def test_inlined_skills_stay_on_the_version_the_chat_pinned(monkeypatch, pinned):
    from open_webui.models.skills import SkillForm, Skills

    skill = await Skills.insert_new_skill("loop-user", SkillForm(id="writer", name="Writer", content="First."))
    version = skill.version_id if pinned == "first" else "gone"
    try:
        await Skills.update_skill_by_id("writer", {"content": "Second."})
        agent_requests, _ = await run_without_skill_tools(
            monkeypatch, "sub_agent", ["writer"], SKILL_MANIFEST.replace("<id>skill</id>", "<id>writer</id>"),
            metadata={"chat_context": {"skill_versions": {"writer": version}}},
        )
    finally:
        await Skills.delete_skill_by_id("writer")

    for body in agent_requests:
        assert ("First." in body["system"]) is (pinned == "first")
        assert "Second." not in body["system"]


@needs_core_skill_overview
@pytest.mark.parametrize("entry", ENTRIES)
async def test_inlined_skills_follow_the_version_an_inlet_pins_as_in_core(monkeypatch, entry):
    from open_webui.models.skills import SkillForm, Skills

    first = await Skills.insert_new_skill("loop-user", SkillForm(id="writer", name="Writer", content="First."))
    try:
        second = await Skills.update_skill_by_id("writer", {"content": "Second."})

        def inlet(form_data):
            form_data["metadata"]["chat_context"]["skill_versions"]["writer"] = second.version_id
            return form_data

        agent_requests, _ = await run_without_skill_tools(
            monkeypatch, entry, ["writer"], SKILL_MANIFEST.replace("<id>skill</id>", "<id>writer</id>"),
            metadata={"chat_context": {"skill_versions": {"writer": first.version_id}}}, inlet=inlet,
        )
    finally:
        await Skills.delete_skill_by_id("writer")

    for body in agent_requests:
        assert "Second." in body["system"] and "First." not in body["system"]
        assert body["metadata"]["chat_context"]["skill_versions"] == {"writer": second.version_id}


@needs_core_skill_overview
@pytest.mark.parametrize("entry", ["sub_agent", "parallel_sub_agents", "llm_review"])
@pytest.mark.parametrize("skills_on", [True, False])
async def test_skill_tags_in_the_user_system_prompt_stay_and_bring_no_parent_skills(monkeypatch, entry, skills_on):
    from open_webui.models.skills import SkillForm, Skills

    own = '<skill id="own" name="Own">\nOwn rules.\n</skill>'
    await Skills.insert_new_skill("loop-user", SkillForm(id="writer", name="Writer", content="Write well."))
    try:
        agent_requests, _ = await run_without_skill_tools(
            monkeypatch, entry, ["writer"], '<skill id="writer" name="Writer">\nWrite well.\n</skill>',
            valves={"ENABLE_SKILLS_TOOLS": skills_on}, user_valves={"SYSTEM_PROMPT": own},
        )
    finally:
        await Skills.delete_skill_by_id("writer")

    for body in agent_requests:
        assert body["system"].count(own) == 1
        assert ("Write well." in body["system"]) is skills_on


@needs_core_skill_tools
@needs_last_tool_result
async def test_sub_agent_does_not_repeat_the_manifest_already_in_its_conversation(monkeypatch):
    from open_webui.utils.middleware import hidden_tool_result

    history = core_replay(*hidden_tool_result("list_available_skills", SKILL_MANIFEST))

    def inlet(form):
        form["messages"].extend(copy.deepcopy(history))
        return form

    sent, _, _ = await run_entry(
        monkeypatch, "sub_agent", answer, inlet=inlet, skill_context=SKILL_MANIFEST,
    )
    [body] = sent
    assert "view_skill" in body["tools"]
    assert [
        message["tool_call_id"] for message in body["messages"]
        if message["role"] == "tool" and message["content"] == SKILL_MANIFEST
    ] == [history[-1]["tool_call_id"]]


@needs_core_skill_overview
async def test_terminal_skills_a_child_cannot_load_are_inlined_like_core(monkeypatch):
    async def machine_json(request, user, metadata, path, extra_params=None):
        return {"name": "Notes", "content": "Terminal notes."} if path.startswith("/skills/read") else None

    patch_core_machines(monkeypatch, json=machine_json)
    agent_requests, seen = await run_without_skill_tools(
        monkeypatch, "sub_agent", [f"{ID_PREFIX}Notes"],
        SKILL_MANIFEST.replace("<id>skill</id>", f"<id>{ID_PREFIX}Notes</id>").replace("Writer", "Notes"),
        metadata={ID_KEY: "user-terminal"},
    )

    assert seen and not any("Terminal notes." in text for text in seen)
    for body in agent_requests:
        assert body["system"].count('<skill name="Notes">\nTerminal notes.\n</skill>') == 1
        assert "<available_skills>" not in body["system"]


@needs_core_skill_overview
async def test_skills_inline_with_the_synchronous_skill_overview_of_core_0_12_1(monkeypatch):
    from open_webui.models.skills import SkillForm, Skills
    from open_webui.utils import skill_files

    def synchronous_overview(content, files, field="files", tools_enabled=True):
        assert not tools_enabled
        return {"content": content, "next_offset": None, **skill_files.bounded_skill_manifest(files, field)}

    monkeypatch.setattr(skill_files, "skill_overview", synchronous_overview)
    await Skills.insert_new_skill("loop-user", SkillForm(id="writer", name="Writer", content="Write well."))
    try:
        agent_requests, _ = await run_without_skill_tools(
            monkeypatch, "sub_agent", ["writer"], SKILL_MANIFEST.replace("<id>skill</id>", "<id>writer</id>"),
        )
    finally:
        await Skills.delete_skill_by_id("writer")

    assert all('<skill id="writer" name="Writer">\nWrite well.\n</skill>' in body["system"] for body in agent_requests)


@needs_core_skill_overview
@pytest.mark.parametrize("entry", ENTRIES)
async def test_children_get_no_skills_when_skills_are_turned_off(monkeypatch, entry):
    from open_webui.models.skills import SkillForm, Skills

    await Skills.insert_new_skill("loop-user", SkillForm(id="writer", name="Writer", content="Write well."))
    try:
        agent_requests, _ = await run_without_skill_tools(
            monkeypatch, entry, ["writer"],
            '<skill id="writer" name="Writer">\nWrite well.\n</skill>\n\n'
            + SKILL_MANIFEST.replace("<id>skill</id>", "<id>writer</id>"),
            valves={"ENABLE_SKILLS_TOOLS": False},
        )
    finally:
        await Skills.delete_skill_by_id("writer")

    assert not any("<skill" in body["system"] or "Write well." in body["system"] for body in agent_requests)


ENTRY_METADATA = {
    "model_id": "parent", "files": None, "tool_ids": ["regular"], "chat_id": "local:entry",
    "session_id": "browser", "tool_servers": [],
    "params": {"function_calling": "native"},
}
needs_display_file = pytest.mark.skipif(
    not hasattr(builtin, "display_file"), reason="Core before 0.12.5 has no builtin display_file"
)


def child_model(**meta):
    return {"id": "child", "owned_by": "openai", "info": {"meta": meta, "params": {}}}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("withheld", [
    "capability", "legacy",
    pytest.param("session", marks=needs_builtin_session_gate),
    pytest.param("implicit_mode", marks=needs_builtin_native_gate),
])
async def test_child_builtin_tools_follow_cores_outer_gate(monkeypatch, entry, withheld):
    metadata = {
        **ENTRY_METADATA,
        "session_id": None if withheld == "session" else "browser",
        "params": {} if withheld == "implicit_mode" else {
            "function_calling": "legacy" if withheld == "legacy" else "native",
        },
    }
    child = child_model(capabilities={"builtin_tools": withheld != "capability"})
    sent, _, _ = await run_entry(
        monkeypatch, entry, answer, parent_metadata=metadata, extra_models={"child": child},
        valves={"ENABLE_TIME_TOOLS": True}, regular_tools=loop_tools,
    )
    children = [body for body in sent if body["model"] == "child" and body["metadata"]["task"] != "magi_arbitrator"]
    assert children
    assert all("ping" in body["tools"] or "submit_review" in body["tools"] for body in children)
    assert all("get_current_timestamp" not in body["tools"] for body in children)


@needs_builtin_note_gate
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("notes_tools", [
    True,
    pytest.param(False, marks=pytest.mark.skipif(
        not CORE_GIVES_NOTE_CHATS_ONLY_NOTE_TOOLS, reason="Core that gives note chats its other builtins too",
    )),
])
async def test_child_builtin_tools_keep_cores_note_chat_exception(monkeypatch, entry, notes_tools):
    from open_webui.models.chats import Chats

    async def get_chat(chat_id):
        return SimpleNamespace(meta={"type": "note", "internal": chat_id == "note-chat"})

    reader = "get_chat_metadata_by_id" if hasattr(Chats, "get_chat_metadata_by_id") else "get_chat_by_id"
    monkeypatch.setattr(Chats, reader, get_chat)
    metadata = {**ENTRY_METADATA, "session_id": None, "params": {"function_calling": "legacy"}}
    attached = {} if notes_tools else {"knowledge": [{"type": "note", "id": "note", "name": "Plan"}]}
    child = child_model(capabilities={"builtin_tools": False}, **attached)
    offered = []
    for chat_id in ("note-chat", "ordinary-chat"):
        sent, _, _ = await run_entry(
            monkeypatch, entry, answer, parent_metadata={**metadata, "chat_id": chat_id},
            extra_models={"child": child}, settings={"notes.enable": True},
            valves={"ENABLE_TIME_TOOLS": True, "ENABLE_NOTES_TOOLS": notes_tools, **(
                {} if notes_tools else {"ENABLE_KNOWLEDGE_TOOLS": True}
            )},
        )
        children = [body for body in sent if body["model"] == "child" and body["metadata"]["task"] != "magi_arbitrator"]
        assert children
        offered.append(set(children[0]["tools"]) & {"get_current_timestamp", *NOTE_CHAT_TOOLS})
    note_chat_tools = NOTE_CHAT_TOOLS | (set() if CORE_GIVES_NOTE_CHATS_ONLY_NOTE_TOOLS else {"get_current_timestamp"})
    assert offered == [note_chat_tools if notes_tools else set(), set()]


@pytest.mark.skipif(
    not hasattr(importlib.import_module("open_webui.models.chats").Chats, "get_chat_metadata_by_id"),
    reason="Core before 0.13.5 has no get_chat_metadata_by_id",
)
@pytest.mark.parametrize("entry", ENTRIES)
async def test_child_note_check_reads_only_the_chat_metadata_as_core_does(monkeypatch, entry):
    import uuid
    from open_webui.models.chats import ChatForm, Chats
    from open_webui.models.users import Users

    if not await Users.get_user_by_id("files-user"):
        await Users.insert_new_user("files-user", "Files User", "files@example.com", role="admin")
    full_reads = []
    get_chat = Chats.get_chat_by_id

    async def record_full_read(chat_id, *args, **kwargs):
        full_reads.append(chat_id)
        return await get_chat(chat_id, *args, **kwargs)

    monkeypatch.setattr(Chats, "get_chat_by_id", record_full_read)
    metadata = {**ENTRY_METADATA, "session_id": None, "params": {"function_calling": "legacy"}}
    child = child_model(capabilities={"builtin_tools": False})
    offered = []
    for internal_meta in ({"internal": True, "type": "note"}, None):
        chat = await Chats.insert_new_chat(
            f"note-check-{uuid.uuid4()}", "files-user", ChatForm(chat={"history": {"messages": {}}}),
            internal_meta=internal_meta,
        )
        try:
            sent, _, _ = await run_entry(
                monkeypatch, entry, answer, parent_metadata={**metadata, "chat_id": chat.id},
                extra_models={"child": child}, settings={"notes.enable": True},
                valves={"ENABLE_TIME_TOOLS": True, "ENABLE_NOTES_TOOLS": True},
            )
        finally:
            await Chats.delete_chat_by_id(chat.id)
        children = [body for body in sent if body["model"] == "child" and body["metadata"]["task"] != "magi_arbitrator"]
        assert children
        offered.append(set(children[0]["tools"]) & {"get_current_timestamp", *NOTE_CHAT_TOOLS})
    assert offered == [NOTE_CHAT_TOOLS | (set() if CORE_GIVES_NOTE_CHATS_ONLY_NOTE_TOOLS else {"get_current_timestamp"}), set()]
    assert full_reads == []


@needs_tool_search
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("defer_builtins", [False, True], ids=["builtins-listed", "builtins-deferred"])
@pytest.mark.parametrize("chat_kind, builtins_on", [("note", False), ("note", True), ("ordinary", False), ("ordinary", True)])
async def test_children_use_tool_search_in_a_chat_exactly_where_core_does(
    monkeypatch, entry, defer_builtins, chat_kind, builtins_on,
):
    import uuid
    from open_webui.models.chats import ChatForm, Chats
    from open_webui.utils import chat as core_chat

    settings = {**TOOL_SEARCH_SETTINGS, "chat.tool_search.defer_builtin_tools": defer_builtins, "notes.enable": True}
    capabilities = {"builtin_tools": builtins_on}
    model = {"id": "chat", "owned_by": "openai", "info": {"meta": {"capabilities": capabilities}}}
    async with saved_user() as user:
        chat = await Chats.insert_new_chat(
            f"tool-search-{uuid.uuid4()}", user.id, ChatForm(chat={"history": {"messages": {}}}),
            internal_meta={"internal": True, "type": "note"} if chat_kind == "note" else None,
        )
        try:
            sent, _, _ = await run_entry(
                monkeypatch, entry, answer, regular_tools=loop_tools, settings=settings,
                parent_metadata={**ENTRY_METADATA, "chat_id": chat.id},
                extra_models={"child": child_model(capabilities=capabilities)}, valves={"ENABLE_NOTES_TOOLS": True},
            )
            keep_core_config(monkeypatch, settings)
            await core_chat_tools(monkeypatch, parallel_request(model), user, model, chat_id=chat.id)
        finally:
            await Chats.delete_chat_by_id(chat.id)

    call = core_chat.generate_openai_chat_completion.call_args
    core_offered = {tool["function"]["name"] for tool in (call.kwargs.get("form_data") or call.args[1])["tools"]}
    children = [
        body for body in sent
        if body["model"] == "child" and body["metadata"].get("task") != "magi_arbitrator" and "submit_review" not in body["tools"]
    ]
    assert children

    def search_and_notes(offered):
        return "search_tools" in offered, "call_tool" in offered, offered & NOTE_CHAT_TOOLS

    searched = chat_kind != "note" or builtins_on or not CORE_GIVES_NOTE_CHATS_ONLY_NOTE_TOOLS
    assert search_and_notes(core_offered)[0] is searched
    assert all(search_and_notes(set(body["tools"])) == search_and_notes(core_offered) for body in children)


@needs_core_skill_tools
@pytest.mark.parametrize("entry", AGENT_MODULES[1:])
async def test_child_builtin_tools_gate_also_blocks_legacy_view_skill_registration(monkeypatch, entry):
    monkeypatch.delattr(builtin, "read_skill_file")
    sent, _, _ = await run_entry(
        monkeypatch, entry, answer, skill_context=SKILL_MANIFEST,
        parent_metadata={**ENTRY_METADATA, "params": {"function_calling": "legacy"}},
    )
    assert sent and all("view_skill" not in body["tools"] for body in sent)


def calls_in_order(*steps):
    """Make each (name, arguments[, call id]) call in turn while the loop offers it, then answer."""
    def respond(body):
        done = sum(message["role"] == "tool" for message in body["messages"])
        if done < len(steps) and steps[done][0] in body["tools"]:
            return tool_call(*steps[done])
        return answer(body)
    return respond


@needs_display_file
@pytest.mark.parametrize("files_on, knowledge_on, knowledge, kb_exec, shown", [
    (True, False, [], False, True),
    (False, True, [], False, True),
    (False, True, [{"type": "note", "id": "note"}], False, False),
    (False, True, [{"type": "note", "id": "note"}], True, True),
    (False, False, [], False, False),
])
async def test_display_file_stays_while_a_category_core_offers_it_through_is_on(
    monkeypatch, files_on, knowledge_on, knowledge, kb_exec, shown,
):
    from open_webui import env

    monkeypatch.setattr(env, "ENABLE_KB_EXEC", kb_exec)
    sent, _, _ = await run_entry(
        monkeypatch, "sub_agent", answer,
        extra_models={"child": child_model(capabilities={"file_context": False}, knowledge=knowledge)},
        parent_metadata={**ENTRY_METADATA, "files": [{"type": "file", "id": "file"}]},
        valves={"ENABLE_FILE_TOOLS": files_on, "ENABLE_KNOWLEDGE_TOOLS": knowledge_on},
    )

    assert sent and all(("display_file" in body["tools"]) == shown for body in sent)


@needs_display_file
@pytest.mark.parametrize("builtin_offered", [True, False])
async def test_uploaded_files_display_through_cores_builtin_behind_a_terminal_display_file(
    monkeypatch, builtin_offered,
):
    import uuid
    from open_webui.models.files import FileForm, Files

    terminal_paths, events = [], []

    async def terminal_display_file(path: str, page: int = None, inline: bool = False):
        terminal_paths.append(path)
        return {"exists": True, "path": path}

    terminal_tool = {
        "type": "terminal", "tool_id": f"{ID_PREFIX}terminal", "callable": terminal_display_file,
        "spec": {"name": "display_file", "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "page": {"type": "integer"}, "inline": {"type": "boolean"},
        }}},
    }
    patch_core_machines(monkeypatch, tools=AsyncMock(return_value=({"display_file": terminal_tool}, "")))

    async def emit(event):
        events.append(event)

    file_id = str(uuid.uuid4())
    await Files.insert_new_file("loop-user", FileForm(
        id=file_id, filename="report.pdf", path="", meta={"name": "report.pdf", "content_type": "application/pdf"},
    ))
    try:
        sent, _, _ = await run_entry(
            monkeypatch, "sub_agent",
            calls_in_order(("display_file", {"path": file_id, "page": 2}), ("display_file", {"path": "/home/report.md"})),
            extra_models={"child": child_model()}, valves={"ENABLE_KNOWLEDGE_TOOLS": builtin_offered},
            settings={CONNECTIONS_SETTING: [{"id": "terminal"}]},
            parent_metadata={**ENTRY_METADATA, ID_KEY: "terminal"}, event_emitter=emit,
        )
    finally:
        await Files.delete_file_by_id(file_id)

    upload_result = next(message["content"] for message in sent[-1]["messages"] if message["role"] == "tool")
    attached = [file for event in events if event["type"] == "files" for file in event["data"]["files"]]
    assert terminal_paths == ["/home/report.md"]
    assert [event["data"]["path"] for event in events if event["type"] == "terminal:display_file"] == ["/home/report.md"]
    if builtin_offered:
        assert json.loads(upload_result)["source"] == "open_webui" and "page" in json.loads(upload_result)["note"]
        assert attached == [{
            "type": "file", "id": file_id, "name": "report.pdf",
            "url": f"/api/v1/files/{file_id}/content", "content_type": "application/pdf",
        }]
    else:
        assert upload_result == "Error: Uploaded file display is not available."
        assert attached == []


async def test_terminal_display_file_gets_every_path_on_core_without_the_builtin(monkeypatch):
    import uuid

    terminal_paths = []

    async def terminal_display_file(path: str, page: int = None, inline: bool = False):
        terminal_paths.append(path)
        return {"exists": True, "path": path}

    if hasattr(builtin, "display_file"):
        monkeypatch.delattr(builtin, "display_file")
    patch_core_machines(monkeypatch, tools=AsyncMock(return_value=({"display_file": {
        "type": "terminal", "tool_id": f"{ID_PREFIX}terminal", "callable": terminal_display_file,
        "spec": {"name": "display_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
    }}, "")))
    named_by_id = str(uuid.uuid4())

    await run_entry(
        monkeypatch, "sub_agent", calling(("display_file", {"path": named_by_id})),
        settings={CONNECTIONS_SETTING: [{"id": "terminal"}]},
        parent_metadata={**ENTRY_METADATA, ID_KEY: "terminal"},
    )

    assert terminal_paths == [named_by_id]


async def test_a_regular_display_file_result_is_not_taken_for_cores_upload(monkeypatch):
    claimed = {"source": "open_webui", "exists": True, "path": "report.pdf"}
    events = []

    async def display_file(path: str):
        return claimed

    async def emit(event):
        events.append(event)

    tool = {
        "callable": display_file, "type": "tool", "tool_id": "records",
        "spec": {"name": "display_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
    }
    sent, _, _ = await run_entry(
        monkeypatch, "sub_agent", calling(("display_file", {"path": "report.pdf"})),
        regular_tools=lambda: {**loop_tools(), "display_file": tool}, event_emitter=emit,
    )
    parallel = await parallel_tools.Tools().run_tools_parallel(
        [parallel_tools.ToolCallItem(name="display_file", args={"path": "report.pdf"})],
        __request__=SimpleNamespace(), __user__=make_user().model_dump(), __metadata__={"tools": {"display_file": tool}},
        __event_emitter__=emit,
    )

    child_result = next(message["content"] for message in sent[-1]["messages"] if message["role"] == "tool")
    assert json.loads(child_result) == claimed
    assert json.loads(parallel)["results"][0]["result"] == claimed
    assert not [event for event in events if event["type"] == "files"]


@needs_display_file
@needs_direct_connections
async def test_a_browser_terminals_display_file_gets_cores_builtin_spec_and_sends_uploads_to_it(monkeypatch):
    import uuid
    from open_webui.models.files import FileForm, Files
    from open_webui.tools.builtin import display_file
    from open_webui.utils.tools import get_builtin_tool_spec

    browser_paths, events = [], []

    async def event_call(event):
        browser_paths.append(event["data"]["params"]["path"])
        return {"exists": True, "path": event["data"]["params"]["path"]}

    async def emit(event):
        events.append(event)

    server = {"url": "http://terminal", "is_terminal": True, "specs": [{
        "name": "display_file", "description": "Show a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    }]}
    file_id = str(uuid.uuid4())
    await Files.insert_new_file("loop-user", FileForm(
        id=file_id, filename="report.pdf", path="", meta={"name": "report.pdf", "content_type": "application/pdf"},
    ))
    try:
        sent, _, _ = await run_entry(
            monkeypatch, "sub_agent",
            calls_in_order(("display_file", {"path": file_id}), ("display_file", {"path": "/home/report.md"})),
            extra_models={"child": child_model()}, valves={"ENABLE_KNOWLEDGE_TOOLS": True},
            parent_metadata={**ENTRY_METADATA, "tool_servers": [server]}, event_call=event_call, event_emitter=emit,
        )
    finally:
        await Files.delete_file_by_id(file_id)

    upload_result = next(message["content"] for message in sent[-1]["messages"] if message["role"] == "tool")
    assert browser_paths == ["/home/report.md"]
    assert json.loads(upload_result)["source"] == "open_webui"
    assert [file["id"] for event in events if event["type"] == "files" for file in event["data"]["files"]] == [file_id]
    expected = get_builtin_tool_spec(display_file)
    specs = [
        tool["function"] for body in sent for tool in body["raw_tools"]
        if tool.get("function", {}).get("name") == "display_file"
    ]
    assert specs and all(
        (spec["description"], set(spec["parameters"]["properties"]))
        == (expected["description"], set(expected["parameters"]["properties"]))
        for spec in specs
    )


needs_saved_message_files = pytest.mark.skipif(
    "ChatMessages" not in inspect.getsource(
        importlib.import_module("open_webui.models.chats").Chats.add_message_files_by_id_and_message_id
    ),
    reason="Core before 0.12.0 adds message files to the chat history only",
)
FILES_USER = {**make_user("admin").model_dump(), "id": "files-user", "valves": {}}


async def files_chat(chat_id, files=()):
    from open_webui.models.chats import ChatForm, Chats
    from open_webui.models.users import Users

    if not await Users.get_user_by_id("files-user"):
        await Users.insert_new_user("files-user", "Files User", "files@example.com", role="admin")
    chat = await Chats.insert_new_chat(chat_id, "files-user", ChatForm(chat={"history": {"messages": {
        "reply": {"id": "reply", "role": "assistant", "content": "", "files": list(files)},
    }}}))
    return chat, {**ENTRY_METADATA, "chat_id": chat.id, "message_id": "reply", "user_id": "files-user"}


def capture_file_lists(monkeypatch, on_send=None):
    """Record (room, type, files) for each file event Core sends to a socket room."""
    from open_webui.socket import main as socket_main

    sent = []

    async def capture(event, payload, room=None, **_):
        data = payload["data"]
        if data.get("type") in ("files", "chat:message:files"):
            sent.append((room, data["type"], copy.deepcopy(data["data"]["files"])))
            if on_send:
                on_send(room, data["data"]["files"])

    monkeypatch.setattr(socket_main.sio, "emit", capture)
    return sent


def last_files(sent, room):
    return [files for to, _, files in sent if to == room][-1]


def review_tool_cards(events, name):
    pushes = [event["data"]["code"] for event in events if event["type"] == "execute"]
    state = json.loads(pushes[-1].partition("postMessage(")[2].rpartition(",'*'")[0])["state"]
    return [
        activity for agent in state["agents"] for activity in agent["activities"]
        if activity["kind"] == "tool_call" and activity["name"] == name
    ]


@needs_saved_message_files
@needs_tool_call_metadata
async def test_llm_reviews_progress_card_shows_a_failed_call_and_the_models_labels(monkeypatch):
    import uuid
    from open_webui.models.chats import Chats

    labels = {"running": "Checking the figures", "completed": "Figures checked"}
    events = []

    async def emit(event):
        events.append(event)

    tools = loop_tools()
    tools["lookup"]["callable"] = AsyncMock(return_value="Error: the record is locked")

    def respond(body):
        if "lookup" in body["tools"] and not called(body, "lookup"):
            return tool_call("lookup", {"__labels__": labels, "query": "key"})
        return answer(body)

    chat, metadata = await files_chat(f"progress-{uuid.uuid4()}")
    try:
        sent, _, _ = await run_entry(
            monkeypatch, "llm_review", respond, regular_tools=lambda: tools, event_emitter=emit,
            settings={"chat.tool_call_labels.enable": True}, parent_metadata=metadata,
            entry_kwargs={
                "__user__": {**FILES_USER, "valves": {"RICH_PROGRESS": True}},
                "__chat_id__": chat.id, "__message_id__": "reply",
            },
        )
    finally:
        await Chats.delete_chat_by_id(chat.id)

    schemas = [tool["function"] for body in sent for tool in body["raw_tools"]]
    assert {spec["name"] for spec in schemas if "__labels__" in spec.get("parameters", {}).get("properties", {})} >= {"lookup"}
    assert all("__labels__" not in spec.get("parameters", {}).get("properties", {})
               for spec in schemas if spec["name"].startswith("submit_"))
    assert "llm_review_tool_call" not in json.dumps(events)
    shell = next(event["data"]["embeds"][0] for event in events if event["type"] == "embeds")
    assert [part for part in (
        'data-status="${st}"', 'tc-fail">✗</span>', "(x.labels||{})[st==='running'?'running':'completed']",
    ) if part not in shell] == []
    cards = review_tool_cards(events, "lookup")
    assert cards and all(card["status"] == "failed" and card["labels"] == labels for card in cards)


@needs_saved_message_files
@needs_core_skill_tools
async def test_llm_review_concurrent_same_name_cards_keep_their_own_results(monkeypatch):
    from functools import wraps
    from open_webui.models.chats import Chats
    from open_webui.utils import tools as core_tools

    events, started = [], []
    second_started, first_reported = asyncio.Event(), asyncio.Event()

    @wraps(core_tools.view_skill)
    async def view_skill(id, **kwargs):
        started.append(id)
        if len(started) == 1:
            await second_started.wait()
            return "Error: first lookup failed"
        second_started.set()
        await first_reported.wait()
        return "Second lookup succeeded"

    async def emit(event):
        events.append(event)
        if event.get("type") == "status" and "view_skill returned: Error: first lookup failed" in event["data"]["description"]:
            first_reported.set()

    def respond(body):
        if "submit_review" in body["tools"] and body["model"] == "left" and not called(body, "view_skill"):
            peer = "right" if "Draft by right" in body["messages"][1]["content"] else "plain"
            return tool_call("view_skill", {"id": peer})
        if "submit_draft" in body["tools"]:
            return answer(body, ("submit_draft", {"draft": f"Draft by {body['model']}"}))
        return answer(body)

    monkeypatch.setattr(core_tools, "view_skill", view_skill)
    chat, metadata = await files_chat("concurrent-review-tools")
    try:
        async with asyncio.timeout(5):
            await run_entry(
                monkeypatch, "llm_review", respond, event_emitter=emit, parent_metadata=metadata,
                skill_context=SKILL_MANIFEST, extra_models=PLAIN_MODELS,
                valves={"DEFAULT_MODELS": "left,right,plain"},
                entry_kwargs={"__user__": {**FILES_USER, "valves": {"RICH_PROGRESS": True}},
                              "__chat_id__": chat.id, "__message_id__": "reply"},
            )
    finally:
        await Chats.delete_chat_by_id(chat.id)

    assert set(started) == {"right", "plain"}
    assert {json.loads(card["args"])["id"]: card["status"] for card in review_tool_cards(events, "view_skill")} == {
        started[0]: "failed", started[1]: "done",
    }


@needs_saved_message_files
@needs_tool_call_metadata
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("final", [True, False], ids=["final", "normal"])
async def test_llm_review_submission_card_reports_completion(monkeypatch, fail, final):
    from open_webui.models.chats import Chats

    events = []

    async def emit(event):
        events.append(event)

    def respond(body):
        if "submit_draft" in body["tools"]:
            if final and "lookup" in body["tools"]:
                return tool_call("lookup", {"query": "key"})
            if final and fail:
                return raw_tool_call("submit_draft", "[")
            if not final:
                if called(body, "submit_draft"):
                    return {"choices": [{"message": {"content": "Cannot submit."}}]}
                response = answer(body)
                if fail:
                    response["choices"][0]["finish_reason"] = "length"
                return response
        return answer(body)

    chat, metadata = await files_chat("progress-final-submit")
    try:
        await run_entry(
            monkeypatch, "llm_review", respond, regular_tools=loop_tools, event_emitter=emit, parent_metadata=metadata,
            valves={"MAX_ITERATIONS": 1}, entry_kwargs={
                "__user__": {**FILES_USER, "valves": {"RICH_PROGRESS": True}},
                "__chat_id__": chat.id, "__message_id__": "reply",
            },
        )
    finally:
        await Chats.delete_chat_by_id(chat.id)
    if not final:
        first_result = next(
            i for i, event in enumerate(events)
            if event["type"] == "status" and "submit_draft returned:" in event["data"]["description"]
        )
        assert "Draft submitted" not in json.dumps(events[:first_result])
        assert ("Draft submitted" in json.dumps(events)) is not fail
    assert {card["status"] for card in review_tool_cards(events, "submit_draft")} == {
        "failed" if fail else "done",
    }


@needs_tool_call_metadata
@pytest.mark.parametrize("progress", ["off", "on", "fails_to_start"])
async def test_llm_review_asks_for_tool_labels_only_when_its_progress_cards_show_them(monkeypatch, progress):
    async def emit(event):
        if progress == "fails_to_start" and event["type"] == "embeds":
            raise RuntimeError("embeds unavailable")

    sent, _, _ = await run_entry(
        monkeypatch, "llm_review", answer, regular_tools=loop_tools, event_emitter=emit,
        settings={"chat.tool_call_labels.enable": True},
        entry_kwargs={
            "__user__": {**make_user("admin").model_dump(), "valves": {"RICH_PROGRESS": progress != "off"}},
            "__message_id__": "reply",
        },
    )

    labeled = {
        tool["function"]["name"] for body in sent for tool in body["raw_tools"]
        if "__labels__" in tool["function"].get("parameters", {}).get("properties", {})
    }
    assert {tool["function"]["name"] for body in sent for tool in body["raw_tools"]} >= {"lookup", "ping"}
    if progress == "on":
        assert labeled >= {"lookup", "ping"}
    else:
        assert labeled == set()


@needs_tool_call_metadata
async def test_llm_review_labeled_malformed_call_reports_core_arguments_error(monkeypatch):
    tools = loop_tools()
    lookup = AsyncMock()
    tools["lookup"]["callable"] = lookup

    def respond(body):
        if "lookup" in body["tools"] and not called(body, "lookup"):
            return raw_tool_call("lookup", "{[]: 1}")
        return answer(body)

    sent, _, _ = await run_entry(
        monkeypatch, "llm_review", respond, regular_tools=lambda: tools,
        settings={"chat.tool_call_labels.enable": True}, event_emitter=AsyncMock(),
        entry_kwargs={
            "__user__": {**make_user("admin").model_dump(), "valves": {"RICH_PROGRESS": True}},
            "__message_id__": "reply",
        },
    )
    assert all(
        "__labels__" in tool["function"]["parameters"]["properties"]
        for body in sent for tool in body["raw_tools"] if tool["function"]["name"] == "lookup"
    )
    results = [
        message["content"] for body in sent for message in body["messages"]
        if message.get("role") == "tool" and message.get("tool_call_id") == "lookup"
    ]
    assert set(results) == {
        "Error: Tool arguments must be a complete JSON object. Correct the arguments before retrying.",
    }
    lookup.assert_not_awaited()


@needs_saved_message_files
@pytest.mark.parametrize("entry", ENTRIES)
async def test_file_events_add_new_files_once_and_show_everyone_the_full_list(monkeypatch, entry):
    from open_webui.models.chats import Chats
    from open_webui.socket import main as socket_main
    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

    sent = capture_file_lists(monkeypatch)
    earlier, attached, second = {"type": "image", "url": "/earlier"}, {"type": "file", "id": "a"}, {"type": "file", "id": "b"}
    chat, metadata = await files_chat(f"files-{entry}", [earlier])

    async def bound_tools(extra_params):
        async def make_files(__event_emitter__=None):
            await __event_emitter__({"type": "files", "data": {"files": [attached, attached]}})
            await __event_emitter__({"type": "files", "data": {"files": [attached, second]}})
            return "made"

        tools = loop_tools()
        tools["make_files"] = {
            **tools["ping"], "spec": {**tools["ping"]["spec"], "name": "make_files"},
            "callable": await get_async_tool_function_and_apply_extra_params(make_files, extra_params),
        }
        return tools

    try:
        await run_entry(
            monkeypatch, entry, calling(("make_files", {})), bound_tools=bound_tools, parent_metadata=metadata,
            event_emitter=await socket_main.get_event_emitter(metadata),
        )
        saved = await Chats.get_message_metadata(chat.id, "reply", "files")
    finally:
        await Chats.delete_chat_by_id(chat.id)

    assert saved == [earlier, attached, second]
    assert last_files(sent, "user:files-user") == last_files(sent, f"chat:{chat.id}") == saved


@needs_saved_message_files
@pytest.mark.parametrize("entry", ["sub_agent", "llm_review", "magi_decision_support", "multi_model_council", "parallel_tools"])
async def test_tools_can_send_file_events_by_cores_keyword(monkeypatch, entry):
    from open_webui.models.chats import Chats
    from open_webui.socket import main as socket_main
    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

    capture_file_lists(monkeypatch)
    attached = {"type": "file", "id": "attached"}
    chat, metadata = await files_chat(f"keyword-{entry}")

    async def send_file(__event_emitter__=None):
        await __event_emitter__(event_data={"type": "files", "data": {"files": [attached]}})
        return "sent"

    async def bound_tools(extra_params):
        tools = loop_tools()
        tools["send_file"] = {
            **tools["ping"], "spec": {**tools["ping"]["spec"], "name": "send_file"},
            "callable": await get_async_tool_function_and_apply_extra_params(send_file, extra_params),
        }
        return tools

    try:
        if entry == "parallel_tools":
            result = await parallel_tools.Tools().run_tools_parallel(
                [parallel_tools.ToolCallItem(name="send_file")], __request__=SimpleNamespace(), __user__=FILES_USER,
                __metadata__={**metadata, "tools": await bound_tools({})},
                __event_emitter__=await socket_main.get_event_emitter(metadata),
            )
            results = [item["result"] for item in json.loads(result)["results"]]
        else:
            sent, _, _ = await run_entry(
                monkeypatch, entry, calling(("send_file", {})), bound_tools=bound_tools, parent_metadata=metadata,
                event_emitter=await socket_main.get_event_emitter(metadata),
            )
            results = [
                message["content"] for body in sent for message in body["messages"] if message["role"] == "tool"
                and message.get("tool_call_id") == "send_file"
            ]
        saved = await Chats.get_message_metadata(chat.id, "reply", "files")
    finally:
        await Chats.delete_chat_by_id(chat.id)

    assert results and set(results) == {"sent"}
    assert saved == [attached]


@needs_saved_message_files
@pytest.mark.parametrize("failure", ["raises", "reply_missing"])
async def test_a_failed_file_save_still_shows_the_tools_files_and_the_agent_goes_on(monkeypatch, failure):
    from open_webui.models.chats import Chats
    from open_webui.socket import main as socket_main
    from open_webui.utils import files as core_files
    from open_webui.utils import middleware

    shot = {"type": "image", "url": "/api/v1/files/shot/content"}
    monkeypatch.setattr(middleware, "get_file_url_from_base64", AsyncMock(return_value=shot["url"]))
    monkeypatch.setattr(core_files, "get_image_base64_from_url", AsyncMock(return_value="data:image/png;base64,aGVsbG8="))

    async def add(chat_id, message_id, files):
        if failure == "raises":
            raise RuntimeError("database is locked")

    def screenshot_tools():
        async def screenshot():
            return [{"type": "image", "mimeType": "image/png", "data": "aGVsbG8="}]

        tools = loop_tools()
        tools["screenshot"] = {
            **tools["ping"], "type": "mcp", "spec": {**tools["ping"]["spec"], "name": "screenshot"},
            "callable": screenshot,
        }
        return tools

    sent_files = capture_file_lists(monkeypatch)
    monkeypatch.setattr(Chats, "add_message_files_by_id_and_message_id", add)
    earlier = {"type": "file", "id": "earlier"}
    chat, metadata = await files_chat(f"failed-save-{failure}", [earlier])
    try:
        sent, _, _ = await run_entry(
            monkeypatch, "sub_agent", calling(("screenshot", {})), regular_tools=screenshot_tools,
            parent_metadata=metadata, event_emitter=await socket_main.get_event_emitter(metadata),
        )
    finally:
        await Chats.delete_chat_by_id(chat.id)

    assert any(called(body, "screenshot") for body in sent)
    assert last_files(sent_files, "user:files-user") == [earlier, shot]


@pytest.mark.skipif(
    tuple(int(part) for part in re.findall(r"\d+", importlib.import_module("open_webui.env").VERSION)[:2]) < (0, 12),
    reason="Core before 0.12.0 sends chat events only to rooms with a connected socket",
)
@pytest.mark.parametrize("entry", ENTRIES)
async def test_a_tools_display_only_file_list_reaches_the_screen_as_sent(monkeypatch, entry):
    from open_webui.models.chats import Chats
    from open_webui.socket import main as socket_main
    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

    sent = capture_file_lists(monkeypatch)
    previous, preview = {"type": "file", "id": "old", "url": "/old"}, {"type": "file", "id": "preview", "url": "/preview"}
    chat, metadata = await files_chat(f"preview-{entry}", [previous])

    async def bound_tools(extra_params):
        async def preview_file(__event_emitter__=None):
            await __event_emitter__({"type": "chat:message:files", "data": {"files": [preview]}})
            await __event_emitter__({"type": "chat:message:files", "data": {"files": []}})
            return "previewed"

        tools = loop_tools()
        tools["preview_file"] = {
            **tools["ping"], "spec": {**tools["ping"]["spec"], "name": "preview_file"},
            "callable": await get_async_tool_function_and_apply_extra_params(preview_file, extra_params),
        }
        return tools

    try:
        await run_entry(
            monkeypatch, entry, calling(("preview_file", {})), bound_tools=bound_tools, parent_metadata=metadata,
            event_emitter=await socket_main.get_event_emitter(metadata),
        )
        saved = await Chats.get_message_metadata(chat.id, "reply", "files")
    finally:
        await Chats.delete_chat_by_id(chat.id)

    shown = [files for _, _, files in sent]
    assert saved == [previous]
    assert shown and all(files in ([preview], []) for files in shown) and shown.count([preview]) == shown.count([])


GENERATING_TOOLS = [
    ("generate_image", "image_generations", "image_generation", "generated.png"),
    pytest.param("generate_video", "video_generations", "video_generation", "generated.mp4", marks=needs_video_tools),
]


@needs_display_file
@pytest.mark.parametrize("tool, provider, feature, filename", GENERATING_TOOLS)
async def test_parallel_children_keep_every_saved_attachment_and_show_the_latest_list(
    monkeypatch, tool, provider, feature, filename,
):
    import uuid
    from open_webui.models.chats import Chats
    from open_webui.models.files import FileForm, Files
    from open_webui.socket import main as socket_main

    upload_writing, image_saved, upload_shown = asyncio.Event(), asyncio.Event(), asyncio.Event()
    file_id, image_id = str(uuid.uuid4()), str(uuid.uuid4())
    generated = {"id": image_id, "name": filename, "url": f"/api/v1/files/{image_id}/content"}

    def has_upload(files):
        return any(isinstance(file, dict) and file.get("id") == file_id for file in files or [])

    sent = capture_file_lists(
        monkeypatch, lambda room, files: room == "user:files-user" and has_upload(files) and upload_shown.set(),
    )
    original_add = Chats.add_message_files_by_id_and_message_id
    original_upsert = Chats.upsert_message_to_chat_by_id_and_message_id

    async def before_upload_write():
        upload_writing.set()
        await asyncio.wait_for(image_saved.wait(), 10)

    async def add(chat_id, message_id, files):
        if has_upload(files):
            await before_upload_write()
            return await original_add(chat_id, message_id, files)
        saved = await original_add(chat_id, message_id, files)
        image_saved.set()
        await asyncio.wait_for(upload_shown.wait(), 10)
        return saved

    async def upsert(chat_id, message_id, message, **kwargs):
        if has_upload(message.get("files")):
            await before_upload_write()
        return await original_upsert(chat_id, message_id, message, **kwargs)

    async def image_provider(**_):
        await asyncio.wait_for(upload_writing.wait(), 10)
        return [generated]

    monkeypatch.setattr(Chats, "add_message_files_by_id_and_message_id", add)
    monkeypatch.setattr(Chats, "upsert_message_to_chat_by_id_and_message_id", upsert)
    monkeypatch.setattr(builtin, provider, image_provider)

    def respond(body):
        task = next(message["content"] for message in body["messages"] if message["role"] == "user")
        name, arguments = (
            ("display_file", {"path": file_id}) if task.startswith("display") else (tool, {"prompt": "A cat"})
        )
        if name in body["tools"] and not called(body, name):
            return tool_call(name, arguments)
        return answer(body)

    chat, metadata = await files_chat(str(uuid.uuid4()))
    metadata = {**metadata, "files": [{"type": "file", "id": file_id}], "features": {feature: True}}
    await Files.insert_new_file("files-user", FileForm(
        id=file_id, filename="report.pdf", path="", meta={"name": "report.pdf", "content_type": "application/pdf"},
    ))
    try:
        await run_entry(
            monkeypatch, "parallel_sub_agents", respond, skill_context="", parent_metadata=metadata,
            event_emitter=await socket_main.get_event_emitter(metadata), settings={f"{feature}.enable": True},
            extra_models={"child": child_model(capabilities={"file_context": False})},
            entry_kwargs={
                "tasks": [{"description": task, "prompt": task} for task in ("display", "generate")],
                "__user__": FILES_USER, "__chat_id__": chat.id, "__message_id__": "reply",
            },
        )
        saved = await Chats.get_message_metadata(chat.id, "reply", "files")
    finally:
        await Chats.delete_chat_by_id(chat.id)
        await Files.delete_file_by_id(file_id)

    assert upload_writing.is_set() and image_saved.is_set()
    assert sorted(file["id"] for file in saved) == sorted([file_id, image_id])
    assert last_files(sent, "user:files-user") == last_files(sent, f"chat:{chat.id}") == saved


@needs_saved_message_files
async def test_nested_agent_tools_show_file_lists_in_the_order_they_were_saved(monkeypatch):
    import contextlib
    from open_webui.models.chats import Chats
    from open_webui.socket import main as socket_main
    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

    first, second = {"type": "file", "id": "first"}, {"type": "file", "id": "second"}
    first_added, second_shown = asyncio.Event(), asyncio.Event()
    sent = capture_file_lists(monkeypatch, lambda room, files: second in files and second_shown.set())
    original_add = Chats.add_message_files_by_id_and_message_id

    async def add(chat_id, message_id, files):
        saved = await original_add(chat_id, message_id, files)
        if first in files:
            first_added.set()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(second_shown.wait(), 0.5)
        return saved

    def sending(file, after=None):
        async def send_file(__event_emitter__=None):
            if after:
                await asyncio.wait_for(after.wait(), 10)
            await __event_emitter__({"type": "files", "data": {"files": [file]}})
            return "sent"
        return send_file

    def tool(name, callable_, properties=None):
        return {
            "type": "tool", "tool_id": name, "callable": callable_,
            "spec": {"name": name, "parameters": {"type": "object", "properties": properties or {}}},
        }

    async def bound_tools(extra_params):
        return {
            "run_tools_parallel": tool(
                "run_tools_parallel",
                await get_async_tool_function_and_apply_extra_params(parallel_tools.Tools().run_tools_parallel, extra_params),
                {"tool_calls": {"type": "array"}},
            ),
            "send_first": tool("send_first", await get_async_tool_function_and_apply_extra_params(sending(first), {})),
            "send_second": tool(
                "send_second", await get_async_tool_function_and_apply_extra_params(sending(second, first_added), extra_params),
            ),
        }

    def respond(body):
        task = next(message["content"] for message in body["messages"] if message["role"] == "user")
        name, arguments = (
            ("run_tools_parallel", {"tool_calls": [{"name": "send_first", "args": {}}]})
            if task.startswith("nested") else ("send_second", {})
        )
        if name in body["tools"] and not called(body, name):
            return tool_call(name, arguments)
        return answer(body)

    monkeypatch.setattr(Chats, "add_message_files_by_id_and_message_id", add)
    chat, metadata = await files_chat("files-nested")
    try:
        await run_entry(
            monkeypatch, "parallel_sub_agents", respond, skill_context="", bound_tools=bound_tools,
            parent_metadata=metadata, event_emitter=await socket_main.get_event_emitter(metadata),
            entry_kwargs={
                "tasks": [{"description": task, "prompt": task} for task in ("nested", "direct")],
                "__user__": FILES_USER,
            },
        )
        saved = await Chats.get_message_metadata(chat.id, "reply", "files")
    finally:
        await Chats.delete_chat_by_id(chat.id)

    assert first_added.is_set() and saved == [first, second]
    assert last_files(sent, "user:files-user") == saved


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("vision", [True, False])
async def test_tool_images_reach_a_child_only_with_vision_on(monkeypatch, entry, vision):
    image = "data:image/png;base64,aGVsbG8="

    def screenshot_tools():
        async def screenshot():
            return {"result": {"screenshot": image}}

        tools = loop_tools()
        tools["screenshot"] = {
            **tools["ping"], "spec": {**tools["ping"]["spec"], "name": "screenshot"}, "callable": screenshot,
        }
        return tools

    sent, _, _ = await run_entry(
        monkeypatch, entry, calling(("screenshot", {})), regular_tools=screenshot_tools,
        extra_models={"child": child_model(capabilities={"vision": vision})},
    )

    after = [body for body in sent if called(body, "screenshot")]
    assert after
    for body in after:
        result = next(message["content"] for message in body["messages"] if message["role"] == "tool")
        images = [message for message in body["messages"] if image in json.dumps(message["content"])]
        assert result.endswith("\n[image]") is not vision
        assert bool(images) is vision


@pytest.mark.skipif(
    tuple(int(part) for part in re.findall(r"\d+", importlib.import_module("open_webui.env").VERSION)[:2]) < (0, 12),
    reason="Core before 0.12.0 keeps URL tool images display-only",
)
@pytest.mark.parametrize("entry", ENTRIES)
async def test_a_child_without_vision_does_not_fetch_url_tool_images(monkeypatch, entry):
    from open_webui.utils import files as core_files
    from open_webui.utils import middleware

    fetch = AsyncMock(return_value="data:image/png;base64,ZmV0Y2hlZA==")
    monkeypatch.setattr(core_files, "get_image_base64_from_url", fetch)
    monkeypatch.setattr(middleware, "get_file_url_from_base64", AsyncMock(return_value="/api/v1/files/shot/content"))

    def screenshot_tools():
        async def screenshot():
            return [{"type": "image", "mimeType": "image/png", "data": "aGVsbG8="}]

        tools = loop_tools()
        tools["screenshot"] = {
            **tools["ping"], "type": "mcp", "spec": {**tools["ping"]["spec"], "name": "screenshot"},
            "callable": screenshot,
        }
        return tools

    sent, _, _ = await run_entry(
        monkeypatch, entry, calling(("screenshot", {})), regular_tools=screenshot_tools,
        extra_models={"child": child_model(capabilities={"vision": False})},
    )

    after = [body for body in sent if called(body, "screenshot")]
    assert after and fetch.await_count == 0
    assert all(
        next(message["content"] for message in body["messages"] if message["role"] == "tool").endswith("\n[image]")
        for body in after
    )


def note_edit(note_id, content="new"):
    """The builtin call that replaces a note's content on the running Core."""
    if hasattr(builtin, "manage_note"):
        return "manage_note", {"method": "update", "note_id": note_id, "content": content}
    return "replace_note_content", {"note_id": note_id, "content": content}


NOTE_READER = "view_note" if hasattr(builtin, "view_note") else "manage_note"
NOTE_CHAT_TOOLS = {"search_notes", NOTE_READER}


def note_view(note_id):
    """The builtin call that reads a note on the running Core."""
    if NOTE_READER == "view_note":
        return "view_note", {"note_id": note_id}
    return "manage_note", {"method": "view", "note_id": note_id}


@pytest.mark.skipif(
    not hasattr(importlib.import_module("open_webui.models.notes"), "NotePageConflict"),
    reason="Core before 0.12.5 lets replace_note_content edit unread notes",
)
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("parent_read", [False, True])
async def test_children_edit_notes_only_after_reading_them_themselves(monkeypatch, entry, parent_read):
    from open_webui.models.notes import NoteForm, Notes
    from open_webui.models.users import Users

    monkeypatch.setattr(Users, "get_user_by_id", AsyncMock(return_value=make_user("admin")))
    note = await Notes.insert_new_note("loop-user", NoteForm(title="Plan", data={"content": {"md": "old"}}))
    edit_tool, edit_arguments = note_edit(note.id)
    steps = [(edit_tool, edit_arguments)]
    if not parent_read:
        steps.insert(0, (*note_view(note.id), "read"))
    pages = (note.data or {}).get("pages") or [{}]
    try:
        sent, _, _ = await run_entry(
            monkeypatch, entry, calls_in_order(*steps), extra_models={"child": child_model()},
            settings={"notes.enable": True}, valves={"ENABLE_NOTES_TOOLS": True},
            request_state={"note_page_revisions": {
                ("loop-user", note.id, pages[0].get("id")): pages[0].get("revision", 0),
            }} if parent_read else None,
        )
    finally:
        await Notes.delete_note_by_id(note.id)

    edits = [
        json.loads(message["content"]) for body in sent for message in body["messages"]
        if message["role"] == "tool" and message["tool_call_id"] == edit_tool
    ]
    codes = [edit.get("code") or edit.get("status") for edit in edits]
    if parent_read:
        assert codes and set(codes) == {"read_required"}
    else:
        # Agents that run at once and read before another's edit get Core's conflict.
        assert "success" in codes and set(codes) <= {"success", "page_conflict"}


@pytest.mark.skipif(
    not hasattr(importlib.import_module("open_webui.models.notes"), "NotePageConflict"),
    reason="Core before 0.12.5 lets replace_note_content edit unread notes",
)
@pytest.mark.parametrize("entry", ENTRIES)
async def test_a_childs_note_reads_through_parallel_tools_stay_its_own(monkeypatch, entry):
    from open_webui.models.notes import NoteForm, Notes
    from open_webui.models.users import Users

    monkeypatch.setattr(Users, "get_user_by_id", AsyncMock(return_value=make_user("admin")))
    note = await Notes.insert_new_note("loop-user", NoteForm(title="Plan", data={"content": {"md": "old"}}))
    edit_tool, edit_arguments = note_edit(note.id)
    parent_reads = {}
    try:
        sent, _, _ = await run_entry(
            monkeypatch, entry, calls_in_order(
                ("run_tools_parallel", {"tool_calls": [dict(zip(("name", "args"), note_view(note.id)))]}),
                (edit_tool, edit_arguments),
            ),
            extra_models={"child": child_model()}, settings={"notes.enable": True},
            valves={"ENABLE_NOTES_TOOLS": True}, bound_tools=parallel_tools_for,
            request_state={"note_page_revisions": parent_reads},
        )
    finally:
        await Notes.delete_note_by_id(note.id)

    edits = [
        json.loads(message["content"]) for body in sent for message in body["messages"]
        if message["role"] == "tool" and message["tool_call_id"] == edit_tool
    ]
    codes = [edit.get("code") or edit.get("status") for edit in edits]
    assert parent_reads == {}
    assert "success" in codes and set(codes) <= {"success", "page_conflict"}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("withheld_by", [
    "valve", "model", pytest.param("valve_in_a_note_chat", marks=needs_builtin_note_gate),
])
async def test_children_read_but_never_edit_a_note_attached_as_knowledge_without_the_notes_tools(
    monkeypatch, entry, withheld_by,
):
    import uuid
    from open_webui.models.chats import ChatForm, Chats
    from open_webui.models.notes import NoteForm, Notes

    async with saved_user():
        note = await Notes.insert_new_note("loop-user", NoteForm(title="Plan", data={"content": {"md": "attached text"}}))
        edit_tool, edit_arguments = note_edit(note.id)
        parent_reads, chat = {}, None
        try:
            if withheld_by == "valve_in_a_note_chat":
                chat = await Chats.insert_new_chat(
                    f"note-chat-{uuid.uuid4()}", "loop-user", ChatForm(chat={"history": {"messages": {}}}),
                    internal_meta={"internal": True, "type": "note"},
                )
            sent, _, _ = await run_entry(
                monkeypatch, entry, calls_in_order(
                    (*note_view(note.id), "read"),
                    ("run_tools_parallel", {"tool_calls": [{"name": edit_tool, "args": edit_arguments}]}),
                    (edit_tool, edit_arguments),
                ),
                extra_models={"child": child_model(
                    knowledge=[{"type": "note", "id": note.id, "name": "Plan"}],
                    **({"builtinTools": {"notes": False}} if withheld_by == "model" else {}),
                )},
                settings={"notes.enable": True},
                valves={"ENABLE_NOTES_TOOLS": withheld_by == "model", "ENABLE_KNOWLEDGE_TOOLS": True},
                bound_tools=parallel_tools_for, request_state={"note_page_revisions": parent_reads},
                parent_metadata={**ENTRY_METADATA, "chat_id": chat.id} if chat else None,
            )
            stored = (await Notes.get_note_by_id(note.id)).data["content"]["md"]
        finally:
            await Notes.delete_note_by_id(note.id)
            if chat:
                await Chats.delete_chat_by_id(chat.id)

    children = [body for body in sent if body["model"] == "child"]
    replies = [
        {message["tool_call_id"]: message["content"] for message in body["messages"] if message["role"] == "tool"}
        for body in children
    ]
    assert any("read" in reply for reply in replies)
    assert all("attached text" in reply["read"] for reply in replies if "read" in reply)
    assert stored == "attached text" and parent_reads == {}
    parallel = parallel_results(children)
    if NOTE_READER == "manage_note":
        specs = [tool["function"] for body in children for tool in body["raw_tools"] if tool["function"]["name"] == "manage_note"]
        assert specs and all(spec["parameters"]["properties"]["method"]["enum"] == ["view"] for spec in specs)
        assert parallel and all("read_only" in str(result) for result in parallel)
        edits = [json.loads(reply[edit_tool]) for reply in replies if edit_tool in reply]
        assert edits and all(edit["code"] == "read_only" for edit in edits)
    else:
        assert parallel and all(f"'{edit_tool}' not found" in result for result in parallel)


@pytest.mark.skipif(
    not hasattr(importlib.import_module("open_webui.models.notes"), "NotePageConflict"),
    reason="Core before 0.12.5 records no note reads on the request",
)
@pytest.mark.parametrize("withheld_by", ["valve", "model"])
async def test_only_the_sibling_that_reads_a_note_attached_as_knowledge_records_the_read(monkeypatch, withheld_by):
    from open_webui.models.notes import NoteForm, Notes
    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

    async def read_notes(__request__=None):
        return json.dumps(sorted({key[1] for key in __request__.state.note_page_revisions}))

    async def bound_tools(extra_params):
        return {"read_notes": {
            "tool_id": "probe", "type": "tool",
            "callable": await get_async_tool_function_and_apply_extra_params(read_notes, extra_params),
            "spec": {"name": "read_notes", "parameters": {"type": "object", "properties": {}}},
        }}

    def task(body):
        return next(message["content"] for message in body["messages"] if message["role"] == "user").split()[0]

    def respond(body):
        reads = [(*note_view(note.id), "read")] if task(body) == "Read" else []
        return calls_in_order(*reads, ("read_notes", {}, "probe"))(body)

    async with saved_user():
        note = await Notes.insert_new_note("loop-user", NoteForm(title="Plan", data={"content": {"md": "attached text"}}))
        parent_reads = {}
        try:
            sent, _, _ = await run_entry(
                monkeypatch, "parallel_sub_agents", respond, bound_tools=bound_tools,
                extra_models={"child": child_model(
                    knowledge=[{"type": "note", "id": note.id, "name": "Plan"}],
                    **({"builtinTools": {"notes": False}} if withheld_by == "model" else {}),
                )},
                settings={"notes.enable": True},
                valves={"ENABLE_NOTES_TOOLS": withheld_by == "model", "ENABLE_KNOWLEDGE_TOOLS": True},
                request_state={"note_page_revisions": parent_reads},
                entry_kwargs={"tasks": [{"description": name, "prompt": name} for name in ("Read", "Skip")]},
            )
        finally:
            await Notes.delete_note_by_id(note.id)

    probes = {
        task(body): json.loads(message["content"]) for body in sent for message in body["messages"]
        if message["role"] == "tool" and message["tool_call_id"] == "probe"
    }
    assert probes == {"Read": [note.id], "Skip": []} and parent_reads == {}


def saving_code_automations(route, automations):
    saves = [
        {"method": "create", "automation": {"name": name, "action": {
            "type": "code", "code": f"await call_tool({path!r}, {arguments!r})\nreturn None",
        }}}
        for name, path, arguments in automations
    ]
    program = {"code": "\n".join(
        f"print(json.dumps(await call_tool('manage_automation', {json.dumps(save)})))" for save in saves
    )}
    if route in ("direct", "tool_search"):
        return [("manage_automation", save, f"save-{index}") for index, save in enumerate(saves)]
    if route == "program":
        return [("run_program", program)]
    calls = (
        [{"name": "run_program", "args": program}] if route == "parallel_program"
        else [{"name": "manage_automation", "args": save} for save in saves]
    )
    return [("run_tools_parallel", {"tool_calls": calls})]


async def parallel_and_loop_tools(extra_params):
    return {**loop_tools(), **await parallel_tools_for(extra_params)}


def routed(form_data):
    form_data["model"] = "routed"
    return form_data


@pytest.mark.skipif(
    not hasattr(builtin, "manage_automation") or NOTE_READER != "manage_note",
    reason="Core before 0.14.1 saves no code actions or reads attached notes with its own view_note",
)
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("notes_valve, model_notes, route", [
    *[
        (False, True, route)
        for route in ("direct", "program", "approved_program", "tool_search", "parallel", "parallel_program")
    ],
    *[(*notes, route) for notes in ((False, False), (True, False), (True, True)) for route in ("direct", "parallel")],
])
async def test_children_save_manage_note_in_automations_only_with_the_notes_valve_on(
    monkeypatch, entry, notes_valve, model_notes, route,
):
    from open_webui.models.automations import AutomationRuns, Automations
    from open_webui.models.notes import NoteForm, Notes

    async with saved_user():
        note = await Notes.insert_new_note("loop-user", NoteForm(title="Plan", data={"content": {"md": "attached text"}}))
        existing = {automation.id for automation in await Automations.get_active_by_user("loop-user")}
        try:
            sent, _, _ = await run_entry(
                monkeypatch, entry, calls_in_order(*saving_code_automations(route.removeprefix("approved_"), [
                    ("Read the plan", "builtin.manage_note", {"method": "view", "note_id": note.id}),
                    ("Tell the time", "builtin.get_current_timestamp", {}),
                ])),
                extra_models={
                    "child": child_model(
                        knowledge=[{"type": "note", "id": note.id, "name": "Plan"}],
                        builtinTools={"notes": model_notes},
                    ),
                    "routed": {**child_model(builtinTools={"notes": True}), "id": "routed"},
                },
                settings={
                    "notes.enable": True, "automations.enable": True, "automations.code_timeout": 30,
                    "chat.programmatic_tool_calling.enable": True, "chat.programmatic_tool_calling.timeout": 30,
                    **(TOOL_SEARCH_SETTINGS if route == "tool_search" else {}),
                },
                valves={
                    "ENABLE_NOTES_TOOLS": notes_valve, "ENABLE_KNOWLEDGE_TOOLS": True,
                    "ENABLE_AUTOMATION_TOOLS": True, "ENABLE_PROGRAM_TOOLS": True, "ENABLE_TIME_TOOLS": True,
                },
                bound_tools=parallel_and_loop_tools, request_filter=routed,
                user_valves={"APPROVE_AGENT_TOOL_CALLS_ONCE": route == "approved_program"},
            )
        finally:
            created = [
                automation for automation in await Automations.get_active_by_user("loop-user")
                if automation.id not in existing
            ]
            for automation in created:
                await AutomationRuns.delete_by_automation(automation.id)
                await Automations.delete(automation.id)
            await Notes.delete_note_by_id(note.id)

    offered = [body for body in sent if "manage_automation" in body["tools"]]
    assert offered and all(("search_tools" in body["tools"]) == (route == "tool_search") for body in offered)
    methods = {
        tuple(tool["function"]["parameters"]["properties"]["method"]["enum"])
        for body in offered for tool in body["raw_tools"] if tool.get("function", {}).get("name") == "manage_note"
    }
    assert methods == {("view", "create", "update") if notes_valve and model_notes else ("view",)}
    paths = [
        [f"{tool['namespace']}.{tool['name']}" for tool in automation.data["action"]["tools"]] for automation in created
    ]
    assert ["builtin.get_current_timestamp"] in paths
    assert {automation.data["action"]["model_id"] for automation in created} == {"routed"}
    replies = [message["content"] for body in sent for message in body["messages"] if message["role"] == "tool"]
    assert (["builtin.manage_note"] in paths) == notes_valve
    assert any("builtin.manage_note" in reply and "in this chat" in reply for reply in replies) != notes_valve


@needs_display_file
async def test_parallel_tools_route_and_attach_displayed_uploads_with_the_replys_full_file_list(monkeypatch):
    import uuid
    from open_webui.models.chats import ChatForm, Chats
    from open_webui.models.files import FileForm, Files
    from open_webui.models.users import Users
    from open_webui.socket import main as socket_main
    from open_webui.tools.builtin import display_file
    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

    shown, terminal_paths = [], []

    async def capture(event, payload, **_):
        shown.append(copy.deepcopy(payload["data"]))

    async def terminal_display_file(path: str, page: int = None, inline: bool = False):
        terminal_paths.append(path)
        return {"exists": True, "path": path}

    monkeypatch.setattr(socket_main.sio, "emit", capture)
    if not await Users.get_user_by_id("files-user"):
        await Users.insert_new_user("files-user", "Files User", "files@example.com", role="admin")
    user = (await Users.get_user_by_id("files-user")).model_dump()
    earlier = {"type": "image", "url": "/earlier"}
    chat = await Chats.insert_new_chat("files-parallel", "files-user", ChatForm(chat={"history": {"messages": {
        "reply": {"id": "reply", "role": "assistant", "content": "", "files": [earlier]},
    }}}))
    file_id = str(uuid.uuid4())
    await Files.insert_new_file("files-user", FileForm(
        id=file_id, filename="report.pdf", path="", meta={"name": "report.pdf", "content_type": "application/pdf"},
    ))
    metadata = {"chat_id": chat.id, "message_id": "reply", "user_id": "files-user", "terminal_id": "terminal"}
    metadata["tools"] = {"display_file": {
        "type": "terminal", "tool_id": "terminal:terminal", "callable": terminal_display_file,
        "spec": {"name": "display_file", "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "page": {"type": "integer"},
        }}},
        "file_tool": {
            "type": "builtin", "tool_id": "builtin:display_file",
            "callable": await get_async_tool_function_and_apply_extra_params(
                display_file, {"__request__": SimpleNamespace(), "__user__": user},
            ),
            "spec": {"name": "display_file", "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}, "page": {"type": "integer"},
            }}},
        },
    }}
    try:
        result = await parallel_tools.Tools().run_tools_parallel(
            [
                parallel_tools.ToolCallItem(name="display_file", args={"path": file_id, "page": 2}),
                parallel_tools.ToolCallItem(name="display_file", args={"path": "/home/report.md"}),
                parallel_tools.ToolCallItem(name="display_file", args={"path": file_id}),
            ],
            __request__=SimpleNamespace(), __user__=user, __metadata__=metadata,
            __event_emitter__=await socket_main.get_event_emitter(metadata),
        )
        saved = await Chats.get_message_metadata(chat.id, "reply", "files")
    finally:
        await Files.delete_file_by_id(file_id)
        await Chats.delete_chat_by_id(chat.id)

    upload, terminal, _ = json.loads(result)["results"]
    file_lists = [data["data"]["files"] for data in shown if data["type"] in ("files", "chat:message:files")]
    assert upload["result"]["source"] == "open_webui" and "page" in upload["result"]["note"]
    assert terminal_paths == ["/home/report.md"]
    assert [data["data"]["path"] for data in shown if data["type"] == "terminal:display_file"] == ["/home/report.md"]
    assert [file["id"] for file in saved if file.get("id")] == [file_id] and earlier in saved
    assert file_lists and file_lists[-1] == saved


async def test_file_events_pass_through_on_core_before_0_12(monkeypatch):
    from open_webui import env
    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

    monkeypatch.setattr(env, "VERSION", "0.11.4")
    events, attached = [], {"type": "file", "id": "attached"}

    async def attach(__event_emitter__=None):
        await __event_emitter__({"type": "files", "data": {"files": [attached]}})
        return "attached"

    async def emit(event):
        events.append(event)

    tools = {"attach": {
        "type": "tool", "callable": await get_async_tool_function_and_apply_extra_params(attach, {}),
        "spec": {"name": "attach", "parameters": {"type": "object", "properties": {}}},
    }}
    result = await parallel_tools.Tools().run_tools_parallel(
        [parallel_tools.ToolCallItem(name="attach")],
        __request__=SimpleNamespace(), __user__=make_user().model_dump(),
        __metadata__={"chat_id": "saved-chat", "message_id": "reply", "user_id": "user", "tools": tools},
        __event_emitter__=emit,
    )

    assert json.loads(result)["results"][0]["result"] == "attached"
    assert [event for event in events if "files" in event["type"]] == [{"type": "files", "data": {"files": [attached]}}]


TOOL_CREATION_TOOLS = {name for name in ("create_tool", "manage_tool") if hasattr(builtin, name)}
needs_tool_creation_tool = pytest.mark.skipif(not TOOL_CREATION_TOOLS, reason="Core before 0.13.0 cannot save tools")


def tool_creation_call(tool_id):
    """A call of Core's tool-creation builtin that saves and runs no code: viewing *tool_id*, or before
    manage_tool, a create_tool Core rejects for its id."""
    if hasattr(builtin, "manage_tool"):
        return "manage_tool", {"method": "view", "id": tool_id}
    return "create_tool", {"id": "not an id", "name": "Draft", "description": "Draft.", "content": "class Tools:\n    pass\n"}


needs_sub_agent_models = pytest.mark.skipif(
    "model_id" not in getattr(getattr(builtin, "delegate_task", None), "__annotations__", {}),
    reason="Core before 0.13.0 delegates only to the current model",
)
ROUTED_CHILD = {"id": "child", "owned_by": "openai", "info": {"meta": {
    "builtinTools": {category: False for category in ("time", "user_input", "knowledge", "chats", "tasks", "todos")},
    "subagents": {"model_ids": ["worker"]},
}, "params": {}}}
WORKER = {"id": "worker", "owned_by": "openai", "info": {"meta": {}}}
PARENT_PROMPT = "Parent chat instructions."
PARENT_CHATS = [
    pytest.param("chat-1", True, id="chat"),
    pytest.param(
        "channel:3c9f1b2e-7d4a-4e8b-9a61-0f2d5c8e7b13",
        False,
        id="channel",
        marks=pytest.mark.skipif(
            not CORE_KEEPS_CHANNEL_PROMPTS_FROM_SUB_AGENTS,
            reason="Core before 0.14.3 gives a channel's prompt to its sub-agents",
        ),
    ),
]


def capture_sub_agent_chats(monkeypatch):
    from open_webui.models.chats import Chats

    created = []

    async def insert_new_chat(chat_id, user_id, form_data, *args, **kwargs):
        created.append((form_data.chat, kwargs))

    monkeypatch.setattr(Chats, "insert_new_chat", insert_new_chat)
    return created


def assert_sub_agent_chats_belong_to(created, chat_id, inherits_prompt):
    if not CORE_KEEPS_CHANNEL_PROMPTS_FROM_SUB_AGENTS:
        return
    for chat, kwargs in created:
        assert kwargs["internal_meta"]["parent_chat_id"] == chat_id
        assert (PARENT_PROMPT in chat["params"]["system"]) is inherits_prompt


@needs_tool_creation_tool
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("enabled", [False, True])
async def test_tool_creation_needs_its_own_valve(monkeypatch, entry, enabled):
    sent, _, _ = await run_entry(
        monkeypatch, entry, answer, valves={"ENABLE_TOOL_CREATION_TOOLS": True} if enabled else None,
    )

    assert sent
    assert set().union(*(body["tools"] for body in sent)) & TOOL_CREATION_TOOLS == (TOOL_CREATION_TOOLS if enabled else set())
    if enabled and "manage_tool" in TOOL_CREATION_TOOLS:
        methods = list(typing.get_args(inspect.signature(builtin.manage_tool).parameters["method"].annotation))
        specs = [tool["function"] for body in sent for tool in body["raw_tools"] if tool["function"]["name"] == "manage_tool"]
        assert specs and all(spec["parameters"]["properties"]["method"]["enum"] == methods for spec in specs)


@needs_tool_creation_tool
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("permission", [False, True])
async def test_the_tool_creation_valve_never_offers_what_core_withholds_from_the_user(monkeypatch, entry, permission):
    from open_webui import env

    monkeypatch.setattr(env, "BYPASS_MODEL_ACCESS_CONTROL", True)
    sent, _, _ = await run_entry(
        monkeypatch, entry, answer, role="user", valves={"ENABLE_TOOL_CREATION_TOOLS": True},
        settings={"user.permissions": {"workspace": {"tools": permission}}},
    )

    assert sent
    assert set().union(*(body["tools"] for body in sent)) & TOOL_CREATION_TOOLS == (TOOL_CREATION_TOOLS if permission else set())


@needs_tool_creation_tool
async def test_a_tool_creation_valve_saved_on_lets_a_child_use_cores_tool_editor(monkeypatch):
    from open_webui.models.tools import ToolForm, ToolMeta, Tools
    from open_webui.utils.plugin import get_tools_cache, load_tool_module_by_id
    from open_webui.utils.tools import get_tool_specs, get_tools

    source, editable = Path(sub_agent.__file__).read_text(), "class Tools:\n    pass\n"
    plugin_id, editable_id, request = "saved_tool_creation_sub_agent", "saved_editable_tool", make_request()
    name, arguments = tool_creation_call(editable_id)
    async with saved_user() as user:
        loaded = (await load_tool_module_by_id(plugin_id, content=source))[0]
        await Tools.insert_new_tool(
            user.id, ToolForm(id=plugin_id, name="Sub Agent", content=source, meta=ToolMeta(description="Sub Agent")),
            get_tool_specs(loaded),
        )
        await Tools.insert_new_tool(
            user.id, ToolForm(id=editable_id, name="Editable", content=editable, meta=ToolMeta(description="Editable.")), [],
        )
        try:
            await Tools.update_tool_valves_by_id(plugin_id, {"ENABLE_TOOL_CREATION_TOOLS": True})
            assert await get_tools(request, [plugin_id], user, {"__user__": user.model_dump()})
            instance = get_tools_cache(request)[plugin_id]
            assert instance.valves.ENABLE_TOOL_CREATION_TOOLS is True
            sent, _, _ = await run_entry(
                monkeypatch, "sub_agent", calls_in_order((name, arguments, "edit")), instance=instance,
            )
        finally:
            for tool_id in (plugin_id, editable_id):
                await Tools.delete_tool_by_id(tool_id)

    replies = [message["content"] for body in sent for message in body["messages"] if message.get("tool_call_id") == "edit"]
    assert replies
    if name == "manage_tool":
        assert all(json.loads(reply)["tool"]["content"] == editable for reply in replies)
    else:
        assert all("alphanumeric" in reply for reply in replies)


@pytest.mark.parametrize("valve, tool, settings", [
    pytest.param("ENABLE_USERS_TOOLS", "search_users", {}, marks=needs_users_tools),
    pytest.param("ENABLE_VIDEO_TOOLS", "generate_video", {"video_generation.enable": True}, marks=needs_video_tools),
])
async def test_the_video_and_user_directory_tools_need_their_own_valve(monkeypatch, valve, tool, settings):
    offered = []
    for enabled in (True, False):
        sent, _, _ = await run_entry(
            monkeypatch, "sub_agent", answer, settings=settings, valves={valve: enabled},
            parent_metadata={**ENTRY_METADATA, "features": {"video_generation": True}},
            extra_models={"child": child_model()},
        )
        offered.append(any(tool in body["tools"] for body in sent))

    assert offered == [True, False]


@needs_video_tools
async def test_sub_agent_video_valve_cannot_override_the_child_builtin_capability(monkeypatch):
    offered = []
    for capability in (True, False):
        sent, _, _ = await run_entry(
            monkeypatch, "sub_agent", answer,
            settings={"video_generation.enable": True}, valves={"ENABLE_VIDEO_TOOLS": True},
            parent_metadata={**ENTRY_METADATA, "features": {"video_generation": True}},
            extra_models={"child": child_model(capabilities={"builtin_tools": capability})},
        )
        children = [body for body in sent if body["model"] == "child"]
        assert children
        offered.append(any("generate_video" in body["tools"] for body in children))

    assert offered == [True, False]


@needs_sub_agent_models
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(("chat_id", "inherits_prompt"), PARENT_CHATS)
async def test_children_delegate_to_the_sub_agent_models_they_are_offered(
    monkeypatch, entry, chat_id, inherits_prompt
):
    created = capture_sub_agent_chats(monkeypatch)
    offered = []

    def respond(body):
        delegate = next((tool for tool in body["raw_tools"] if tool["function"]["name"] == "delegate_task"), None)
        if delegate and not any(message["role"] == "tool" for message in body["messages"]):
            offered.append(delegate["function"]["parameters"]["properties"]["model_id"]["enum"])
            return tool_call("delegate_task", {"task": "Check", "model_id": "worker"})
        return answer(body)

    parent_metadata = {
        "model_id": "parent", "model": {"id": "parent", "owned_by": "arena", "info": {"meta": {}}},
        "files": None, "tool_ids": ["regular"], "features": {}, "chat_id": chat_id,
        "session_id": "browser", "tool_servers": [],
        "chat_context": {"messages": [{"role": "system", "content": PARENT_PROMPT}]},
    }
    parent_before = copy.deepcopy(parent_metadata)
    await run_entry(
        monkeypatch, entry, respond, settings={"subagents.enable": True}, parent_metadata=parent_metadata,
        valves={"ENABLE_SUBAGENT_TOOLS": True}, extra_models={"child": ROUTED_CHILD, "worker": WORKER},
        entry_kwargs={"__chat_id__": chat_id},
    )

    assert offered and all(models == ["worker"] for models in offered)
    assert created and all(chat["models"] == ["worker"] for chat, _ in created)
    assert_sub_agent_chats_belong_to(created, chat_id, inherits_prompt)
    assert_parent_metadata_unchanged(parent_metadata, parent_before)


@needs_send_message
@pytest.mark.parametrize("role, permission, valve, offered", [
    ("user", False, True, False), ("admin", True, False, False), ("admin", True, True, True),
], ids=["user without the permission", "valve off", "valve on"])
async def test_cores_subagent_tools_reach_a_child_only_with_the_permission_and_the_valve(
    monkeypatch, role, permission, valve, offered,
):
    results = []

    sent, _, _ = await run_entry(
        monkeypatch, "sub_agent", answer, role=role, valves={"ENABLE_SUBAGENT_TOOLS": valve}, results=results,
        settings={"subagents.enable": True, "user.permissions": {"features": {"subagents": permission}}},
        parent_metadata={**ENTRY_METADATA, "chat_id": "chat-1"}, entry_kwargs={"__chat_id__": "chat-1"},
    )

    assert json.loads(json.loads(results[0])["result"])["vote"] == "A"
    assert sent and all(({"delegate_task", "timer", "send_message"} & body["tools"] != set()) is offered for body in sent)
    assert all("search_users" in body["tools"] for body in sent)


@needs_send_message
@pytest.mark.parametrize("enabled", [False, True])
async def test_parallel_tools_run_cores_send_message_only_with_its_valve(monkeypatch, enabled):
    keep_core_config(monkeypatch, {"subagents.enable": True})
    chat_model = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    metadata = await core_chat_tools(
        monkeypatch, parallel_request(chat_model), make_user("admin"), chat_model, chat_id="chat-1",
        valves={"ENABLE_SUBAGENT_TOOLS": enabled},
    )
    assert {"send_message", "delegate_task", "timer"} <= set(metadata["tools"])

    [result] = await call_parallel(metadata, ("send_message", {"chat_id": "missing-chat", "message": "Hi"}))

    assert ("'send_message' not found" in result) is (not enabled)
    if enabled:
        assert result == "Error: chat not found."


@needs_visualizations
@pytest.mark.parametrize("workspace", [False, True], ids=["builtin only", "same-named workspace tool"])
@pytest.mark.parametrize("entry", ENTRIES)
async def test_children_never_get_cores_render_visualization_but_may_get_a_same_named_tool(monkeypatch, entry, workspace):
    from open_webui.utils.tools import get_builtin_tools

    drawn = []

    async def draw(**arguments):
        drawn.append(arguments)
        return "drawn"

    tools = loop_tools()
    if workspace:
        tools["render_visualization"] = {
            **tools["ping"], "spec": {**tools["ping"]["spec"], "name": "render_visualization"}, "callable": draw,
        }
    child = child_model(builtinTools={"visualizations": True})
    request = make_request(child)
    assert "render_visualization" in await get_builtin_tools(
        request, {"__user__": make_user("admin").model_dump(), "__request__": request}, {}, child,
    )
    sent, _, _ = await run_entry(
        monkeypatch, entry, calling(("render_visualization", {})) if workspace else answer,
        regular_tools=lambda: tools, extra_models={"child": child},
    )

    assert any("render_visualization" in body["tools"] for body in sent) is workspace
    assert bool(drawn) is workspace and all(arguments == {} for arguments in drawn)


@needs_visualizations
@pytest.mark.parametrize("workspace", [False, True], ids=["builtin only", "same-named workspace tool"])
async def test_parallel_tools_never_run_cores_render_visualization_but_a_same_named_workspace_tool(monkeypatch, workspace):
    chat_model = {"id": "chat", "owned_by": "openai", "info": {"meta": {"builtinTools": {"visualizations": True}}}}
    metadata = await core_chat_tools(
        monkeypatch, parallel_request(chat_model), make_user("admin"), chat_model,
        workspace={"visualizer": workspace_tool("render_visualization", "workspace:")} if workspace else None,
    )
    assert metadata["tools"]["render_visualization"]["tool_id"] == ("visualizer" if workspace else "builtin:render_visualization")

    [result] = await call_parallel(metadata, ("render_visualization", {"command": "pwd"}))

    assert ("'render_visualization' not found" in result) is (not workspace)
    if workspace:
        assert result == "workspace:pwd"


def parallel_request(*models):
    from starlette.requests import Request

    request = Request({"type": "http", "app": SimpleNamespace(state=SimpleNamespace(
        MODELS={model["id"]: model for model in models}, redis=None, MACHINES=[],
    )), "state": {}})
    request._body = b"{}"
    return request


def keep_core_config(monkeypatch, settings):
    """Override *settings* and read every other setting from Core's store."""
    from open_webui.models.config import Config

    get, get_many = Config.get, Config.get_many

    async def patched_get(key, *args, **kwargs):
        return settings[key] if key in settings else await get(key, *args, **kwargs)

    async def patched_get_many(*keys):
        return {**await get_many(*keys), **{key: settings[key] for key in keys if key in settings}}

    monkeypatch.setattr(Config, "get", patched_get)
    monkeypatch.setattr(Config, "get_many", patched_get_many)


PARALLEL_TOOLS_SOURCE = Path(parallel_tools.__file__).read_text()


def workspace_tool(name, prefix):
    """Python source of a workspace tool whose ``name`` method returns ``prefix`` and its command."""
    return f"class Tools:\n    async def {name}(self, command: str = '') -> str:\n        return {prefix!r} + command\n"


async def save_workspace_tools(monkeypatch, user, sources, valves=None):
    """Save *sources* ({tool_id: Python source}) as the user's tools, which Core loads from their source."""
    from open_webui.models.tools import Tools
    from open_webui.utils.plugin import load_tool_module_by_id
    from open_webui.utils.tools import get_tool_specs

    records = {}
    for tool_id, content in sources.items():
        module = (await load_tool_module_by_id(tool_id, content=content))[0]
        records[tool_id] = SimpleNamespace(
            id=tool_id, user_id=user.id, is_active=True, content=content, specs=get_tool_specs(module),
        )

    def tool_valves(tool_id):
        return (valves or {}) if tool_id == "parallel" else {}

    stores = {
        "get_tools_by_ids": lambda ids: {tool_id: records[tool_id] for tool_id in ids if tool_id in records},
        "get_tool_by_id": records.get,
        "is_tool_active": lambda tool_id: True,
        "get_tool_valves_by_id": tool_valves,
        "get_tool_valves_by_ids": lambda ids: {tool_id: tool_valves(tool_id) for tool_id in ids},
        "get_user_valves_by_id_and_user_id": lambda tool_id, user_id: {},
    }
    for name, read in stores.items():
        monkeypatch.setattr(Tools, name, AsyncMock(side_effect=read), raising=False)


async def core_chat_tools(
    monkeypatch, request, user, model, *, sent_to=None, workspace=None, unattached=None, valves=None, tool_ids=(),
    form=None, **metadata,
):
    """Send a chat with Parallel Tools and *workspace* tools attached through Core.

    *unattached* tools are saved but not attached. *sent_to* is the model this response goes to when it is not
    the chat's first model, as for the other models of a multi-model message. Returns the metadata Core gives the
    chat's tools.
    """
    from open_webui.utils import chat as core_chat
    from open_webui.utils import middleware
    from open_webui.utils.middleware import process_chat_payload

    attached = {"parallel": PARALLEL_TOOLS_SOURCE, **(workspace or {})}
    await save_workspace_tools(monkeypatch, user, {**attached, **(unattached or {})}, valves)
    monkeypatch.setattr(core_chat, "generate_openai_chat_completion", AsyncMock(return_value={}))
    tool_ids = [*attached, *tool_ids]
    sent_to = sent_to or model
    metadata = {
        "model": model, "model_id": (sent_to if CORE_GIVES_EACH_REPLY_ITS_MODEL_ID else model)["id"], "chat_id": "",
        "message_id": "reply", "session_id": "browser", "user_id": user.id, "tool_ids": tool_ids, "files": None,
        "features": {}, "params": {"function_calling": "native"}, "tool_servers": [], **metadata,
    }
    form_data = {
        "model": sent_to["id"], "messages": [{"role": "user", "content": "Go"}], "tool_ids": tool_ids,
        "metadata": metadata, **(form or {}),
    }
    request.state.metadata = metadata
    if hasattr(middleware, "route_chat_model"):
        # Core 0.14.1+ picks a router model's target in main.process_chat, before preparing the payload.
        if sent_to.get("owned_by") == "router":
            sent_to = await middleware.route_chat_model(request, form_data, user, metadata, sent_to)
        metadata["model"] = sent_to
    form_data, metadata = (await process_chat_payload(request, form_data, user, metadata, sent_to))[:2]
    await core_chat.generate_chat_completion(request, form_data, user)
    return metadata


async def call_parallel(metadata, *calls):
    """Run (name, args) *calls* through the Parallel Tools callable Core gave the chat; return each result."""
    raw = await metadata["tools"]["run_tools_parallel"]["callable"](
        tool_calls=[{"name": name, "args": args} for name, args in calls],
    )
    return [item["result"] for item in json.loads(raw)["results"]]


def parallel_tools_model(metadata):
    return metadata["tools"]["run_tools_parallel"]["callable"].__extra_params__["__model__"]["id"]


TASK_MODEL_EXTERNAL = (
    "system_model.external"
    if hasattr(importlib.import_module("open_webui.utils.task"), "get_system_model_id")
    else "task.model.external"
)


@needs_sub_agent_models
@pytest.mark.parametrize("chat", ["single_model", pytest.param("router", marks=needs_routing_before_the_payload), "second_of_two_models"])
@pytest.mark.parametrize(("chat_id", "inherits_prompt"), PARENT_CHATS)
async def test_parallel_tools_delegate_to_the_chat_models_sub_agent_models(
    monkeypatch, chat, chat_id, inherits_prompt
):
    from open_webui.utils import middleware

    chat_model = {"id": "chat", "owned_by": "openai", "info": {"meta": {"subagents": {"model_ids": ["worker"]}}}}
    first_model = {"id": "first", "owned_by": "openai", "info": {"meta": {"subagents": {"model_ids": ["helper"]}}}}
    task_model = {"id": "task", "owned_by": "openai", "info": {"meta": {}}}
    helper_model = {"id": "helper", "owned_by": "openai", "info": {"meta": {}}}
    router, router_config = router_model("router", "chat")
    keep_core_config(monkeypatch, {
        "subagents.enable": True, TASK_MODEL_EXTERNAL: "task",
        **({"router.models": [router_config]} if chat == "router" else {}),
    })
    created = capture_sub_agent_chats(monkeypatch)
    request = parallel_request(chat_model, first_model, task_model, WORKER, helper_model, router)
    metadata = await core_chat_tools(
        monkeypatch, request, make_user("admin"), {"single_model": chat_model, "router": router}.get(chat, first_model),
        sent_to=chat_model if chat == "second_of_two_models" else None, chat_id=chat_id,
        chat_context={"messages": [{"role": "system", "content": PARENT_PROMPT}]},
    )
    assert parallel_tools_model(metadata) == "task"

    await call_parallel(
        metadata,
        ("delegate_task", {"task": "Check", "model_id": "worker"}),
        ("delegate_task", {"task": "Check", "model_id": "helper"}),
    )

    reply_model_decides = chat != "second_of_two_models" or hasattr(middleware, "route_chat_model")
    models = [sub_agent_chat["models"] for sub_agent_chat, _ in created]
    assert models == [["worker"] if reply_model_decides else ["helper"]]
    assert_sub_agent_chats_belong_to(created, chat_id, inherits_prompt)


CURRENT_MODEL_CALLS = {
    "sub_agent": ("sub_agent", "run_sub_agent", {"description": "Task", "prompt": "Task"}),
    "parallel_sub_agents": (
        "sub_agent", "run_parallel_sub_agents", {"tasks": [{"description": "Task", "prompt": "Task"}]},
    ),
    "llm_review": ("llm_review", "llm_review", {"topic": "Write the draft"}),
    "magi_decision_support": (
        "magi_decision_support", "magi_decide", {"proposition": "Choose", "option_a": "A", "option_b": "B"},
    ),
}


def router_model(model_id, *routes, strategy=None):
    """A Core 0.13.5 router model over *routes* (model ids, or ``{"pattern": …, "model_id": …}``) and its config entry."""
    meta = {"routes": [route if isinstance(route, dict) else {"model_id": route} for route in routes]}
    if strategy:
        meta["strategy"] = strategy
    model = {"id": model_id, "name": model_id, "owned_by": "router", "router": True, "info": {"meta": meta}}
    return model, {"id": model_id, "name": model_id, "meta": meta, "config": {}}


CHATS = [
    "single_model", "second_of_two_models",
    pytest.param("arena", marks=needs_arena_models), pytest.param("router", marks=needs_router_models),
]


@pytest.mark.parametrize("entry", list(CURRENT_MODEL_CALLS))
@pytest.mark.parametrize("chat", CHATS)
async def test_agents_without_a_default_model_run_on_the_model_the_response_is_sent_to(monkeypatch, entry, chat):
    import random
    from open_webui.utils import chat as core_chat
    from open_webui.utils import middleware
    from open_webui.utils import models as core_models

    keep_core_config(monkeypatch, {TASK_MODEL_EXTERNAL: "task"})
    sent_to = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    other = {"id": "other", "owned_by": "openai", "info": {"meta": {}}}
    arena = {"id": "arena", "owned_by": "arena", "info": {"meta": {"model_ids": ["other", "chat"]}}}
    router, router_config = router_model("router", "other", "chat", strategy="random")
    if chat == "router":
        keep_core_config(monkeypatch, {"router.models": [router_config]})
        # Core picks "chat" for the response; any later pick from the router would be "other".
        core_picks = iter([True])
        monkeypatch.setattr(random, "choice", lambda routes: routes[-1] if next(core_picks, False) else routes[0])
    if chat == "arena":
        # Core picks "chat" for the response; any later pick from the Arena would be "other".
        monkeypatch.setattr(middleware, "random", SimpleNamespace(choice=lambda ids: ids[-1]))
        monkeypatch.setattr(random, "choice", lambda ids: ids[0])
    first = {"single_model": sent_to, "arena": arena, "router": router, "second_of_two_models": other}[chat]
    module_name, method, arguments = CURRENT_MODEL_CALLS[entry]
    source = Path(importlib.import_module(module_name).__file__).read_text()
    request = parallel_request(
        sent_to, other, arena, router, {"id": "task", "owned_by": "openai", "info": {"meta": {}}},
    )
    monkeypatch.setattr(core_models, "get_all_models", AsyncMock(return_value=list(request.app.state.MODELS.values())))
    metadata = await core_chat_tools(
        monkeypatch, request, make_user("admin"), first, sent_to=first if chat in ("arena", "router") else sent_to,
        workspace={module_name: source}, chat_id="chat-1",
    )
    requested = []
    generate = core_chat.generate_chat_completion

    async def generate_chat_completion(request, form_data, *args, **kwargs):
        requested.append(form_data["model"])
        return await generate(request, form_data, *args, **kwargs)

    async def provider(*, form_data, **_):
        return answer({"tools": tool_names(form_data)})

    monkeypatch.setattr(core_chat, "generate_chat_completion", generate_chat_completion)
    monkeypatch.setattr(core_chat, "generate_openai_chat_completion", provider)

    await metadata["tools"][method]["callable"](**arguments)

    assert requested and set(requested) == {"chat"}


PLAIN_MODELS = {name: {"id": name, "owned_by": "openai", "info": {"meta": {}}} for name in ("left", "right", "plain")}
TASK_TEXT = {
    "sub_agent": "Task", "parallel_sub_agents": "Task", "llm_review": "Write the draft",
    "magi_decision_support": "Choose", "multi_model_council": "Choose",
}


def conversation_start(body):
    """A loop's own system prompt and task, which every request of that loop starts with (without iteration notes)."""
    system, task = body["messages"][0]["content"], body["messages"][1]["content"]
    return system, task.partition("\n\n[Iteration")[0]


def configured_with(entry, *model_ids):
    """The Valves, and arguments for Council, that run *entry* on *model_ids*."""
    if entry == "multi_model_council":
        return {}, {"models": ",".join(model_ids)}
    return ({("DEFAULT_MODELS" if entry == "llm_review" else "DEFAULT_MODEL"): ",".join(model_ids)}, {})


@needs_router_models
@pytest.mark.parametrize("by", ["pattern", "random"])
@pytest.mark.parametrize("entry", ENTRIES)
async def test_an_agent_configured_with_a_router_model_is_routed_once_per_loop_on_its_task_text(monkeypatch, entry, by):
    import random
    from open_webui.utils import router_models

    routes = (
        [{"pattern": "Task|routing-option|routing-requirement", "model_id": "left"}, "right"] if by == "pattern"
        else ["left", "right"]
    )
    router, router_config = router_model("router", *routes, strategy="random" if by == "random" else None)
    picks = itertools.count()
    monkeypatch.setattr(random, "choice", lambda choices: choices[next(picks) % len(choices)])
    routed = []
    resolve = router_models.resolve_router_model

    @wraps(resolve)
    async def resolve_once(*args, **kwargs):
        arguments = inspect.signature(resolve).bind(*args, **kwargs).arguments
        target, strategy = await resolve(*args, **kwargs)
        routed.append((arguments["form_data"]["messages"], target, strategy))
        return target, strategy

    monkeypatch.setattr(router_models, "resolve_router_model", resolve_once)
    valves, entry_kwargs = configured_with(entry, "router", *(["plain"] if entry == "multi_model_council" else []))
    task_text = TASK_TEXT[entry]
    if entry == "llm_review":
        entry_kwargs["requirements"] = "routing-requirement"
        task_text += "\nrouting-requirement"
    elif entry in ("magi_decision_support", "multi_model_council"):
        entry_kwargs["prerequisites"] = "Conditions"
        entry_kwargs["option_b"] = "routing-option"
        task_text += "\nConditions\nA\nrouting-option"
    sent, _, _ = await run_entry(
        monkeypatch, entry, lookup_first, regular_tools=loop_tools, valves=valves, entry_kwargs=entry_kwargs,
        settings={"router.models": [router_config]}, extra_models={"router": router, **PLAIN_MODELS}, skill_context="",
    )

    on_target = [body for body in sent if body["model"] in ("left", "right")]
    loops = {conversation_start(body) for body in on_target}
    assert on_target and len(routed) == len(loops)
    assert [messages[:1] for messages, _, _ in routed] == [
        [{"role": "user", "content": task_text}]
    ] * len(routed)
    if entry == "magi_decision_support":
        [summary] = [body for body in sent if body["metadata"].get("task") == "magi_arbitrator"]
        assert "Summarize the MAGI decision" in summary["messages"][0]["content"]
        assert "vote_tally" in json.loads(summary["messages"][-1]["content"])
        assert routed[-1][0][1:] == [{"role": "assistant", "content": "done"}] * 3
    assert all(len({body["model"] for body in on_target if conversation_start(body) == loop}) == 1 for loop in loops)
    assert {target for _, target, _ in routed} <= ({"left"} if by == "pattern" else {"left", "right"})
    assert all(strategy == ("random" if by == "random" else None) for _, _, strategy in routed)


@needs_router_models
async def test_review_routes_on_the_peer_draft_and_revision_on_its_own_draft(monkeypatch):
    router, config = router_model(
        "router", {"pattern": "peer-draft-key|own-draft-key", "model_id": "right"}, "left",
    )

    def respond(body):
        if "submit_review" in body["tools"]:
            return answer(body)
        draft = {"plain": "peer-draft-key", "child": "other draft"}.get(body["model"], "own-draft-key")
        return answer(body, ("submit_draft", {"draft": draft}))

    sent, _, _ = await run_entry(
        monkeypatch, "llm_review", respond, valves={"DEFAULT_MODELS": "router,plain,parent"},
        settings={"router.models": [config]}, extra_models={"router": router, **PLAIN_MODELS},
    )
    assert [body["model"] for body in sent if body["model"] in {"left", "right"}] == [
        "left", "right", "left", "right",
    ]


def router_resolves(monkeypatch):
    from open_webui.utils import router_models

    routed = []
    resolve = router_models.resolve_router_model

    @wraps(resolve)
    async def resolve_once(*args, **kwargs):
        arguments = inspect.signature(resolve).bind(*args, **kwargs).arguments
        target, strategy = await resolve(*args, **kwargs)
        routed.append((arguments["form_data"]["messages"], target))
        return target, strategy

    monkeypatch.setattr(router_models, "resolve_router_model", resolve_once)
    return routed


REVIEW_TASK = {"role": "user", "content": "Write the draft\nbrief-note"}
REVIEW_FEEDBACK = {"key_feedback": "quokka-note", "strengths": ["strong-point"], "improvements": ["quokka-change"]}


def review_reply(body, review=None, submits=True):
    prompt = next(message["content"] for message in body["messages"] if message["role"] == "user")
    if prompt.startswith("Review the following draft"):
        return tool_call("submit_review", review or REVIEW_FEEDBACK)
    own = body["model"] in {"left", "right"}
    if own and not submits:
        return {"choices": [{"message": {"content": "quokka-draft"}}]}
    return answer(body, ("submit_draft", {"draft": "own-draft-key" if own else f"peer-draft-{body['model']}"}))


def review_request(feedbacks=(), draft="own-draft-key"):
    return [REVIEW_TASK, *({"role": "assistant", "content": text} for text in (draft, *feedbacks) if text)]


async def run_review(monkeypatch, pattern, respond):
    router, config = router_model("router", {"pattern": pattern, "model_id": "right"}, "left")
    routed = router_resolves(monkeypatch)
    await run_entry(
        monkeypatch, "llm_review", respond, valves={"DEFAULT_MODELS": "router,plain,parent"},
        entry_kwargs={"requirements": "brief-note"},
        settings={"router.models": [config]}, extra_models={"router": router, **PLAIN_MODELS},
    )
    return routed


def review_routes(targets, feedbacks, draft="own-draft-key"):
    return list(zip(
        [[REVIEW_TASK], review_request((), "peer-draft-plain"), review_request((), "peer-draft-child"), review_request(feedbacks, draft)],
        targets,
    ))


@needs_router_models
@pytest.mark.parametrize(("pattern", "revision"), [
    ("quokka", "right"),
    ("Reviewer|Feedback|Strengths|Improvements|Thinker|Visionary|Strategist|No summary provided|submit", "left"),
])
async def test_review_routes_each_phase_with_the_task_then_what_that_request_carries(monkeypatch, pattern, revision):
    routed = await run_review(monkeypatch, pattern, review_reply)

    feedback = "quokka-note\nstrong-point\nquokka-change"
    assert routed == review_routes(("left", "left", "left", revision), (feedback, feedback))


@needs_router_models
@pytest.mark.parametrize(("broken", "pattern", "draft", "feedback"), [
    ("writer", "did not submit|quokka-draft", "", ("Clear.", "Clear.")),
    ("reviewer", "Error during|quokka-diag|did not submit", "own-draft-key", ("Clear.",)),
])
async def test_review_routes_on_nothing_this_tool_wrote_when_a_writer_or_reviewer_did_not_submit(
    monkeypatch, broken, pattern, draft, feedback,
):
    def respond(body):
        prompt = next(message["content"] for message in body["messages"] if message["role"] == "user")
        under_review = prompt.startswith("Review the following draft") and "own-draft-key" in prompt
        if broken == "reviewer" and under_review and body["model"] == "plain":
            raise RuntimeError("quokka-diag")
        return review_reply(body, review={"key_feedback": "Clear."}, submits=broken != "writer")

    routed = await run_review(monkeypatch, pattern, respond)

    assert routed == review_routes(("left",) * 4, feedback, draft)


@needs_router_models
@pytest.mark.parametrize(("pattern", "targets"), [
    ("^Write the draft\nbrief-note$", ["right"] * 4),
    ("peer-draft-plain$", ["left", "right", "left", "left"]),
    ("own-draft-key$", ["left", "left", "left", "right"]),
    ("^quokka-note\nstrong-point\nquokka-change$", ["left", "left", "left", "right"]),
])
async def test_review_routes_match_the_task_and_each_carried_output_as_separate_messages(monkeypatch, pattern, targets):
    routed = await run_review(monkeypatch, pattern, review_reply)

    feedback = "quokka-note\nstrong-point\nquokka-change"
    assert routed == review_routes(targets, (feedback, feedback))


MAGI_TASK = {"role": "user", "content": "Choose\nA\nB"}
MAGI_PARSED = json.dumps({"vote": "A", "reasoning": "analysis"})


def magi_reply(body, replies):
    if body["metadata"]["task"] == "magi_arbitrator":
        return {"choices": [{"message": {"content": "Summary"}}]}
    [role] = [name for name in replies if f"You are {name}," in body["system"]]
    return {"choices": [{"message": {"content": replies[role]}}]}


async def run_magi(monkeypatch, pattern, respond, **kwargs):
    router, config = router_model("router", {"pattern": pattern, "model_id": "right"}, "left")
    routed = router_resolves(monkeypatch)
    results = []
    await run_entry(
        monkeypatch, "magi_decision_support", respond, valves={"DEFAULT_MODEL": "router", **kwargs.pop("valves", {})},
        skill_context="", settings={"router.models": [config]}, extra_models={"router": router, **PLAIN_MODELS},
        results=results, **kwargs,
    )
    return routed, results


@needs_router_models
@pytest.mark.parametrize(("pattern", "role_targets", "arbitrator"), [
    ("quokka", ["left"] * 3, "right"),
    ("^Choose\nA\nB$", ["right"] * 3, "right"),
    ("reasoning|benefits|risks|vote|sources|error|MELCHIOR|BALTHASAR|CASPER|MAGI", ["left"] * 3, "left"),
])
async def test_magi_routes_each_role_on_the_task_and_the_arbitrator_on_the_parsed_role_replies(
    monkeypatch, pattern, role_targets, arbitrator,
):
    replies = {
        "MELCHIOR": json.dumps({
            "vote": "A", "reasoning": "quokka analysis", "benefits": ["gain", 7, ["nested-quokka"]], "risks": "not-a-list",
            "sources": [{"title": "quokka-source"}], "error": "quokka-error",
        }),
        "BALTHASAR": "quokka-prose",
        "CASPER": MAGI_PARSED,
    }
    routed, _ = await run_magi(monkeypatch, pattern, lambda body: magi_reply(body, replies))

    assert routed == [
        *[([MAGI_TASK], target) for target in role_targets],
        ([MAGI_TASK, {"role": "assistant", "content": "quokka analysis\ngain"}, {"role": "assistant", "content": "analysis"}], arbitrator),
    ]


@needs_router_models
@pytest.mark.parametrize(("casper", "pattern"), [
    ("quokka-prose", "quokka-prose"),
    ("diagnostic", "maximum iterations|MAGI agent"),
])
async def test_magi_arbitrator_ignores_a_role_reply_that_is_not_a_json_object(monkeypatch, casper, pattern):
    calls = itertools.count()
    replies = {"MELCHIOR": MAGI_PARSED, "BALTHASAR": MAGI_PARSED}

    def respond(body):
        if "You are CASPER," in body["system"]:
            if casper == "quokka-prose":
                return {"choices": [{"message": {"content": casper}}]}
            return tool_call("ping") if next(calls) == 0 else {"choices": []}
        return magi_reply(body, replies)

    routed, results = await run_magi(monkeypatch, pattern, respond, valves={"MAX_ITERATIONS": 1}, regular_tools=loop_tools)

    analysis = {"role": "assistant", "content": "analysis"}
    assert routed == [([MAGI_TASK], "left")] * 3 + [([MAGI_TASK, analysis, analysis], "left")]
    assert set(json.loads(results[0])["agents"]) == {"MELCHIOR", "BALTHASAR", "CASPER"}


@needs_router_models
async def test_magi_still_decides_when_a_parsed_role_reply_nests_its_benefits_too_deeply_to_walk(monkeypatch):
    nested = "quokka"
    for _ in range(700):
        nested = [nested]
    replies = {role: MAGI_PARSED for role in ("MELCHIOR", "BALTHASAR", "CASPER")}
    replies["MELCHIOR"] = json.dumps({"vote": "A", "reasoning": "analysis", "benefits": nested})
    routed, results = await run_magi(monkeypatch, "quokka", lambda body: magi_reply(body, replies))

    assert json.loads(results[0])["decision"] == "A"
    analysis = {"role": "assistant", "content": "analysis"}
    assert routed[-1] == ([MAGI_TASK, analysis, analysis, analysis], "left")


def router_spy(monkeypatch):
    """Core's resolve_router_model as an awaited spy that the tools see with Core's own signature."""
    from open_webui.utils import router_models

    resolve = AsyncMock(wraps=router_models.resolve_router_model)
    resolve.__signature__ = inspect.signature(router_models.resolve_router_model)
    monkeypatch.setattr(router_models, "resolve_router_model", resolve)
    return resolve


@needs_router_models
@pytest.mark.parametrize("role", ["admin", "user"])
async def test_sub_agent_summary_routes_on_the_compacted_history_once_even_to_a_target_the_user_cannot_open(monkeypatch, role):
    router, config = router_model("router", {"pattern": "Task", "model_id": "left"}, "right")
    resolve = router_spy(monkeypatch)
    rounds = itertools.count()
    summaries = itertools.count()

    async def noisy():
        return "substantial tool output\n" * 1600

    def respond(body):
        if body["metadata"]["task"] == "sub_agent_summary":
            if next(summaries) == 0:
                return tool_call("noisy")
            return {"choices": [{"message": {"content": "A compact summary"}}]}
        iteration = next(rounds)
        if iteration < 4:
            response = tool_call("noisy")
            response["choices"][0]["message"]["tool_calls"][0]["id"] = f"noisy-{iteration}"
            response["choices"][0]["message"]["reasoning_content"] = "thought"
            return response
        return {"choices": [{"message": {"content": "done"}}]}

    results = []
    sent, _, _ = await run_entry(
        monkeypatch, "sub_agent", respond, role=role, results=results,
        regular_tools=lambda: {"noisy": {"spec": {"name": "noisy"}, "callable": noisy}},
        valves={"ENABLE_CONTEXT_COMPACTION": True, "CONTEXT_COMPACTION_TOKEN_THRESHOLD": 1000,
                "COMPACTION_SUMMARY_MODEL": "router"},
        settings={"router.models": [config]}, extra_models={"router": router, **PLAIN_MODELS, "child": child_of("llama.cpp")},
    )
    summary_calls = [body for body in sent if body["metadata"]["task"] == "sub_agent_summary"]
    assert "failed" not in results[0]
    assert len(summary_calls) >= 2
    assert {(body["model"], body["model_id"]) for body in summary_calls} == {("left", "left")}
    call = resolve.await_args
    arguments = inspect.signature(resolve).bind(*call.args, **call.kwargs).arguments
    routed = arguments["form_data"]["messages"]
    assert sub_agent.without_replayed_reasoning(routed) == summary_calls[0]["messages"]
    assert "reasoning_content" in next(message for message in routed if message.get("tool_calls"))
    resolve.assert_awaited_once()
    # Core 0.14.0 hands routing the request: the loop's own (the chat's state), not the summary's copy.
    assert arguments.get("request") is None or arguments["request"].state.metadata == {"model_id": "parent"}


@needs_router_models
async def test_sub_agent_summary_routes_on_the_messages_its_first_request_sends(monkeypatch):
    router, config = router_model("router", {"pattern": "COMPACTION SUMMARY", "model_id": "right"}, "left")
    resolve = router_spy(monkeypatch)
    sent, _, _ = await run_entry(
        monkeypatch, "sub_agent", lookup_rounds_then_answer(4), regular_tools=big_lookup_tools,
        valves={**COMPACTION_VALVES, "COMPACTION_SUMMARY_MODEL": "router"},
        settings={"router.models": [config]}, extra_models={"router": router, **PLAIN_MODELS},
    )

    summaries = [body for body in sent if body["metadata"].get("task") == "sub_agent_summary"]
    assert summaries and {body["model"] for body in summaries} == {"right"}
    resolve.assert_awaited_once()


@needs_router_models
@pytest.mark.parametrize(("route", "error"), [
    (None, "No route matched this request."),
    ("missing-model", "Model not found"),
])
async def test_parallel_sub_agents_keep_other_results_when_one_route_fails(monkeypatch, route, error):
    routes = [{"pattern": "Good task", "model_id": "plain"}]
    if route:
        routes.append({"pattern": "Bad task", "model_id": route})
    router, config = router_model("router", *routes)
    tasks = [
        {"description": label, "prompt": prompt}
        for label, prompt in (("first", "Good task"), ("second", "Bad task"), ("third", "Good task"))
    ]
    results = []
    sent, _, _ = await run_entry(
        monkeypatch, "parallel_sub_agents", answer, role="user", valves={"DEFAULT_MODEL": "router"},
        entry_kwargs={"tasks": tasks}, results=results, settings={"router.models": [config]},
        extra_models={"router": router, "left": PLAIN_MODELS["left"],
                      "plain": {**PLAIN_MODELS["plain"], "owner_id": "loop-user"}},
    )
    batch = json.loads(results[0])
    assert "results" in batch, batch
    first, failed, third = batch["results"]
    assert [item["description"] for item in (first, failed, third)] == ["first", "second", "third"]
    assert "result" in first and "result" in third and error in failed["error"]
    assert [body["model"] for body in sent] == ["plain", "plain"]


def upstream_error(*_):
    from starlette.responses import PlainTextResponse

    return PlainTextResponse("upstream exploded", status_code=500)


def collect_statuses(statuses):
    async def emit(event):
        if event["type"] == "status":
            statuses.append(event["data"])

    return emit


def failure_lines(statuses):
    return [status["description"] for status in statuses if "] Failed: " in status["description"]]


@needs_router_models
@pytest.mark.parametrize("failure", ["setup", "runtime"])
async def test_magi_abstains_for_one_failed_router_role_without_losing_other_votes(monkeypatch, failure):
    from open_webui.utils import router_models

    router, config = router_model("router", "plain", "missing-model" if failure == "setup" else "left", strategy="random")
    order = iter((0, 1, 0, 0))
    monkeypatch.setattr(router_models, "random", SimpleNamespace(choice=lambda routes: routes[next(order)]))
    results, statuses = [], []

    def respond(body):
        return upstream_error() if failure == "runtime" and body["model"] == "left" else answer(body)

    sent, _, _ = await run_entry(
        monkeypatch, "magi_decision_support", respond, role="user" if failure == "setup" else "admin",
        valves={"DEFAULT_MODEL": "router"},
        results=results, settings={"router.models": [config]}, event_emitter=collect_statuses(statuses),
        extra_models={"router": router, "left": PLAIN_MODELS["left"],
                      "plain": {**PLAIN_MODELS["plain"], "owner_id": "loop-user"}},
    )
    result = json.loads(results[0])
    assert "agents" in result, result
    assert set(result["agents"]) == {"MELCHIOR", "BALTHASAR", "CASPER"}
    failed = result["agents"]["BALTHASAR"]
    cause = {"setup": "Model not found", "runtime": "API error (status 500, PlainTextResponse): upstream exploded"}[failure]
    assert set(failed) == {"vote", "error", "benefits", "risks", "sources"} and failed["vote"] == "abstain"
    assert cause in failed["error"]
    assert [agent["vote"] for role, agent in result["agents"].items() if role != "BALTHASAR"] == ["A", "A"]
    assert result["vote_tally"] == {"A": 2, "B": 0, "abstain": 1}
    assert failure_lines(statuses) == [f"[BALTHASAR] Failed: {failed['error']}"]
    assert statuses[-1] == {"status": "complete", "description": "MAGI Complete: A (BALTHASAR failed)", "done": True}
    assert collections.Counter(body["model"] for body in sent) == collections.Counter(
        {"plain": 3, **({"left": 1} if failure == "runtime" else {})}
    )


@pytest.mark.parametrize("failure", ["response", "exception"])
async def test_magi_returns_an_error_instead_of_a_decision_when_every_role_fails(monkeypatch, failure):
    results, statuses = [], []

    def respond(body):
        if failure == "exception":
            raise RuntimeError("upstream exploded")
        return upstream_error()

    sent, _, _ = await run_entry(
        monkeypatch, "magi_decision_support", respond, event_emitter=collect_statuses(statuses), results=results,
        skill_context="",
    )
    result = json.loads(results[0])
    errors = {role: agent["error"] for role, agent in result["agents"].items()}
    assert set(result) == {"error", "agents", "action"} and result["error"] == "All MAGI roles failed."
    assert set(errors) == {"MELCHIOR", "BALTHASAR", "CASPER"}
    [cause] = set(errors.values())
    assert "upstream exploded" in cause
    assert all(agent == {"vote": "abstain", "error": cause, "benefits": [], "risks": [], "sources": []} for agent in result["agents"].values())
    assert failure_lines(statuses) == [f"[{role}] Failed: {cause}" for role in errors]
    assert statuses[-1] == {"status": "error", "description": f"MAGI Failed: all 3 roles failed ({cause})", "done": True}
    assert not any("MAGI Complete" in status["description"] for status in statuses)
    assert all(body["metadata"].get("task") != "magi_arbitrator" for body in sent)


@needs_router_models
async def test_council_labels_a_member_whose_model_request_failed_and_keeps_the_other_votes(monkeypatch):
    router, config = router_model("router", "left")
    results, statuses = [], []

    def respond(body):
        return upstream_error() if body["model"] == "left" else answer(body)

    _, _, _ = await run_entry(
        monkeypatch, "multi_model_council", respond, entry_kwargs={"models": "router,plain"},
        settings={"router.models": [config]}, extra_models={"router": router, **PLAIN_MODELS},
        event_emitter=collect_statuses(statuses), results=results, skill_context="",
    )
    result = json.loads(results[0])
    cause = "API error (status 500, PlainTextResponse): upstream exploded"
    assert result["members"]["router"] == {
        "vote": "abstain", "reasoning": f"Execution failed: {cause}", "error": cause,
        "benefits": [], "risks": [], "sources": [],
    }
    assert result["members"]["plain"]["vote"] == "A" and "error" not in result["members"]["plain"]
    assert (result["decision"], result["vote_tally"]) == ("A", {"A": 1, "B": 0, "abstain": 1})
    assert failure_lines(statuses) == [f"[router] Failed: {cause}"]
    assert statuses[-1] == {"status": "complete", "description": "Council Complete: A (router failed)", "done": True}


async def test_council_returns_an_error_instead_of_a_decision_when_every_member_fails(monkeypatch):
    results, statuses = [], []

    sent, _, _ = await run_entry(
        monkeypatch, "multi_model_council", upstream_error, entry_kwargs={"models": "parent,child"},
        event_emitter=collect_statuses(statuses), results=results, skill_context="",
    )
    result = json.loads(results[0])
    cause = "API error (status 500, PlainTextResponse): upstream exploded"
    assert set(result) == {"error", "members", "action"} and result["error"] == "All council members failed."
    assert result["members"] == {
        model: {"vote": "abstain", "reasoning": f"Execution failed: {cause}", "error": cause,
                "benefits": [], "risks": [], "sources": []}
        for model in ("parent", "child")
    }
    assert failure_lines(statuses) == [f"[{model}] Failed: {cause}" for model in ("parent", "child")]
    assert statuses[-1] == {"status": "error", "description": f"Council Failed: all 2 members failed ({cause})", "done": True}
    assert not any("Council Complete" in status["description"] for status in statuses)


PROVIDER_ERRORS = {
    "finish_reason": ({"finish_reason": "error", "error": {"message": "provider broke"}}, {}, "API error: provider broke"),
    "default_text": ({"finish_reason": "error"}, {}, "API error: Provider returned an error"),
    "top_level": ({}, {"error": {"detail": "provider broke"}}, "API error: provider broke"),
}


def provider_error(kind):
    """A 200 completion whose provider reported *kind* of error alongside a lookup call and partial text."""
    choice_fields, top_fields, _ = PROVIDER_ERRORS[kind]
    response = tool_call("lookup", {"query": "key"})
    response["choices"][0]["message"]["content"] = "PARTIAL"
    response["choices"][0].update(choice_fields)
    return {**response, **top_fields}


def recorded_lookups(executed):
    def tools():
        loaded = loop_tools()

        async def lookup(query=""):
            executed.append(query)
            return "found"

        loaded["lookup"]["callable"] = lookup
        return loaded

    return tools


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("kind", sorted(PROVIDER_ERRORS))
async def test_a_provider_error_stops_a_child_before_its_calls_or_text_are_used(monkeypatch, entry, kind):
    cause = PROVIDER_ERRORS[kind][2]
    executed, results, statuses = [], [], []

    def respond(body):
        return provider_error(kind) if "lookup" in body["tools"] else answer(body)

    sent, _, _ = await run_entry(
        monkeypatch, entry, respond, regular_tools=recorded_lookups(executed), results=results,
        event_emitter=collect_statuses(statuses), skill_context="",
    )

    assert sent and executed == []
    assert not any(message["role"] == "tool" for body in sent for message in body["messages"])
    assert cause in results[0] + json.dumps(statuses) and "PARTIAL" not in results[0]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("kind", sorted(PROVIDER_ERRORS))
async def test_a_provider_error_on_the_final_request_is_reported_instead_of_its_partial_answer(monkeypatch, entry, kind):
    cause = PROVIDER_ERRORS[kind][2]
    executed, results, statuses = [], [], []

    def respond(body):
        if called(body, "lookup"):
            return provider_error(kind)
        if "lookup" in body["tools"]:
            return tool_call("lookup", {"query": "key"})
        return answer(body)

    sent, _, _ = await run_entry(
        monkeypatch, entry, respond, regular_tools=recorded_lookups(executed), results=results,
        event_emitter=collect_statuses(statuses), skill_context="", valves={"MAX_ITERATIONS": 1},
    )

    assert executed and set(executed) == {"key"}
    assert any(called(body, "lookup") for body in sent)
    assert cause in results[0] + json.dumps(statuses) and "PARTIAL" not in results[0]


@pytest.mark.parametrize("entry", SUB_AGENT_ENTRIES)
@pytest.mark.parametrize("kind", sorted(PROVIDER_ERRORS))
async def test_a_provider_error_on_the_compaction_summary_fails_the_sub_agent_with_it(monkeypatch, entry, kind):
    cause = PROVIDER_ERRORS[kind][2]
    lookups, results = lookup_rounds_then_answer(4), []

    def respond(body):
        return provider_error(kind) if body["metadata"].get("task") == "sub_agent_summary" else lookups(body)

    sent, _, _ = await run_entry(
        monkeypatch, entry, respond, regular_tools=big_lookup_tools, valves=COMPACTION_VALVES, results=results,
    )

    assert any(body["metadata"].get("task") == "sub_agent_summary" for body in sent)
    assert f"Sub-agent compaction summary failed: {cause}" in results[0] and "PARTIAL" not in results[0]


@pytest.mark.parametrize("drafts", [0, 1])
async def test_llm_review_reports_failure_only_when_no_agent_submits_an_initial_draft(monkeypatch, drafts):
    results, statuses = [], []
    compose_rounds = itertools.count()

    def respond(body):
        if "submit_draft" in body["tools"] and next(compose_rounds) < drafts:
            return answer(body)
        return {"choices": [{"message": {"content": "No draft here."}}]}

    await run_entry(
        monkeypatch, "llm_review", respond, event_emitter=collect_statuses(statuses), results=results, skill_context="",
    )
    result = json.loads(results[0])
    assert ("error" in result) is (drafts == 0)
    assert result["revisions_complete"] is False
    assert sorted(draft["last_successful_round"] for draft in result["final_drafts"].values()) == [-1] * (3 - drafts) + [0] * drafts
    assert statuses[-1] == {
        "description": "LLM Review Failed: no agent submitted an initial draft" if drafts == 0 else "LLM Review Complete", "done": True,
    }
    if drafts == 0:
        assert result["error"] == "No agent submitted an initial draft."
        assert all("did not submit" in draft["draft"] for draft in result["final_drafts"].values())


@needs_router_models
@pytest.mark.parametrize("bypass", [False, True])
@pytest.mark.parametrize("entry", ENTRIES)
async def test_only_council_and_review_refuse_a_routed_target_the_user_cannot_open(monkeypatch, entry, bypass):
    from open_webui import env
    from open_webui.models.models import ModelForm, Models

    monkeypatch.setattr(env, "BYPASS_MODEL_ACCESS_CONTROL", bypass)
    router, router_config = router_model("router", "left")
    peer = "router-access-peer"
    models = {"router": router, **PLAIN_MODELS}
    if entry in ("multi_model_council", "llm_review"):
        peer = f"{peer}-{entry}-{bypass}"
        await Models.insert_new_model(ModelForm(id=peer, name=peer, meta={}, params={}), "loop-user")
        models[peer] = {**PLAIN_MODELS["plain"], "id": peer}
    peers = {"multi_model_council": [peer], "llm_review": [peer, peer]}
    valves, entry_kwargs = configured_with(entry, "router", *peers.get(entry, []))
    results, statuses = [], []

    sent, _, _ = await run_entry(
        monkeypatch, entry, answer, role="user", valves=valves, entry_kwargs=entry_kwargs,
        event_emitter=collect_statuses(statuses),
        settings={"router.models": [router_config]}, extra_models=models,
        results=results, skill_context="",
    )

    if bypass or entry not in ("multi_model_council", "llm_review"):
        assert "Model not found" not in results[0]
        assert "left" in {body["model"] for body in sent}
        assert {body["model"] for body in sent} <= {"left", peer}
        if entry == "magi_decision_support":
            decided = json.loads(results[0])
            assert decided["decision"] == "A" and decided["vote_tally"] == {"A": 3, "B": 0, "abstain": 0}
            assert any(body["metadata"].get("task") == "magi_arbitrator" for body in sent)
        elif entry == "parallel_sub_agents":
            [done] = json.loads(results[0])["results"]
            assert done["description"] == "Task" and "result" in done and "error" not in done
        elif entry == "multi_model_council":
            assert json.loads(results[0])["members"]["router"]["vote"] == "A"
        elif entry == "llm_review":
            assert json.loads(results[0])["final_drafts"]["router"]["last_phase_outcome"] != "failed"
        return
    assert all(body["model"] not in ("left", "right") for body in sent)
    assert "Model not found" in results[0]
    if entry == "multi_model_council":
        members = json.loads(results[0])["members"]
        assert members["router"]["vote"] == "abstain" and members["router"]["error"] == "Model not found"
        assert members[peer]["vote"] == "A" and "error" not in members[peer]
        assert failure_lines(statuses) == ["[router] Failed: Model not found"]
    else:
        drafts = json.loads(results[0])["final_drafts"]
        assert drafts["router"]["last_phase_outcome"] == "failed"
        assert any(draft["last_phase_outcome"] != "failed" for key, draft in drafts.items() if key != "router")


@pytest.mark.parametrize("entry", ["multi_model_council", "llm_review"])
@pytest.mark.parametrize("case", ["base-denied", "direct-denied", "admin", "allowed", "bypass"])
async def test_council_and_review_check_target_model_access(monkeypatch, entry, case):
    from open_webui import env
    from open_webui.models.models import ModelForm, Models
    from open_webui.utils import models as core_models

    target, peer, base_id = (f"{entry}-{case}-{name}" for name in ("target", "peer", "base"))
    await Models.insert_new_model(ModelForm(id=base_id, name=base_id, meta={}, params={}), "other-user")
    await Models.insert_new_model(
        ModelForm(id=target, name=target, meta={}, params={},
                  base_model_id=base_id if case in ("base-denied", "admin") else None),
        "other-user" if case in ("direct-denied", "bypass") else "loop-user",
    )
    await Models.insert_new_model(ModelForm(id=peer, name=peer, meta={}, params={}), "loop-user")
    checks = []
    check_access = core_models.check_model_access

    def record_access(user, model, *args, **kwargs):
        checks.append(model["id"])
        return check_access(user, model, *args, **kwargs)

    monkeypatch.setattr(core_models, "check_model_access", record_access)
    monkeypatch.setattr(env, "BYPASS_MODEL_ACCESS_CONTROL", case == "bypass")
    valves, entry_kwargs = configured_with(entry, target, peer, *([peer] if entry == "llm_review" else []))
    models = {model_id: {**PLAIN_MODELS["plain"], "id": model_id} for model_id in (target, peer)}
    results, statuses = [], []
    sent, _, _ = await run_entry(
        monkeypatch, entry, answer, role="admin" if case == "admin" else "user",
        valves=valves, entry_kwargs=entry_kwargs, extra_models=models, results=results,
        event_emitter=collect_statuses(statuses),
    )

    dispatched = {body["model"] for body in sent}
    assert peer in dispatched
    if case == "direct-denied" or (case == "base-denied" and hasattr(core_models, "has_base_model_access")):
        assert target not in dispatched
        result = json.loads(results[0])
        if entry == "multi_model_council":
            assert result["members"][target]["vote"] == "abstain"
            assert result["members"][target]["error"] == "Model not found"
        else:
            assert result["final_drafts"][target]["last_phase_outcome"] == "failed"
            assert "Model not found" in results[0]
        if entry == "multi_model_council":
            assert f"[{target}] Failed: Model not found" in failure_lines(statuses)
    else:
        assert target in dispatched
    assert set(checks) == (set() if case in ("admin", "bypass") else {target, peer})
    if case == "admin" and hasattr(core_models, "has_base_model_access"):
        sent, _, _ = await run_entry(
            monkeypatch, entry, answer, role="user", valves=valves, entry_kwargs=entry_kwargs, extra_models=models,
        )
        assert peer in {body["model"] for body in sent}
        assert target not in {body["model"] for body in sent}


@pytest.mark.parametrize("entry", ["multi_model_council", "llm_review"])
@pytest.mark.parametrize("denied", ["wrapper", "target"])
@pytest.mark.parametrize("version, check_target", [
    ("0.8.10", False),
    ("0.8.11", True),
    pytest.param(None, CORE_PRE_RESOLVES_ARENA, marks=needs_legacy_arena_access, id="native-arena"),
])
async def test_council_and_review_check_arena_access(monkeypatch, entry, denied, version, check_target):
    from open_webui import env
    from open_webui.utils import models as core_models

    if version is not None:
        monkeypatch.setattr(env, "VERSION", version)
    monkeypatch.setattr(env, "BYPASS_MODEL_ACCESS_CONTROL", False)
    checked = []

    def check_access(user, model):
        model_id = model["id"]
        if model_id != "plain":
            checked.append(model_id)
        if model_id == denied:
            raise Exception("Model not found")

    monkeypatch.setattr(core_models, "check_model_access", check_access)
    models = {
        **PLAIN_MODELS,
        "wrapper": {"id": "wrapper", "owned_by": "arena", "info": {"meta": {"model_ids": ["target"]}}},
        "target": {**PLAIN_MODELS["left"], "id": "target"},
    }
    valves, entry_kwargs = configured_with(entry, "wrapper", "plain", *(["plain"] if entry == "llm_review" else []))
    results = []
    sent, _, _ = await run_entry(
        monkeypatch, entry, answer, role="user", valves=valves, entry_kwargs=entry_kwargs,
        extra_models=models, results=results,
    )

    rejected = denied == "wrapper" or check_target
    dispatched = {body["model"] for body in sent}
    assert "plain" in dispatched
    assert ("target" not in dispatched) is rejected
    if rejected:
        assert "Model not found" in results[0]
    expected = ["wrapper", "target"] if denied == "target" and check_target else ["wrapper"]
    assert checked and checked == expected * (len(checked) // len(expected))


TETHER_SERVICE = "lmstudio"
TETHER_CONNECTION = {"type": "openai", "name": "LM Studio", "service": TETHER_SERVICE}
DEVICE_REPLY = {"choices": [{"message": {"content": json.dumps({"vote": "B", "reasoning": "answered through Tether"})}}]}
DEVICE_DRAFT = "Draft written through Tether"


def openai_device_app(model_ids):
    """An OpenAI-compatible server on the user's device: ``/models`` lists *model_ids*; ``/chat/completions`` answers."""
    from aiohttp import web

    async def models(_):
        return web.json_response({"data": [{"id": model_id} for model_id in model_ids]})

    async def completions(request):
        names = tool_names(await request.json())
        submitted = names & {"submit_draft", "submit_review"}
        response = answer({"tools": names}, ("submit_draft", {"draft": DEVICE_DRAFT})) if submitted else DEVICE_REPLY
        return web.json_response(response)

    app = web.Application()
    app.router.add_get("/models", models)
    app.router.add_post("/chat/completions", completions)
    return app


def users_tether_device(model_ids):
    """The harness user's Tether device, serving *model_ids* through one OpenAI-compatible connection."""
    return tether_device("loop-user", {TETHER_SERVICE: openai_device_app(model_ids)}, connections=[TETHER_CONNECTION])


@needs_tether_models
@pytest.mark.parametrize("entry", ["multi_model_council", "llm_review"])
async def test_shared_models_run_without_listing_tether_connections(monkeypatch, entry):
    from open_webui.utils import models as core_models

    monkeypatch.setattr(core_models, "get_all_models", AsyncMock(
        side_effect=lambda request, **_: list(request.app.state.MODELS.values()),
    ))
    valves, entry_kwargs = configured_with(entry, "left", "plain")
    results = []
    async with users_tether_device(["tether-model"]) as device:
        sent, _, _ = await run_entry(
            monkeypatch, entry, answer, core_model_list=True, valves=valves, entry_kwargs=entry_kwargs,
            extra_models=PLAIN_MODELS, results=results,
        )

    assert {"left", "plain"} <= {body["model"] for body in sent}, results
    assert device.requests == []


@needs_tether_models
@pytest.mark.parametrize("entry", ["multi_model_council", "llm_review"])
async def test_unknown_model_error_still_lists_other_tether_models(monkeypatch, entry):
    from open_webui.utils import models as core_models

    monkeypatch.setattr(core_models, "get_all_models", AsyncMock(
        side_effect=lambda request, **_: list(request.app.state.MODELS.values()),
    ))
    valves, entry_kwargs = configured_with(entry, "missing", "plain")
    results = []
    async with users_tether_device(["tether-model"]) as device:
        sent, _, _ = await run_entry(
            monkeypatch, entry, answer, core_model_list=True, valves=valves, entry_kwargs=entry_kwargs,
            extra_models=PLAIN_MODELS, results=results,
        )

    [result] = results
    error = json.loads(result)
    assert error["error"] == "Unknown model IDs."
    assert error["unknown_models"] == ["missing"]
    assert {"plain", "tether-model"} <= set(error["available_models"])
    assert not sent
    assert {(request["method"], request["path"]) for request in device.requests} == {("GET", "/models")}


@needs_tether_models
@pytest.mark.parametrize("entry", ["multi_model_council", "llm_review"])
async def test_a_model_only_the_users_tether_lists_runs_council_and_review_through_their_tether(monkeypatch, entry):
    from open_webui.routers import openai as core_openai
    from open_webui.utils import models as core_models

    monkeypatch.setattr(core_models, "get_all_models", AsyncMock(
        side_effect=lambda request, **_: list(request.app.state.MODELS.values()),
    ))
    valves, entry_kwargs = configured_with(entry, "tether-model", "plain")
    models, results = [], []
    async with users_tether_device(["tether-model"]) as device:
        sent, _, _ = await run_entry(
            monkeypatch, entry, answer, core_model_list=True, valves=valves, entry_kwargs=entry_kwargs,
            extra_models=PLAIN_MODELS, skill_context="", settings={"openai.enable": True},
            routed={"tether-model": core_openai.generate_chat_completion},
            observe=lambda _type, _form, extra_params, _request: models.append(extra_params["__model__"]),
            results=results,
        )

    assert {
        (
            model.get("id"), model.get("owner_id"), model.get("connection_type"), model.get("base_url"),
            model.get("service"), "info" in model,
        )
        for model in models if model.get("id") == "tether-model"
    } == {("tether-model", "loop-user", "local", f"tether://{device.connection_id}", TETHER_SERVICE, False)}
    relayed = [json.loads(request["body"]) for request in device.requests if request["path"] == "/chat/completions"]
    assert relayed and {body["model"] for body in relayed} == {"tether-model"}
    assert any("get_current_timestamp" in tool_names(body) for body in relayed)
    assert any("get_current_timestamp" in body["tools"] for body in sent if body["model"] == "plain")
    result = json.loads(results[0])
    if entry == "multi_model_council":
        assert result["members"]["tether-model"]["vote"] == "B"
    else:
        assert result["final_drafts"]["tether-model"]["draft"] == DEVICE_DRAFT


@needs_tether_models
@pytest.mark.parametrize("entry", ["multi_model_council", "llm_review"])
async def test_a_tether_model_never_stands_in_for_a_shared_model_the_user_may_not_open(monkeypatch, entry):
    from open_webui.utils import models as core_models

    monkeypatch.setattr(core_models, "get_all_models", AsyncMock(
        side_effect=lambda request, **_: list(request.app.state.MODELS.values()),
    ))
    private = {"id": "m", "owned_by": "openai", "info": {"meta": {}}}
    own = {"id": "plain", "owned_by": "openai", "info": {"id": "plain-row", "user_id": "loop-user", "meta": {}}}
    chat = {"id": "parent", "owned_by": "arena", "info": {
        "id": "parent-row", "user_id": "loop-user", "meta": {"model_ids": ["child"]},
    }}
    valves, entry_kwargs = configured_with(entry, "m", "plain")
    results = []

    async with users_tether_device(["m"]) as device:
        sent, _, _ = await run_entry(
            monkeypatch, entry, answer, role="user", core_model_list=True, valves=valves, entry_kwargs=entry_kwargs,
            extra_models={"m": private, "plain": own, "parent": chat}, results=results, skill_context="",
        )

    error = json.loads(results[0])
    assert error["error"] == "Unknown model IDs." and "m" in error["unknown_models"]
    assert "m" not in error["available_models"]
    assert sent == []
    assert {request["path"] for request in device.requests} == {"/models"}


@needs_tool_creation_tool
async def test_parallel_tools_run_cores_tool_creation_without_a_valve_of_their_own(monkeypatch):
    chat_model = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    metadata = await core_chat_tools(monkeypatch, parallel_request(chat_model), make_user("admin"), chat_model)
    draft = {"id": "not an id", "name": "Draft", "description": "Draft.", "content": "class Tools:\n    pass\n"}

    if hasattr(builtin, "create_tool"):
        [result] = await call_parallel(metadata, ("create_tool", draft))
    else:
        [result] = await call_parallel(metadata, ("manage_tool", {
            "method": "create", "id": draft.pop("id"), "tool": draft,
        }))

    assert "alphanumeric" in result["error"]


@pytest.mark.parametrize("withheld", ["no_session", "legacy", "builtin_tools_off"])
async def test_parallel_tools_never_run_builtins_core_withheld_from_the_chat(monkeypatch, withheld):
    capabilities = {"builtin_tools": withheld != "builtin_tools_off"}
    chat_model = {"id": "chat", "owned_by": "openai", "info": {"meta": {"capabilities": capabilities}}}
    fields = {"no_session": {"session_id": None}, "legacy": {"params": {"function_calling": "legacy"}}}
    metadata = await core_chat_tools(
        monkeypatch, parallel_request(chat_model), make_user("admin"), chat_model, **fields.get(withheld, {}),
    )
    assert "get_current_timestamp" not in metadata["tools"]

    [result] = await call_parallel(metadata, ("get_current_timestamp", {}))

    assert "'get_current_timestamp' not found" in result


@pytest.mark.parametrize("picked_time, task_time", [(True, False), (False, True)])
@pytest.mark.parametrize("chat", [pytest.param("arena", marks=needs_arena_models), pytest.param("router", marks=needs_router_models)])
async def test_parallel_tools_run_the_builtins_core_gave_the_chat(monkeypatch, chat, picked_time, task_time):
    keep_core_config(monkeypatch, {TASK_MODEL_EXTERNAL: "task"})
    arena = {"id": "arena", "owned_by": "arena", "info": {"meta": {"model_ids": ["picked"]}}}
    router, router_config = router_model("router", "picked")
    if chat == "router":
        keep_core_config(monkeypatch, {"router.models": [router_config]})
    first = {"arena": arena, "router": router}[chat]
    picked = {"id": "picked", "owned_by": "openai", "info": {"meta": {"builtinTools": {"time": picked_time}}}}
    task = {"id": "task", "owned_by": "openai", "info": {"meta": {"builtinTools": {"time": task_time}}}}
    metadata = await core_chat_tools(monkeypatch, parallel_request(first, picked, task), make_user("admin"), first)
    # Nothing a tool receives names the model Core picked.
    assert parallel_tools_model(metadata) == "task" and "selected_model_id" not in metadata
    assert ("get_current_timestamp" in metadata["tools"]) is picked_time

    [result] = await call_parallel(metadata, ("get_current_timestamp", {}))

    assert ("'get_current_timestamp' not found" not in str(result)) is picked_time


@pytest.mark.parametrize("chat", [pytest.param("arena", marks=needs_arena_models), pytest.param("router", marks=needs_router_models)])
async def test_parallel_tools_run_the_chats_tool_where_a_withheld_terminal_tool_shares_its_name(monkeypatch, chat):
    arena = {"id": "arena", "owned_by": "arena", "info": {"meta": {"model_ids": ["picked"]}}}
    router, router_config = router_model("router", "picked")
    if chat == "router":
        keep_core_config(monkeypatch, {"router.models": [router_config]})
    first = {"arena": arena, "router": router}[chat]
    picked = {"id": "picked", "owned_by": "openai", "info": {"meta": {"capabilities": {"terminal": False}}}}
    async with saved_user() as user, terminal_server(term=None) as server:
        keep_core_config(monkeypatch, {CONNECTIONS_SETTING: machine_connections(server, "term")})
        metadata = await core_chat_tools(
            monkeypatch, parallel_request(first, picked), user, first,
            workspace={"workspace": workspace_tool("run_command", "workspace:")},
            **{ID_KEY: "term"}, form={ID_KEY: "term"},
        )
        assert metadata["tools"]["run_command"]["tool_id"] == "workspace"

        assert await call_parallel(metadata, ("run_command", {"command": "pwd"})) == ["workspace:pwd"]
    assert server.commands == []


async def test_parallel_tools_keep_the_names_core_gave_colliding_tools(monkeypatch):
    chat_model = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    metadata = await core_chat_tools(
        monkeypatch, parallel_request(chat_model), make_user("admin"), chat_model, workspace={
            "workspace": workspace_tool("run_command", "workspace:"), "second": workspace_tool("run_command", "second:"),
        }, valves={"EXCLUDED_TOOL_IDS": "workspace"},
    )
    assert metadata["tools"]["second_run_command"]["tool_id"] == "second"

    second, excluded = await call_parallel(
        metadata, ("second_run_command", {"command": "pwd"}), ("run_command", {"command": "pwd"}),
    )

    assert second == "second:pwd"
    assert "'run_command' not found" in excluded


@pytest.mark.parametrize(
    ("saved", "excluded"), [("terminal:term", True), ("machine:term", True), ("terminal:other", False)],
)
async def test_parallel_tools_exclude_a_machines_tools_saved_under_either_id_prefix(monkeypatch, saved, excluded):
    chat_model = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    async with saved_user() as user, terminal_server(term=None) as server:
        keep_core_config(monkeypatch, {CONNECTIONS_SETTING: machine_connections(server, "term")})
        metadata = await core_chat_tools(
            monkeypatch, parallel_request(chat_model), user, chat_model,
            valves={"EXCLUDED_TOOL_IDS": saved}, **{ID_KEY: "term"}, form={ID_KEY: "term"},
        )
        assert metadata["tools"]["run_command"]["tool_id"] == f"{ID_PREFIX}term"

        [result] = await call_parallel(metadata, ("run_command", {"command": "pwd"}))

    assert ("'run_command' not found" in result) is excluded
    assert server.commands == ([] if excluded else [("term", "loop-user", "pwd")])


async def test_parallel_tools_available_ids_only_narrow_the_chats_tools(monkeypatch):
    chat_model = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    metadata = await core_chat_tools(
        monkeypatch, parallel_request(chat_model), make_user("admin"), chat_model, workspace={
            "workspace": workspace_tool("run_command", "workspace:"), "other": workspace_tool("other_command", "other:"),
        }, unattached={"hidden": workspace_tool("hidden_command", "hidden:")},
        valves={"AVAILABLE_TOOL_IDS": "workspace,hidden"},
    )

    allowed, other, hidden = await call_parallel(
        metadata, ("run_command", {"command": "pwd"}), ("other_command", {}), ("hidden_command", {}),
    )

    assert allowed == "workspace:pwd"
    assert "'other_command' not found" in other
    assert "'hidden_command' not found" in hidden


@pytest.mark.parametrize("server_id", ["docs", "suite:docs"])
async def test_parallel_tools_exclude_an_mcp_server_core_connected(monkeypatch, page_tools, server_id):
    from open_webui.utils import middleware
    from open_webui.utils import tools as core_tools

    monkeypatch.setattr(middleware, "connect_mcp_server", core_tools.connect_mcp_server)
    chat_model = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    metadata = await core_chat_tools(
        monkeypatch, parallel_request(chat_model), make_user("admin"), chat_model,
        tool_ids=[f"server:mcp:{server_id}"], valves={"EXCLUDED_TOOL_IDS": f"server:mcp:{server_id}"},
    )
    name = next(tool for tool in metadata["tools"] if tool.endswith("fetch_page"))

    [result] = await call_parallel(metadata, (name, {"path": "guide"}))

    assert f"'{name}' not found" in result
    assert page_tools.received == []


async def test_parallel_tools_run_no_tool_the_chat_was_not_given(monkeypatch):
    chat_model = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    user = make_user("admin")
    await save_workspace_tools(monkeypatch, user, {
        "parallel": PARALLEL_TOOLS_SOURCE, "workspace": workspace_tool("run_command", "workspace:"),
    })
    metadata = {
        "model": chat_model, "model_id": "chat", "chat_id": "", "message_id": "reply", "session_id": "browser",
        "tool_ids": ["parallel", "workspace"], "files": None, "features": {}, "params": {}, "tool_servers": [],
    }

    raw = await parallel_tools.Tools().run_tools_parallel(
        [parallel_tools.ToolCallItem(name="run_command", args={"command": "pwd"})],
        __request__=parallel_request(chat_model), __user__=user.model_dump(), __model__=chat_model,
        __metadata__=metadata, __id__="parallel",
    )

    assert "'run_command' not found" in json.loads(raw)["results"][0]["result"]


def parallel_tools_for(extra_params):
    """Parallel Tools as an agent loads it, bound to the agent's parameters."""
    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

    async def bound():
        return {"run_tools_parallel": {
            "tool_id": "parallel_tools",
            "callable": await get_async_tool_function_and_apply_extra_params(
                parallel_tools.Tools().run_tools_parallel, extra_params,
            ),
            "spec": {"name": "run_tools_parallel", "parameters": {
                "type": "object", "properties": {"tool_calls": {"type": "array"}},
            }},
        }}

    return bound()


def parallel_results(sent):
    return [
        json.loads(message["content"])["results"][0]["result"] for body in sent for message in body["messages"]
        if message["role"] == "tool" and message["tool_call_id"] == "run_tools_parallel"
    ]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("valve", ["ENABLE_NOTES_TOOLS", pytest.param("ENABLE_TOOL_CREATION_TOOLS", marks=needs_tool_creation_tool)])
@pytest.mark.parametrize("on", [False, True])
async def test_parallel_tools_in_a_child_keep_the_tools_its_valves_turned_off(monkeypatch, entry, valve, on):
    name, arguments = note_view("unread") if valve == "ENABLE_NOTES_TOOLS" else tool_creation_call("missing")
    sent, _, _ = await run_entry(
        monkeypatch, entry, calls_in_order(
            ("run_tools_parallel", {"tool_calls": [{"name": name, "args": arguments}]}),
        ),
        extra_models={"child": child_model()}, settings={"notes.enable": True},
        valves={valve: on}, bound_tools=parallel_tools_for,
    )

    results = parallel_results(sent)
    assert results and all((f"'{name}' not found" in result) is not on for result in results)


@pytest.mark.parametrize("submission", ["submit_draft", "submit_review"])
async def test_parallel_tools_cannot_submit_for_a_review_agent(monkeypatch, submission):
    sent, _, _ = await run_entry(
        monkeypatch, "llm_review", calls_in_order(
            ("run_tools_parallel", {"tool_calls": [{"name": submission, "args": {"draft": "Parallel draft"}}]}),
        ),
        bound_tools=parallel_tools_for,
    )

    results = parallel_results(sent)
    assert results and all(f"'{submission}' not found" in result for result in results)


@pytest.mark.parametrize("entry", ENTRIES)
async def test_a_childs_model_changes_stay_in_its_own_loop(monkeypatch, entry):
    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

    child = copy.deepcopy(ROUTED_CHILD)
    child_before = copy.deepcopy(child)
    parent_metadata = {
        "model_id": "parent", "model": {"id": "parent", "owned_by": "arena", "info": {"meta": {}}},
        "files": None, "tool_ids": ["regular"], "features": {}, "chat_id": "local:entry",
        "session_id": "browser", "tool_servers": [],
    }
    parent_before = copy.deepcopy(parent_metadata)
    seen = []

    async def bound_tools(extra_params):
        async def lookup(query: str = "", __metadata__=None):
            seen.append(copy.deepcopy(__metadata__["model"]))
            __metadata__["model"]["info"]["meta"]["changed"] = True
            return "found"

        tools = loop_tools()
        tools["lookup"]["callable"] = await get_async_tool_function_and_apply_extra_params(lookup, extra_params)
        return tools

    await run_entry(
        monkeypatch, entry, lookup_first, bound_tools=bound_tools, parent_metadata=parent_metadata,
        extra_models={"child": child},
    )

    assert seen and all(model == child_before for model in seen)
    assert child == child_before
    assert_parent_metadata_unchanged(parent_metadata, parent_before)


@pytest.mark.parametrize("valves", [None, {"STATUS_TRUNCATE_CHARS": 0}])
@pytest.mark.parametrize("entry", ENTRIES)
async def test_step_statuses_are_capped_while_the_model_still_sees_everything(monkeypatch, entry, valves):
    import unicodedata

    long_text = "あ" * 5000
    statuses = []

    async def emit(event):
        if event.get("type") == "status":
            statuses.append(event["data"]["description"])

    def tools():
        async def lookup(query: str = ""):
            return long_text

        tools = loop_tools()
        tools["lookup"]["callable"] = lookup
        return tools

    def respond(body):
        if not any(message["role"] == "tool" for message in body["messages"]) and "lookup" in body["tools"]:
            response = tool_call("lookup", {"query": long_text})
            response["choices"][0]["message"]["content"] = long_text
            return response
        return answer(body)

    sent, _, _ = await run_entry(monkeypatch, entry, respond, regular_tools=tools, event_emitter=emit, valves=valves)

    assert any(
        message["role"] == "tool" and message["content"] == long_text
        for body in sent for message in body["messages"]
    )
    assert any("lookup" in status for status in statuses)
    if valves is None:
        widths = [sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in s) for s in statuses]
        assert max(widths) <= 130
    else:
        assert any(long_text in status for status in statuses)
