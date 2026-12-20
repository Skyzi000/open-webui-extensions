"""Agent tools follow Core 0.13.1+ for hidden skills, call_tool batches, call handling and tool approvals."""

import asyncio
import copy
import importlib.util
import json
from unittest.mock import AsyncMock

import pytest
from core_features import (
    CONNECTIONS_SETTING, CORE_STOPS_AT_AN_OFFLINE_TETHER, ID_KEY, needs_direct_connections, needs_nested_call_tool,
    needs_tether_device, needs_tether_without_device_sockets, patch_core_machines, saved_user,
)
from terminal_server import open_terminal
from tether_device import tether_device
from open_webui.utils import middleware

import test_core_agent_loops as h

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("open_webui.utils.tool_calling") is None,
    reason="Core before 0.13.1 has none of these tool-calling contracts",
)



def core_replays_calls_as_written():
    try:
        from open_webui.utils.misc import get_provider_function
    except ImportError:
        return False
    written = '{"query":"key"}'
    return get_provider_function({"name": "lookup", "arguments": written})["arguments"] == written


def core_gives_hidden_calls_the_reasoning_field():
    try:
        from open_webui.utils.misc import convert_output_to_messages
    except ImportError:
        return False
    if not hasattr(middleware, "hidden_tool_result"):
        return False
    output = middleware.hidden_tool_result("list_available_skills", "skills")
    return convert_output_to_messages(output, raw=True, reasoning_format="reasoning_content")[0].get("reasoning_content") == ""


CORE_REPLAYS_CALLS_AS_WRITTEN = core_replays_calls_as_written()
needs_calls_replayed_as_written = pytest.mark.skipif(
    not CORE_REPLAYS_CALLS_AS_WRITTEN, reason="Core before 0.13.3 replays a call's arguments normalized"
)
needs_reasoning_field_on_hidden_calls = pytest.mark.skipif(
    not core_gives_hidden_calls_the_reasoning_field(),
    reason="Core before 0.13.3 gives hidden tool calls no reasoning_content",
)
APPROVAL_SETTINGS = {
    "chat.tool_permissions.enable": True,
    "chat.tool_permissions.auto.enable": True,
    "chat.tool_permissions.auto.engine": "",
}
NOT_APPROVED = "Error: tool call was not approved."
ASKING_TOOL = """class Tools:
    async def lookup(self, command: str = '', __event_call__=None) -> str:
        await __event_call__({"type": "input", "data": {"title": "Which one?"}})
        return "found:" + command
"""


needs_run_program = pytest.mark.skipif(
    not hasattr(importlib.import_module("open_webui.tools.builtin"), "run_program"),
    reason="Open WebUI before 0.14.0 has no run_program",
)
PROGRAM_SETTINGS = {"chat.programmatic_tool_calling.enable": True, "chat.programmatic_tool_calling.timeout": 30}


def approval_metadata(mode):
    return {**h.ENTRY_METADATA, "params": {"function_calling": "native", "tool_approval_mode": mode}}


def recording_tools(executed, result="found"):
    def tools():
        loaded = h.loop_tools()

        async def lookup(query=""):
            executed.append(query)
            return result

        loaded["lookup"]["callable"] = lookup
        return loaded

    return tools


def browser(approve=True):
    """A browser that answers every tool approval question with *approve*; returns its questions too."""
    asked = []

    async def event_call(event):
        if event.get("type") == "confirmation":
            asked.append(event["data"]["tool_call"])
            return approve
        return None

    return asked, event_call


async def bind_browser(metadata, event_call, name="run_tools_parallel"):
    """Give the *name* callable Core registered *event_call* as its browser, the way Core binds it."""
    from open_webui.utils.tools import get_updated_tool_function

    tool = metadata["tools"][name]
    tool["callable"] = await get_updated_tool_function(tool["callable"], {"__event_call__": event_call})


def tool_results(sent):
    return [message["content"] for body in sent for message in body["messages"] if message["role"] == "tool"]


async def core_parent_with_skill(monkeypatch, skill_id, prompt="Go"):
    """The messages and metadata Core gives the tools of a chat that activated *skill_id* on a model with skill tools."""
    captured = {}
    process = middleware.process_chat_payload

    async def capture(*args, **kwargs):
        result = await process(*args, **kwargs)
        captured["messages"] = copy.deepcopy(result[0]["messages"])
        return result

    monkeypatch.setattr(middleware, "process_chat_payload", capture)
    model = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    metadata = await h.core_chat_tools(
        monkeypatch, h.parallel_request(model), h.make_user("admin"), model,
        form={"skill_ids": [skill_id], "messages": [{"role": "user", "content": prompt}]},
    )
    return captured["messages"], metadata


@pytest.mark.parametrize("entry", h.ENTRIES)
@pytest.mark.parametrize("child_skill_tools", [True, False])
async def test_children_get_the_skills_core_gave_the_chat_as_tool_history(monkeypatch, entry, child_skill_tools):
    from open_webui.models.skills import SkillForm, Skills

    h.keep_core_config(monkeypatch, {"skills.lazy_loading.enable": False})
    await Skills.insert_new_skill("loop-user", SkillForm(id="hidden-writer", name="Writer", content="HIDDEN_SKILL_BODY"))
    try:
        messages, parent = await core_parent_with_skill(monkeypatch, "hidden-writer")
        assert not any(message["role"] == "system" for message in messages)
        assert "HIDDEN_SKILL_BODY" in str(messages)
        if child_skill_tools:
            sent, _, _ = await h.run_entry(
                monkeypatch, entry, h.answer,
                parent_metadata={
                    **h.ENTRY_METADATA, "skill_ids": parent["skill_ids"], "chat_context": parent["chat_context"],
                },
                entry_kwargs={"__messages__": messages},
            )
            bodies = [body for body in sent if body["tools"]]
        else:
            bodies, _ = await h.run_without_skill_tools(
                monkeypatch, entry, parent["skill_ids"], "", metadata={"chat_context": parent["chat_context"]},
                entry_kwargs={"__messages__": messages},
            )
    finally:
        await Skills.delete_skill_by_id("hidden-writer")

    assert bodies
    for body in bodies:
        results = [message["content"] for message in body["messages"] if message["role"] == "tool"]
        if child_skill_tools:
            assert h.SKILL_READ_TOOLS <= body["tools"]
            assert any(result.startswith("<available_skills>") and "hidden-writer" in result for result in results)
            assert any("HIDDEN_SKILL_BODY" in result for result in results)
            assert "HIDDEN_SKILL_BODY" not in body["system"]
        else:
            assert "HIDDEN_SKILL_BODY" in body["system"]


@needs_reasoning_field_on_hidden_calls
@pytest.mark.parametrize("entry", h.ENTRIES)
@pytest.mark.parametrize("provider", ["", "llama.cpp"])
async def test_hidden_skill_calls_carry_the_reasoning_field_a_llama_cpp_child_needs(monkeypatch, entry, provider):
    from open_webui.models.skills import SkillForm, Skills

    h.keep_core_config(monkeypatch, {"skills.lazy_loading.enable": False})
    await Skills.insert_new_skill("loop-user", SkillForm(id="hidden-writer", name="Writer", content="HIDDEN_SKILL_BODY"))
    child = {"id": "child", "owned_by": "openai", "provider": provider, "info": {"meta": {}, "params": {}}}
    try:
        messages, parent = await core_parent_with_skill(monkeypatch, "hidden-writer")
        sent, _, _ = await h.run_entry(
            monkeypatch, entry, h.answer,
            parent_metadata={
                **h.ENTRY_METADATA, "skill_ids": parent["skill_ids"], "chat_context": parent["chat_context"],
            },
            entry_kwargs={"__messages__": messages}, extra_models={"child": child},
        )
    finally:
        await Skills.delete_skill_by_id("hidden-writer")

    hidden_calls = [
        message for body in sent if body["tools"] for message in body["messages"] if message.get("tool_calls")
    ]
    assert hidden_calls
    assert all((message.get("reasoning_content") == "") == (provider == "llama.cpp") for message in hidden_calls)


@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_children_read_the_version_of_a_skill_core_loaded_for_them(monkeypatch, entry):
    from open_webui.models.skills import SkillForm, Skills

    h.keep_core_config(monkeypatch, {"skills.lazy_loading.enable": False})
    await Skills.insert_new_skill("loop-user", SkillForm(id="versioned-writer", name="Writer", content="OLD_BODY"))
    try:
        messages, parent = await core_parent_with_skill(monkeypatch, "versioned-writer")
        await Skills.update_skill_by_id("versioned-writer", {"content": "NEW_BODY"})
        sent, _, _ = await h.run_entry(
            monkeypatch, entry, h.calling(("read_skill_file", {"id": "versioned-writer", "path": "SKILL.md"})),
            parent_metadata={
                **h.ENTRY_METADATA, "skill_ids": parent["skill_ids"], "chat_context": parent["chat_context"],
            },
            entry_kwargs={"__messages__": messages},
        )
    finally:
        await Skills.delete_skill_by_id("versioned-writer")

    followups = [body for body in sent if h.called(body, "read_skill_file")]
    assert followups
    for body in followups:
        *preloaded, read = [message["content"] for message in body["messages"] if message["role"] == "tool"]
        assert any("NEW_BODY" in result for result in preloaded)
        assert "NEW_BODY" in read and "OLD_BODY" not in read


@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_with_lazy_skill_loading_children_load_only_the_skills_the_chat_mentioned(monkeypatch, entry):
    from open_webui.models.skills import SkillForm, Skills

    h.keep_core_config(monkeypatch, {"skills.lazy_loading.enable": True})
    for skill_id, body in (("lazy-writer", "WRITER_BODY"), ("lazy-editor", "EDITOR_BODY")):
        await Skills.insert_new_skill("loop-user", SkillForm(id=skill_id, name=skill_id, content=body))
    try:
        messages, parent = await core_parent_with_skill(monkeypatch, "lazy-writer", "Edit with <$lazy-editor|Editor>")
        assert "EDITOR_BODY" in str(messages) and "WRITER_BODY" not in str(messages)
        sent, _, _ = await h.run_entry(
            monkeypatch, entry, h.answer, settings={"skills.lazy_loading.enable": True},
            parent_metadata={
                **h.ENTRY_METADATA, "skill_ids": parent["skill_ids"], "chat_context": parent["chat_context"],
            },
            entry_kwargs={"__messages__": messages},
        )
    finally:
        for skill_id in ("lazy-writer", "lazy-editor"):
            await Skills.delete_skill_by_id(skill_id)

    bodies = [body for body in sent if body["tools"]]
    assert bodies
    for body in bodies:
        results = [message["content"] for message in body["messages"] if message["role"] == "tool"]
        assert any("lazy-writer" in result and "lazy-editor" in result for result in results)
        assert any("EDITOR_BODY" in result for result in results)
        assert not any("WRITER_BODY" in result for result in results)


@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_a_call_tool_batch_runs_each_tool_and_answers_with_cores_combined_result(monkeypatch, entry):
    batch = {"calls": [h.LOOKUP_CALL, {"tool_name": "ping", "params": "{}"}, {"tool_name": "missing", "params": "{}"}]}

    sent, _, _ = await h.run_entry(
        monkeypatch, entry, h.calling(("call_tool", batch)), regular_tools=h.loop_tools, settings=h.TOOL_SEARCH_SETTINGS,
    )

    followups = [body for body in sent if h.called(body, "call_tool")]
    assert followups
    for body in followups:
        calls = [call["function"] for message in body["messages"] for call in message.get("tool_calls") or []]
        assert calls[0] == {"name": "call_tool", "arguments": json.dumps(batch)}
        assert json.loads(next(message["content"] for message in body["messages"] if message["role"] == "tool")) == {
            "results": [
                {"tool_name": "lookup", "status": "completed", "output": [{"type": "input_text", "text": "found"}]},
                {"tool_name": "ping", "status": "completed", "output": [{"type": "input_text", "text": "pong"}]},
                {"tool_name": "missing", "status": "failed", "output": [{"type": "input_text", "text": (
                    'Error: Tool "missing" is not available. Search for an available tool.'
                )}]},
            ],
        }


@needs_tether_device
async def test_a_tether_gone_offline_fails_the_rest_of_a_call_tool_batch_without_running_it(monkeypatch):
    from open_webui.utils import tether
    from open_webui.utils.tool_calling import FINAL_ANSWER_PROMPT

    commands, executed = [], []
    batch = {"calls": [{"tool_name": "run_command", "params": json.dumps({"command": "pwd"})}, h.LOOKUP_CALL]}

    def respond(body):
        if "call_tool" in body["tools"] and not h.called(body, "call_tool"):
            tether.hub.connections.pop(device.connection.presence["connection"], None)
            return h.tool_call("call_tool", batch)
        return h.answer(body)

    async with saved_user(), tether_device("loop-user", {"open_terminal": open_terminal("device", commands)}) as device:
        sent, _, _ = await h.run_entry(
            monkeypatch, "sub_agent", respond, regular_tools=recording_tools(executed),
            settings={**h.TOOL_SEARCH_SETTINGS, CONNECTIONS_SETTING: []},
            parent_metadata={**h.ENTRY_METADATA, ID_KEY: f"tether:{device.connection_id}"},
            valves={"ENABLE_TERMINAL_TOOLS": True},
        )

    followups = [body for body in sent if h.called(body, "call_tool")]
    assert followups and commands == []
    for body in followups:
        first, second = json.loads(next(m["content"] for m in body["messages"] if m["role"] == "tool"))["results"]
        assert first["tool_name"] == "run_command" and first["status"] == "failed"
        assert "Tether is offline" in first["output"][0]["text"]
        if CORE_STOPS_AT_AN_OFFLINE_TETHER:
            assert second == {"tool_name": "lookup", "status": "failed", "output": [
                {"type": "input_text", "text": "Error: 503: Tether is offline."},
            ]}
        else:
            assert second == {"tool_name": "lookup", "status": "completed", "output": [{"type": "input_text", "text": "found"}]}
        assert (FINAL_ANSWER_PROMPT in str(body["messages"])) is CORE_STOPS_AT_AN_OFFLINE_TETHER
    assert executed == ([] if CORE_STOPS_AT_AN_OFFLINE_TETHER else ["key"])


@needs_tether_device
@pytest.mark.skipif(not CORE_STOPS_AT_AN_OFFLINE_TETHER, reason="Core before 0.14.1 does not stop at an offline Tether")
@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_a_tether_gone_offline_fails_each_call_of_a_later_call_tool_batch_in_order_without_running_it(
    monkeypatch, entry,
):
    from open_webui.utils import tether
    from open_webui.utils.tool_calling import FINAL_ANSWER_PROMPT

    commands, executed = [], []
    offline = "Error: 503: Tether is offline."
    later = [
        *[(h.LOOKUP_CALL, offline)] * 3,
        *([
            ({"tool_name": "submit_draft", "params": json.dumps({"draft": "Blocked draft"})}, offline),
            ({"tool_name": "submit_draft", "params": "[]"}, "Error: Tool arguments must be a JSON object."),
        ] if entry == "llm_review" else []),
        ({"tool_name": "missing", "params": "{}"}, 'Error: Tool "missing" is not available. Search for an available tool.'),
        ({"tool_name": "ping", "params": "{}"}, offline),
    ]
    machine = {"tool_name": "run_command", "params": json.dumps({"command": "pwd"})}
    batch = {"calls": [call for call, _ in later]}

    def respond(body):
        if "submit_review" in body["tools"] or "call_tool" not in body["tools"] or h.called(body, "call_tool"):
            return h.answer(body)
        tether.hub.connections.pop(device.connection.presence["connection"], None)
        return {"choices": [{"message": {"content": "", "tool_calls": [
            {"id": "machine", "type": "function", "function": {"name": "call_tool", "arguments": json.dumps(machine)}},
            {"id": "later", "type": "function", "function": {"name": "call_tool", "arguments": json.dumps(batch)}},
        ]}}]}

    async with saved_user(), tether_device("loop-user", {"open_terminal": open_terminal("device", commands)}) as device:
        sent, _, _ = await h.run_entry(
            monkeypatch, entry, respond, regular_tools=recording_tools(executed),
            settings={**h.TOOL_SEARCH_SETTINGS, CONNECTIONS_SETTING: []},
            parent_metadata={**h.ENTRY_METADATA, ID_KEY: f"tether:{device.connection_id}"},
            valves={"ENABLE_TERMINAL_TOOLS": True},
        )

    followups = [body for body in sent if h.called(body, "call_tool") and "submit_review" not in body["tools"]]
    assert followups and commands == [] and executed == []
    for body in followups:
        results = {m["tool_call_id"]: m["content"] for m in body["messages"] if m["role"] == "tool"}
        assert set(results) == {"machine", "later"} and "Tether is offline" in results["machine"]
        assert json.loads(results["later"]) == {"results": [
            {"tool_name": call["tool_name"], "status": "failed", "output": [{"type": "input_text", "text": text}]}
            for call, text in later
        ]}
        assert FINAL_ANSWER_PROMPT in str(body["messages"]) or "Tool use has stopped for this response." in str(
            body["messages"]
        )
    if entry == "llm_review":
        reviews = [message_text(body) for body in sent if "submit_review" in body["tools"]]
        assert reviews and not any("Blocked draft" in review for review in reviews)


@needs_tether_device
@pytest.mark.parametrize("shape", ["direct", "same_batch", "later_batch"])
async def test_a_draft_an_offline_tether_refused_can_be_submitted_unchanged_when_tool_use_stops(monkeypatch, shape):
    from open_webui.utils import tether

    commands = []
    draft = {"draft": "Blocked draft"}
    machine = {"tool_name": "run_command", "params": json.dumps({"command": "pwd"})}
    submit = {"tool_name": "submit_draft", "params": json.dumps(draft)}
    calls = {
        "direct": [("run_command", {"command": "pwd"}), ("submit_draft", draft), ("submit_draft", draft)],
        "same_batch": [("call_tool", {"calls": [machine, submit, submit]})],
        "later_batch": [("call_tool", machine), ("call_tool", {"calls": [submit, submit]})],
    }[shape]

    def respond(body):
        if body["tools"] == {"submit_draft"}:
            return h.tool_call("submit_draft", draft)
        if "submit_review" in body["tools"] or calls[0][0] not in body["tools"] or h.called(body, calls[0][0]):
            return h.answer(body)
        tether.hub.connections.pop(device.connection.presence["connection"], None)
        return {"choices": [{"message": {"content": "", "tool_calls": [
            {"id": f"call{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
            for i, (name, arguments) in enumerate(calls)
        ]}}]}

    async with saved_user(), tether_device("loop-user", {"open_terminal": open_terminal("device", commands)}) as device:
        sent, _, _ = await h.run_entry(
            monkeypatch, "llm_review", respond, regular_tools=h.loop_tools,
            settings={**(h.TOOL_SEARCH_SETTINGS if shape != "direct" else {}), CONNECTIONS_SETTING: []},
            parent_metadata={**h.ENTRY_METADATA, ID_KEY: f"tether:{device.connection_id}"},
            valves={"ENABLE_TERMINAL_TOOLS": True},
        )

    assert commands == []
    assert any(body["tools"] == {"submit_draft"} for body in sent) is CORE_STOPS_AT_AN_OFFLINE_TETHER
    reviews = [message_text(body) for body in sent if "submit_review" in body["tools"]]
    assert reviews and all("DRAFT:\nBlocked draft\n" in review for review in reviews)


@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_tool_search_by_embeddings_gets_the_request_and_user(monkeypatch, entry):
    from open_webui.utils import tool_search

    seen = []

    async def search(query, candidates, count, request, user):
        seen.append((request, user))
        return ["lookup"]

    monkeypatch.setattr(tool_search, "search_tools_with_embeddings", search)
    sent, _, _ = await h.run_entry(
        monkeypatch, entry, h.calling(("search_tools", {"query": "find a record"})), regular_tools=h.loop_tools,
        settings={**h.TOOL_SEARCH_SETTINGS, "chat.tool_search.engine": "embeddings"},
    )

    assert seen and all(request is not None and user.id == "loop-user" for request, user in seen)
    assert any('"name": "lookup"' in result or '"name":"lookup"' in result for result in tool_results(sent))


@needs_tether_device
@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_a_personal_tether_terminal_reaches_the_children(monkeypatch, entry):
    commands = []
    terminal = open_terminal("device", commands, "Instructions from the device")
    async with saved_user(), tether_device("loop-user", {"open_terminal": terminal}) as device:
        sent, _, _ = await h.run_entry(
            monkeypatch, entry, h.calling(("run_command", {"command": "pwd"})), settings={CONNECTIONS_SETTING: []},
            parent_metadata={**h.ENTRY_METADATA, ID_KEY: f"tether:{device.connection_id}"},
            valves={"ENABLE_TERMINAL_TOOLS": True},
        )

    assert any("run_command" in body["tools"] for body in sent)
    assert any("Instructions from the device" in str(body["messages"]) for body in sent)
    assert commands and set(commands) == {("device", "loop-user", "pwd")}


@needs_tether_device
@pytest.mark.parametrize("entry", h.ENTRIES)
@pytest.mark.parametrize("offline", [False, True])
async def test_a_tether_gone_offline_stops_a_childs_tool_use_and_an_ordinary_terminal_error_does_not(
    monkeypatch, entry, offline,
):
    from aiohttp import web
    from open_webui.utils import tether
    from open_webui.utils.tool_calling import FINAL_ANSWER_PROMPT

    commands = []
    terminal = open_terminal("device", commands)

    @web.middleware
    async def fail_the_failing_command(request, handler):
        response = await handler(request)
        if request.path == "/execute" and (await request.json())["command"] == "fail":
            raise web.HTTPInternalServerError(text="command failed")
        return response

    terminal.middlewares.append(fail_the_failing_command)

    def respond(body):
        if "run_command" not in body["tools"] or any(message["role"] == "tool" for message in body["messages"]):
            return h.answer(body)
        if offline:
            tether.hub.connections.pop(device.connection.presence["connection"], None)
        return {"choices": [{"message": {"content": "", "tool_calls": [
            {"id": call_id, "type": "function",
             "function": {"name": "run_command", "arguments": json.dumps({"command": command})}}
            for call_id, command in (("first", "fail"), ("second", "pwd"))
        ]}}]}

    async with saved_user(), tether_device("loop-user", {"open_terminal": terminal}) as device:
        sent, _, _ = await h.run_entry(
            monkeypatch, entry, respond, settings={CONNECTIONS_SETTING: []},
            parent_metadata={**h.ENTRY_METADATA, ID_KEY: f"tether:{device.connection_id}"},
            valves={"ENABLE_TERMINAL_TOOLS": True},
        )

    after = [body for body in sent if any(message["role"] == "tool" for message in body["messages"])]
    rounds = [
        {message["tool_call_id"]: message["content"] for message in body["messages"] if message["role"] == "tool"}
        for body in after
    ]
    assert rounds and all(set(results) == {"first", "second"} for results in rounds)
    finalizing = [FINAL_ANSWER_PROMPT in str(body["messages"]) or "run_command" not in body["tools"] for body in after]
    if offline:
        assert commands == []
        assert all("Tether is offline" in results["first"] for results in rounds)
        if CORE_STOPS_AT_AN_OFFLINE_TETHER:
            assert all(results["second"] == "Error: 503: Tether is offline." for results in rounds)
            assert all(finalizing)
        else:
            assert all(results["second"] == results["first"] for results in rounds)
            assert not any(finalizing)
    else:
        assert sorted(command for _, _, command in commands) == sorted(["fail", "pwd"] * len(rounds))
        assert all("command failed" in results["first"] and "device:pwd" in results["second"] for results in rounds)
        assert not any(finalizing)


@needs_tether_without_device_sockets
@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_a_personal_tether_terminal_reaches_the_children_where_core_lists_it_without_a_device_socket(
    monkeypatch, entry,
):
    terminal_id = "tether:device"
    loader = AsyncMock(return_value={})
    patch_core_machines(
        monkeypatch, connections=AsyncMock(return_value=[{"id": terminal_id}]),
        agents_md=AsyncMock(return_value=None), tools=loader,
    )

    await h.run_entry(
        monkeypatch, entry, h.answer, settings={CONNECTIONS_SETTING: []},
        parent_metadata={**h.ENTRY_METADATA, ID_KEY: terminal_id}, valves={"ENABLE_TERMINAL_TOOLS": True},
    )

    assert loader.await_count and all(call.kwargs[ID_KEY] == terminal_id for call in loader.await_args_list)


@pytest.mark.parametrize("entry", h.ENTRIES)
@pytest.mark.parametrize("specs_missing", [False, True])
@needs_direct_connections
async def test_direct_tools_of_children_leave_out_the_arguments_core_added_for_itself(monkeypatch, entry, specs_missing):
    h.keep_core_config(monkeypatch, {"chat.tool_call_labels.enable": True, **APPROVAL_SETTINGS})
    model = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    server = {
        "url": "https://direct.invalid", "system_prompt": "Remote tools.",
        "specs": [{"name": "remote_lookup", "description": "Lookup", "parameters": {
            "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"],
        }}],
    }
    request = h.parallel_request(model)
    request.scope["headers"] = []
    parent = await h.core_chat_tools(
        monkeypatch, request, h.make_user("admin"), model, tool_servers=[server],
        params={"function_calling": "native", "tool_approval_mode": "auto"},
    )
    assert parent["tools"]["remote_lookup"]["display_labels"] and parent["tools"]["remote_lookup"]["approval_review"]
    metadata = {**h.ENTRY_METADATA, "tools": parent["tools"], "tool_servers": copy.deepcopy(parent["tool_servers"])}
    if specs_missing:
        for item in metadata["tool_servers"]:
            item.pop("specs")

    sent, _, _ = await h.run_entry(
        monkeypatch, entry, h.calling(("remote_lookup", {"query": "key"})),
        parent_metadata=metadata, event_call=AsyncMock(return_value="remote-result"),
    )

    specs = [
        tool["function"]["parameters"]
        for body in sent for tool in body["raw_tools"] if tool.get("function", {}).get("name") == "remote_lookup"
    ]
    assert specs and all(spec["properties"] == {"query": {"type": "string"}} for spec in specs)
    assert all(spec["required"] == ["query"] for spec in specs)


@pytest.mark.parametrize("entry", h.ENTRIES)
@pytest.mark.parametrize("kind, reader", [("note", h.NOTE_READER), ("collection", "view_file")])
async def test_children_keep_the_reader_for_knowledge_attached_to_a_chat_core_does_not_preload(
    monkeypatch, entry, kind, reader,
):
    from open_webui import env

    monkeypatch.setattr(env, "ENABLE_KB_EXEC", False)

    sent, _, _ = await h.run_entry(
        monkeypatch, entry, h.answer, extra_models={"child": h.child_model(capabilities={})},
        parent_metadata={
            **h.ENTRY_METADATA, "files": [{"type": kind, "id": "attached", "name": "Attached"}],
            "params": {"function_calling": "native"},
        },
        valves={"ENABLE_NOTES_TOOLS": False, "ENABLE_FILE_TOOLS": False, "ENABLE_KNOWLEDGE_TOOLS": True},
    )

    assert sent and reader in sent[0]["tools"]


async def test_parallel_tools_runs_the_callers_tools_without_the_arguments_core_added_for_itself(monkeypatch):
    h.keep_core_config(monkeypatch, {"chat.tool_call_labels.enable": True, **APPROVAL_SETTINGS})
    model = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    metadata = await h.core_chat_tools(
        monkeypatch, h.parallel_request(model), h.make_user("admin"), model,
        workspace={"record": h.workspace_tool("lookup", "found:")},
        params={"function_calling": "native", "tool_approval_mode": "auto"},
    )
    assert metadata["tools"]["lookup"]["display_labels"] and metadata["tools"]["lookup"]["approval_review"]

    results = await h.call_parallel(metadata, ("lookup", {
        "command": "key", "__labels__": {"running": "Looking", "completed": "Looked"}, "__approval__": {"required": True},
    }))

    assert results == ["found:key"]


@pytest.mark.parametrize("name", ["call_tool", "functions.call_tool"])
async def test_parallel_tools_runs_a_call_tool_batch_as_one_call_per_tool(monkeypatch, name):
    h.keep_core_config(monkeypatch, {**h.TOOL_SEARCH_SETTINGS, "chat.tool_search.defer_threshold": 1})
    model = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    metadata = await h.core_chat_tools(
        monkeypatch, h.parallel_request(model), h.make_user("admin"), model,
        workspace={"record": h.workspace_tool("lookup", "found:")},
    )

    results = await h.call_parallel(
        metadata,
        (name, {"calls": [
            {"tool_name": "lookup", "params": '{"command": "a"}'}, {"tool_name": "lookup", "params": '{"command": "b"}'},
        ]}),
        ("call_tool", {"calls": []}),
    )

    assert results == ["found:a", "found:b", "Error: call_tool requires a non-empty calls array."]


async def test_parallel_tools_reads_arguments_written_as_text_the_way_core_does(monkeypatch):
    h.keep_core_config(monkeypatch, {**h.TOOL_SEARCH_SETTINGS, "chat.tool_search.defer_threshold": 1})
    model = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    metadata = await h.core_chat_tools(
        monkeypatch, h.parallel_request(model), h.make_user("admin"), model,
        workspace={"record": h.workspace_tool("lookup", "found:")},
    )
    single_call = json.dumps({"tool_name": "lookup", "params": '{"command": "a"}'})

    results = await h.call_parallel(
        metadata,
        ("lookup", '```json\n{"command": "b"}\n```'),
        ("call_tool", f"```json\n{single_call}\n```"),
        ("lookup", '{{"command": "c"}}'),
    )

    assert results == [
        "found:b", "found:a",
        "Error: Tool arguments must be a complete JSON object. Correct the arguments before retrying.",
    ]


async def test_parallel_tools_runs_what_core_approved_with_its_call_without_asking_again(monkeypatch):
    h.keep_core_config(monkeypatch, APPROVAL_SETTINGS)
    model = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    asked, event_call = browser(False)
    metadata = await h.core_chat_tools(
        monkeypatch, h.parallel_request(model), h.make_user("admin"), model,
        workspace={"record": h.workspace_tool("lookup", "ran:")},
        params={"function_calling": "native", "tool_approval_mode": "ask"},
    )
    await bind_browser(metadata, event_call)

    assert await h.call_parallel(metadata, ("lookup", {"command": "key"})) == ["ran:key"]
    assert asked == []


@pytest.mark.parametrize("entry", h.ENTRIES)
@pytest.mark.parametrize("approve", [True, False])
async def test_ask_mode_asks_before_each_call_the_children_make(monkeypatch, entry, approve):
    executed = []
    asked, event_call = browser(approve)

    sent, _, _ = await h.run_entry(
        monkeypatch, entry, h.calling(("lookup", {"query": "key"})), regular_tools=recording_tools(executed),
        settings=APPROVAL_SETTINGS, parent_metadata=approval_metadata("ask"), event_call=event_call,
    )

    assert asked and all(call["name"] == "lookup" and call["arguments"] == {"query": "key"} for call in asked)
    assert executed == (["key"] * len(asked) if approve else [])
    assert (NOT_APPROVED in tool_results(sent)) is not approve


def unknown_argument_error(spec):
    return (
        "Error: get_current_timestamp does not take bogus. "
        f"Its arguments are: {', '.join(spec['parameters'].get('properties', {})) or 'none'}."
    )


@pytest.mark.parametrize("entry", h.ENTRIES)
@pytest.mark.parametrize("arguments", [{}, {"bogus": 1, "__context": 1}])
async def test_children_fail_a_builtin_call_with_an_unknown_argument_before_asking_or_running_it(
    monkeypatch, entry, arguments,
):
    asked, event_call = browser(True)

    sent, _, _ = await h.run_entry(
        monkeypatch, entry, h.calling(("get_current_timestamp", arguments)), extra_models={"child": h.child_model()},
        settings=APPROVAL_SETTINGS, parent_metadata=approval_metadata("ask"), event_call=event_call,
        valves={"ENABLE_TIME_TOOLS": True},
    )

    results = tool_results(sent)
    assert results
    if arguments:
        offered = [
            tool["function"] for body in sent for tool in body["raw_tools"]
            if tool.get("function", {}).get("name") == "get_current_timestamp"
        ]
        assert offered and all(spec == offered[0] for spec in offered)
        assert asked == [] and set(results) == {unknown_argument_error(offered[0])}
    else:
        assert asked and all(call["name"] == "get_current_timestamp" for call in asked)
        assert all("current_timestamp" in json.loads(result) for result in results)


async def test_parallel_tools_fail_a_builtin_call_with_an_unknown_argument_and_run_the_others(monkeypatch):
    model = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    metadata = await h.core_chat_tools(
        monkeypatch, h.parallel_request(model), h.make_user("admin"), model,
        workspace={"record": h.workspace_tool("lookup", "ran:")},
    )

    failed, timestamp, looked_up = await h.call_parallel(
        metadata, ("get_current_timestamp", {"bogus": 1, "__context": 1}), ("get_current_timestamp", {}),
        ("lookup", {"command": "key", "bogus": 1}),
    )

    assert failed == unknown_argument_error(metadata["tools"]["get_current_timestamp"]["spec"])
    assert "current_timestamp" in json.dumps(timestamp)
    assert looked_up == "ran:key"


@pytest.mark.parametrize("entry", h.ENTRIES)
@pytest.mark.parametrize("mode", ["ask", "auto"])
async def test_approving_the_agent_tools_call_once_lets_its_children_run_their_calls(monkeypatch, entry, mode):
    executed = []
    asked, event_call = browser(False)

    sent, _, _ = await h.run_entry(
        monkeypatch, entry, h.calling(("lookup", {"query": "key"})), regular_tools=recording_tools(executed),
        settings=APPROVAL_SETTINGS, parent_metadata=approval_metadata(mode), event_call=event_call,
        user_valves={"APPROVE_AGENT_TOOL_CALLS_ONCE": True},
    )

    assert executed and asked == []
    assert not any("__approval__" in json.dumps(body["raw_tools"]) for body in sent)
    assert not any("<tool_approval_policy>" in body["system"] for body in sent)


@needs_run_program
@pytest.mark.parametrize("entry", h.ENTRIES)
@pytest.mark.parametrize("mode", ["ask", "auto"])
@pytest.mark.parametrize("once", [False, True])
@pytest.mark.parametrize("saved", [False, True], ids=["unsaved chat", "saved chat"])
async def test_calls_inside_a_childs_program_are_approved_like_its_direct_calls(monkeypatch, entry, mode, once, saved):
    executed = []
    asked, event_call = browser(True)
    code = {"code": "print(await call_tool('lookup', {'query': 'key'}))"}
    metadata = {**approval_metadata(mode), **({"chat_id": "chat-1", "message_id": "reply"} if saved else {})}
    parent_before = copy.deepcopy(metadata)

    sent, _, _ = await h.run_entry(
        monkeypatch, entry,
        h.calling(("run_program", {**code, "__approval__": {"required": False}} if mode == "auto" and not once else code)),
        regular_tools=recording_tools(executed), parent_metadata=metadata, event_call=event_call,
        settings={**APPROVAL_SETTINGS, **PROGRAM_SETTINGS},
        user_valves={"APPROVE_AGENT_TOOL_CALLS_ONCE": once},
    )

    programs = [json.loads(result) for result in tool_results(sent) if '"stdout"' in result]
    asked = [call["name"] for call in asked]
    assert programs and all(body["metadata"]["params"]["tool_approval_mode"] == mode for body in sent)
    h.assert_parent_metadata_unchanged(metadata, parent_before)
    if once or mode == "ask":
        assert asked == ([] if once else ["run_program"] * len(programs))
        assert executed == ["key"] * len(programs) and all(p["stdout"] == "found\n" for p in programs)
    elif saved:
        assert asked == [] and executed == []
        assert all("lookup needs approval" in p["stdout"] for p in programs)
    else:
        assert asked == ["lookup"] * len(programs) and executed == ["key"] * len(programs)


@needs_run_program
@pytest.mark.parametrize("entry", h.ENTRIES)
@pytest.mark.parametrize("mode", ["ask", "auto"])
@pytest.mark.parametrize("once", [False, True])
@pytest.mark.parametrize("saved", [False, True], ids=["unsaved chat", "saved chat"])
async def test_calls_inside_a_program_a_child_runs_through_parallel_are_approved_like_its_direct_calls(
    monkeypatch, entry, mode, once, saved
):
    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

    executed = []
    asked, event_call = browser(True)
    metadata = {**approval_metadata(mode), **({"chat_id": "chat-1", "message_id": "reply"} if saved else {})}
    parent_before = copy.deepcopy(metadata)

    async def lookup(query=""):
        executed.append(query)
        return "found"

    async def bound_tools(extra_params):
        parallel = await get_async_tool_function_and_apply_extra_params(
            h.parallel_tools.Tools().run_tools_parallel, {**extra_params, "__id__": "parallel"}
        )
        return {
            "run_tools_parallel": {"tool_id": "parallel", "callable": parallel, "spec": {
                "name": "run_tools_parallel", "parameters": {"type": "object", "properties": {"tool_calls": {"type": "array"}}},
            }},
            "lookup": {"tool_id": "records", "callable": lookup, "spec": {
                "name": "lookup", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            }},
        }

    item = {"name": "run_program", "args": {"code": "print(await call_tool('lookup', {'query': 'key'}))"}}
    arguments = {"tool_calls": [item], **({"__approval__": {"required": False}} if mode == "auto" and not once else {})}
    sent, _, _ = await h.run_entry(
        monkeypatch, entry, h.calling(("run_tools_parallel", arguments)), bound_tools=bound_tools,
        parent_metadata=metadata, event_call=event_call,
        settings={**APPROVAL_SETTINGS, **PROGRAM_SETTINGS},
        user_valves={"APPROVE_AGENT_TOOL_CALLS_ONCE": once},
    )

    programs = [
        json.loads(message["content"])["results"][0]["result"] for body in sent for message in body["messages"]
        if message.get("tool_call_id") == "run_tools_parallel"
    ]
    asked = [call["name"] for call in asked]
    assert programs and all(body["metadata"]["params"]["tool_approval_mode"] == mode for body in sent)
    h.assert_parent_metadata_unchanged(metadata, parent_before)
    if once or mode == "ask":
        assert asked == ([] if once else ["run_tools_parallel"] * len(programs))
        assert executed == ["key"] * len(programs) and all(p["stdout"] == "found\n" for p in programs)
    elif saved:
        assert asked == [] and executed == []
        assert all("lookup needs approval" in p["stdout"] for p in programs)
    else:
        assert asked == ["lookup"] * len(programs) and executed == ["key"] * len(programs)


@needs_run_program
@pytest.mark.parametrize("entry", h.ENTRIES)
@pytest.mark.parametrize("mode", ["ask", "auto"])
async def test_disabling_delegation_restores_child_program_approval_on_the_same_agent(monkeypatch, entry, mode):
    module = importlib.import_module("sub_agent" if entry == "parallel_sub_agents" else entry)
    shared = module.Tools()
    monkeypatch.setattr(module, "Tools", lambda: shared)
    code = {"code": "print(await call_tool('lookup', {'query': 'key'}))"}
    metadata = approval_metadata(mode)
    parent_before = copy.deepcopy(metadata)
    calls = []
    for once in (True, False):
        executed = []
        asked, event_call = browser(True)
        sent, _, _ = await h.run_entry(
            monkeypatch, entry,
            h.calling(("run_program", {**code, "__approval__": {"required": False}} if mode == "auto" and not once else code)),
            regular_tools=recording_tools(executed), parent_metadata=metadata, event_call=event_call,
            settings={**APPROVAL_SETTINGS, **PROGRAM_SETTINGS}, user_valves={"APPROVE_AGENT_TOOL_CALLS_ONCE": once},
        )
        programs = [json.loads(result) for result in tool_results(sent) if '"stdout"' in result]
        calls.append(([call["name"] for call in asked], executed, programs))

    (first_asked, first_executed, first_programs), (asked, executed, programs) = calls
    assert first_programs and first_asked == [] and first_executed == ["key"] * len(first_programs)
    assert programs and asked == ["run_program" if mode == "ask" else "lookup"] * len(programs)
    assert executed == ["key"] * len(programs)
    h.assert_parent_metadata_unchanged(metadata, parent_before)


@needs_run_program
async def test_parent_rechecks_the_same_agent_with_delegation_still_enabled(monkeypatch):
    from pathlib import Path

    from open_webui.models.users import Users
    from open_webui.utils import chat as core_chat
    from open_webui.utils import models as core_models
    from open_webui.utils.middleware import execute_tool_call

    h.keep_core_config(monkeypatch, {**APPROVAL_SETTINGS, **PROGRAM_SETTINGS})
    model = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    monkeypatch.setattr(core_models, "get_all_models", AsyncMock(return_value=[model]))
    user = h.make_user("admin")
    answers = iter([True, False])
    asked, seen = [], []

    async def event_call(event):
        if event.get("type") != "confirmation":
            return None
        asked.append(event["data"]["tool_call"]["name"])
        return next(answers)

    respond = h.calling(("run_program", {"code": "print(await call_tool('lookup', {'command': 'key'}))"}))

    async def provider(*, form_data, **_):
        seen.append(form_data["messages"])
        return respond({"tools": h.tool_names(form_data), "messages": form_data["messages"]})

    if not await Users.get_user_by_id(user.id):
        await Users.insert_new_user(user.id, "Loop User", "loop-user@example.com", role="admin")
    try:
        await Users.update_user_settings_by_id(
            user.id, {"tools": {"valves": {"sub_agent": {"APPROVE_AGENT_TOOL_CALLS_ONCE": True}}}}
        )
        metadata = await h.core_chat_tools(
            monkeypatch, h.parallel_request(model), user, model,
            workspace={"sub_agent": Path(h.sub_agent.__file__).read_text(), "record": h.workspace_tool("lookup", "found:")},
            params={"function_calling": "native", "tool_approval_mode": "ask"},
        )
        await bind_browser(metadata, event_call, "run_sub_agent")
        provider_mock = AsyncMock(side_effect=provider)
        monkeypatch.setattr(core_chat, "generate_openai_chat_completion", provider_mock)
        results = [
            await execute_tool_call(
                {"messages": [{"role": "user", "content": "Go"}]}, metadata, event_call,
                {"call_id": f"call-{task}", "name": "run_sub_agent", "arguments": json.dumps({"description": task, "prompt": task})},
            )
            for task in ("A", "B")
        ]
    finally:
        await Users.delete_user_by_id(user.id)

    assert asked == ["run_sub_agent", "run_sub_agent"]
    assert provider_mock.await_count == 2
    [program] = [
        json.loads(message["content"]) for message in seen[-1]
        if message["role"] == "tool" and message.get("tool_call_id") == "run_program"
    ]
    assert program["stdout"] == "found:key\n", program
    assert results[1][1] == "Error: tool call was not approved."


@needs_run_program
@pytest.mark.parametrize("entry", h.ENTRIES)
@pytest.mark.parametrize("once", [False, True])
@pytest.mark.parametrize("through_parallel", [False, True], ids=["direct", "through parallel"])
async def test_tools_in_a_childs_program_get_the_files_its_request_filters_left(monkeypatch, entry, once, through_parallel):
    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

    async def peek(__files__=None):
        return json.dumps([file["id"] for file in __files__ or []])

    async def bound_tools(extra_params):
        tools = {"peek": {
            "tool_id": "records", "callable": await get_async_tool_function_and_apply_extra_params(peek, extra_params),
            "spec": {"name": "peek", "parameters": {"type": "object", "properties": {}}},
        }}
        if through_parallel:
            parallel = await get_async_tool_function_and_apply_extra_params(
                h.parallel_tools.Tools().run_tools_parallel, {**extra_params, "__id__": "parallel"}
            )
            tools["run_tools_parallel"] = {"tool_id": "parallel", "callable": parallel, "spec": {
                "name": "run_tools_parallel", "parameters": {"type": "object", "properties": {"tool_calls": {"type": "array"}}},
            }}
        return tools

    def swap_files(form_data):
        form_data["metadata"]["files"] = [{"id": "swapped", "type": "file"}]
        return form_data

    code = {"code": "print(json.dumps(await call_tool('peek', {})))"}
    call = (
        ("run_tools_parallel", {"tool_calls": [{"name": "run_program", "args": code}]}) if through_parallel
        else ("run_program", code)
    )
    sent, _, _ = await h.run_entry(
        monkeypatch, entry, h.calling(call), bound_tools=bound_tools, request_filter=swap_files,
        parent_metadata={**h.ENTRY_METADATA, "files": [{"id": "parent", "type": "file"}]},
        settings=PROGRAM_SETTINGS, user_valves={"APPROVE_AGENT_TOOL_CALLS_ONCE": once},
    )

    programs = [
        json.loads(message["content"])["results"][0]["result"] if through_parallel else json.loads(message["content"])
        for body in sent for message in body["messages"] if message.get("tool_call_id") == call[0]
    ]
    assert programs and all(json.loads(program["stdout"]) == ["swapped"] for program in programs), programs


@pytest.mark.parametrize("entry", h.ENTRIES)
@pytest.mark.parametrize("required", [False, True])
async def test_auto_mode_has_the_child_model_say_which_of_its_calls_need_approval(monkeypatch, entry, required):
    executed = []
    asked, event_call = browser(True)

    sent, _, _ = await h.run_entry(
        monkeypatch, entry, h.calling(("lookup", {"query": "key", "__approval__": {"required": required}})),
        regular_tools=recording_tools(executed), settings=APPROVAL_SETTINGS, parent_metadata=approval_metadata("auto"),
        event_call=event_call,
    )

    agent_requests = [body for body in sent if body["tools"]]
    for body in agent_requests:
        assert "<tool_approval_policy>" in body["system"]
        for tool in body["raw_tools"]:
            function = tool.get("function") or {}
            if function.get("name") in ("lookup", "ping"):
                assert "__approval__" in function["parameters"]["required"]
            elif function.get("name", "").startswith("submit_"):
                assert "__approval__" not in json.dumps(function)
    assert executed and set(executed) == {"key"}
    assert [call["name"] for call in asked] == (["lookup"] * len(executed) if required else [])
    replayed = [
        json.loads(call["function"]["arguments"]) for body in sent for message in body["messages"]
        for call in message.get("tool_calls") or [] if call["function"]["name"] == "lookup"
    ]
    assert replayed and all(("__approval__" in arguments) == CORE_REPLAYS_CALLS_AS_WRITTEN for arguments in replayed)


@pytest.mark.parametrize("entry", ["parallel_sub_agents", "magi_decision_support", "multi_model_council"])
async def test_concurrent_children_ask_one_question_at_a_time(monkeypatch, entry):
    executed, waiting, most = [], [0], [0]

    async def event_call(event):
        if event.get("type") != "confirmation":
            return None
        waiting[0] += 1
        most[0] = max(most[0], waiting[0])
        await asyncio.sleep(0.01)
        waiting[0] -= 1
        return True

    await h.run_entry(
        monkeypatch, entry, h.calling(("lookup", {"query": "key"})), regular_tools=recording_tools(executed),
        settings=APPROVAL_SETTINGS, parent_metadata=approval_metadata("ask"), event_call=event_call,
        entry_kwargs={"tasks": [{"description": "A", "prompt": "A"}, {"description": "B", "prompt": "B"}]}
        if entry == "parallel_sub_agents" else None,
    )

    assert len(executed) >= 2 and most[0] == 1


@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_calls_of_a_reply_cut_off_before_its_end_do_not_run_and_tool_use_stops(monkeypatch, entry):
    from open_webui.utils.tool_calling import FINAL_ANSWER_PROMPT, INCOMPLETE_CALL_ERROR

    executed = []

    def respond(body):
        if "lookup" in body["tools"] and not h.called(body, "lookup"):
            response = h.tool_call("lookup", {"query": "key"})
            response["choices"][0]["finish_reason"] = "length"
            return response
        return h.answer(body)

    sent, _, _ = await h.run_entry(monkeypatch, entry, respond, regular_tools=recording_tools(executed))

    assert not executed
    stopped = [body for body in sent if INCOMPLETE_CALL_ERROR in tool_results([body])]
    assert stopped and all(
        FINAL_ANSWER_PROMPT in str(body["messages"]) or "Tool use has stopped for this response." in str(body["messages"])
        for body in stopped
    )


@needs_calls_replayed_as_written
@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_a_call_goes_back_to_the_model_as_the_model_wrote_it(monkeypatch, entry):
    written = '{"query":"k\\u00e9y"}'
    executed = []

    def respond(body):
        if "lookup" in body["tools"] and not h.called(body, "lookup"):
            response = h.tool_call("lookup")
            response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = written
            return response
        return h.answer(body)

    sent, _, _ = await h.run_entry(monkeypatch, entry, respond, regular_tools=recording_tools(executed))

    replayed = [
        call["function"]["arguments"] for body in sent for message in body["messages"]
        for call in message.get("tool_calls") or [] if call["function"]["name"] == "lookup"
    ]
    assert executed and set(executed) == {"k\u00e9y"}
    assert replayed and set(replayed) == {written}


@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_a_call_cut_off_mid_arguments_is_replayed_the_way_core_replays_it(monkeypatch, entry):
    from open_webui.utils.misc import get_provider_function

    cut_off = '{"query": "ke'

    def respond(body):
        if "lookup" in body["tools"] and not h.called(body, "lookup"):
            response = h.tool_call("lookup")
            response["choices"][0]["finish_reason"] = "length"
            response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = cut_off
            return response
        return h.answer(body)

    sent, _, _ = await h.run_entry(monkeypatch, entry, respond, regular_tools=h.loop_tools)

    replayed = [
        call["function"] for body in sent for message in body["messages"]
        for call in message.get("tool_calls") or [] if call["function"]["name"] == "lookup"
    ]
    assert replayed and all(
        function == get_provider_function({"name": "lookup", "arguments": cut_off}) for function in replayed
    )
    assert all("error" in json.loads(function["arguments"]) for function in replayed)


@pytest.mark.parametrize("entry", h.ENTRIES)
@pytest.mark.parametrize("arguments", ['{{"query": "key"}}', "{[1]: 2}"])
async def test_arguments_core_raises_on_come_back_to_the_model_as_an_error_and_the_loop_goes_on(
    monkeypatch, entry, arguments
):
    """Core 0.13.2 reads arguments as a Python literal without catching the TypeError of an unhashable member."""
    executed = []

    def respond(body):
        if "lookup" not in body["tools"] or h.called(body, "lookup"):
            return h.answer(body)
        response = h.tool_call("lookup")
        response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = arguments
        return response

    sent, _, _ = await h.run_entry(monkeypatch, entry, respond, regular_tools=recording_tools(executed))

    answered = [body for body in sent if h.called(body, "lookup")]
    assert answered and all(
        tool_results([body]) == ["Error: Tool arguments must be a complete JSON object. Correct the arguments before retrying."]
        for body in answered
    )
    assert executed == []


@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_a_call_whose_arguments_core_raises_on_can_be_retried_with_other_arguments(monkeypatch, entry):
    executed = []

    def respond(body):
        attempts = len(tool_results([body]))
        if "lookup" not in body["tools"] or attempts > 3:
            return h.answer(body)
        response = h.tool_call("lookup", {"query": "key"})
        if attempts < 3:
            response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = f'{{{{"query": "{attempts}"}}}}'
        return response

    await h.run_entry(
        monkeypatch, entry, respond, regular_tools=recording_tools(executed), valves={"MAX_ITERATIONS": 6},
    )

    assert set(executed) == {"key"}


@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_the_same_failing_call_runs_twice_before_tool_use_stops(monkeypatch, entry):
    from open_webui.utils.tool_calling import tool_repetition_error

    executed = []
    blocked = tool_repetition_error(
        {"name": "lookup", "arguments": "{}"}, [{"name": "lookup", "arguments": "{}", "status": "failed"}] * 2,
    )

    def respond(body):
        if "lookup" in body["tools"] and blocked not in tool_results([body]):
            return h.tool_call("lookup", {"query": "key"})
        return h.answer(body)

    sent, _, _ = await h.run_entry(
        monkeypatch, entry, respond, regular_tools=recording_tools(executed, "Error: the lookup service is down"),
        valves={"MAX_ITERATIONS": 6},
    )

    histories = [tool_results([body]) for body in sent if blocked in tool_results([body])]
    assert histories and all(
        results.count("Error: the lookup service is down") == 2 and results[-1] == blocked for results in histories
    )
    assert set(executed) == {"key"}


@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_a_reply_that_is_only_written_tool_calls_runs_them_like_core(monkeypatch, entry):
    executed = []

    def respond(body):
        if "lookup" in body["tools"] and not h.called(body, "lookup"):
            return {"choices": [{"finish_reason": "stop", "message": {
                "content": '<tool_call>{"name": "lookup", "arguments": {"query": "key"}}</tool_call>',
            }}]}
        return h.answer(body)

    sent, _, _ = await h.run_entry(monkeypatch, entry, respond, regular_tools=recording_tools(executed))

    assert executed and set(executed) == {"key"}
    recovered = [
        message for body in sent for message in body["messages"]
        if message["role"] == "assistant" and message.get("tool_calls")
    ]
    replayed = h.core_replay(
        {"type": "function_call", "call_id": "call", "name": "call", "arguments": "{}", "status": "completed"},
        {"type": "function_call_output", "call_id": "call", "output": [], "status": "completed"},
    )[0]
    assert recovered and all(message["content"] == replayed.get("content", "") for message in recovered)


async def test_a_review_agent_can_submit_by_writing_the_submission_call(monkeypatch):
    def respond(body):
        if "submit_draft" in body["tools"]:
            return {"choices": [{"finish_reason": "stop", "message": {
                "content": "<function=submit_draft><parameter=draft>A written draft</parameter></function>",
            }}]}
        return h.answer(body)

    sent, _, _ = await h.run_entry(monkeypatch, "llm_review", respond)

    reviews = [
        "\n".join(message["content"] for message in body["messages"] if isinstance(message["content"], str))
        for body in sent if "submit_review" in body["tools"]
    ]
    assert reviews and all("DRAFT:\nA written draft\n" in review for review in reviews)


@pytest.mark.parametrize("kind", ["fence", "double", "scalar", "concatenated"])
async def test_child_tool_arguments_are_normalized_like_core(monkeypatch, kind):
    executed = []

    def tools():
        loaded = recording_tools(executed)()
        loaded["lookup"]["spec"]["parameters"]["properties"]["query"] = {"type": "boolean"}
        return loaded

    def respond(body):
        if h.called(body, "lookup"):
            return h.answer(body)
        raw = '{"query": false}'
        response = h.tool_call("lookup")
        response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = {
            "fence": f"```json\n{raw}\n```", "double": json.dumps(raw), "scalar": '{"query": "false"}',
            "concatenated": raw + raw,
        }[kind]
        return response

    sent, _, _ = await h.run_entry(monkeypatch, "sub_agent", respond, regular_tools=tools)

    assert executed == [False] * (2 if kind == "concatenated" else 1)
    calls = [call["function"]["arguments"] for body in sent[-1:] for message in body["messages"]
             for call in message.get("tool_calls") or []]
    as_written = kind == "scalar" and CORE_REPLAYS_CALLS_AS_WRITTEN
    assert calls == ['{"query": "false"}' if as_written else '{"query": false}'] * len(executed)


def wrapped_in_call_tool(call):
    return {"tool_name": "call_tool", "params": json.dumps(call)}


def message_text(body):
    return "\n".join(message["content"] for message in body["messages"] if isinstance(message["content"], str))


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("wrapped", [False, pytest.param(True, marks=needs_nested_call_tool)])
async def test_a_review_agent_submits_through_call_tool_and_nothing_after_it_runs(monkeypatch, batched, wrapped):
    executed = []
    submission = {"tool_name": "submit_draft", "params": json.dumps({"draft": "Dispatched draft"})}
    submission = wrapped_in_call_tool(submission) if wrapped else submission
    call = {"calls": [submission, h.LOOKUP_CALL]} if batched else submission

    sent, _, _ = await h.run_entry(
        monkeypatch, "llm_review", h.calling(("call_tool", call)), regular_tools=recording_tools(executed),
        settings=h.TOOL_SEARCH_SETTINGS,
    )

    assert not executed
    assert not any(h.called(body, "call_tool") for body in sent if "submit_review" not in body["tools"])
    reviews = [message_text(body) for body in sent if "submit_review" in body["tools"]]
    assert reviews and all("DRAFT:\nDispatched draft\n" in review for review in reviews)
    assert not any("A complete draft" in review for review in reviews)


@needs_nested_call_tool
@h.needs_core_skill_tools
async def test_a_reviewer_submits_through_a_call_tool_wrapped_in_another_and_nothing_after_it_runs(monkeypatch):
    from open_webui.models.skills import SkillForm, Skills

    submission = wrapped_in_call_tool({"tool_name": "submit_review", "params": json.dumps({"key_feedback": "Sent once"})})
    view_skill = {"tool_name": "view_skill", "params": json.dumps({"id": "writer"})}

    def respond(body):
        if "submit_review" in body["tools"] and "call_tool" in body["tools"] and not h.called(body, "call_tool"):
            return h.tool_call("call_tool", {"calls": [submission, view_skill]})
        return h.answer(body)

    await Skills.insert_new_skill("loop-user", SkillForm(id="writer", name="Writer", content="Write well."))
    try:
        sent, _, _ = await h.run_entry(
            monkeypatch, "llm_review", respond,
            settings={**h.TOOL_SEARCH_SETTINGS, "chat.tool_search.defer_builtin_tools": True},
            skill_context=h.SKILL_MANIFEST.replace("<id>skill</id>", "<id>writer</id>"),
        )
    finally:
        await Skills.delete_skill_by_id("writer")

    reviews = [body for body in sent if "submit_review" in body["tools"]]
    assert reviews and all("call_tool" in body["tools"] for body in reviews)
    assert "Write well." not in str([body["messages"] for body in reviews])
    assert not any(h.called(body, "call_tool") for body in reviews)
    assert any("submit_draft" in body["tools"] and "Sent once" in message_text(body) for body in sent)
    assert not any("Review feedback" in message_text(body) for body in sent)


@pytest.mark.parametrize("batched", [False, True])
async def test_a_review_agents_call_tool_naming_its_submission_with_unreadable_params_ends_the_turn_only_in_a_batch(
    monkeypatch, batched,
):
    executed = []
    submission = {"tool_name": "submit_draft", "params": "[]"}
    call = {"calls": [submission, h.LOOKUP_CALL]} if batched else submission

    sent, _, _ = await h.run_entry(
        monkeypatch, "llm_review", h.calling(("call_tool", call)), regular_tools=recording_tools(executed),
        settings=h.TOOL_SEARCH_SETTINGS,
    )

    assert not executed
    followups = [body for body in sent if h.called(body, "call_tool") and "submit_review" not in body["tools"]]
    reviews = [message_text(body) for body in sent if "submit_review" in body["tools"]]
    if batched:
        assert not followups
        assert reviews and all("DRAFT:\nAgent did not submit via submit_draft." in review for review in reviews)
    else:
        assert followups and all(
            [m["content"] for m in body["messages"] if m["role"] == "tool"][0] == "Error: Tool arguments must be a JSON object."
            for body in followups
        )
        assert reviews and all("DRAFT:\nA complete draft\n" in review for review in reviews)


@pytest.mark.parametrize("params", [json.dumps({"draft": "Cut-off draft"}), "[]"], ids=["readable", "unreadable"])
async def test_a_review_agents_submission_batched_in_a_reply_cut_off_before_its_end_does_not_end_its_turn(
    monkeypatch, params,
):
    from open_webui.utils.tool_calling import INCOMPLETE_CALL_ERROR

    executed = []
    batch = {"calls": [{"tool_name": "submit_draft", "params": params}, h.LOOKUP_CALL]}

    def respond(body):
        if "submit_review" not in body["tools"] and "call_tool" in body["tools"] and not h.called(body, "call_tool"):
            response = h.tool_call("call_tool", batch)
            response["choices"][0]["finish_reason"] = "length"
            return response
        return h.answer(body)

    sent, _, _ = await h.run_entry(
        monkeypatch, "llm_review", respond, regular_tools=recording_tools(executed), settings=h.TOOL_SEARCH_SETTINGS,
    )

    assert not executed
    stopped = [body for body in sent if INCOMPLETE_CALL_ERROR in tool_results([body])]
    assert stopped and all("submit_review" not in body["tools"] for body in stopped)
    reviews = [message_text(body) for body in sent if "submit_review" in body["tools"]]
    assert reviews and not any("Cut-off draft" in review for review in reviews)


@pytest.mark.parametrize("final_cut_off", [False, True], ids=["complete_resubmission", "cut_off_resubmission"])
async def test_a_review_agent_resubmits_in_full_after_its_submissions_were_cut_off(monkeypatch, final_cut_off):
    from open_webui.utils.tool_calling import INCOMPLETE_CALL_ERROR

    draft = {"draft": "Cut-off draft"}

    def respond(body):
        if "submit_review" in body["tools"]:
            return h.answer(body)
        response = {"choices": [{"message": {"content": "", "tool_calls": [
            {"id": f"submit{i}", "type": "function", "function": {"name": "submit_draft", "arguments": json.dumps(draft)}}
            for i in range(1 if body["tools"] == {"submit_draft"} else 2)
        ]}}]}
        if body["tools"] != {"submit_draft"} or final_cut_off:
            response["choices"][0]["finish_reason"] = "length"
        return response

    sent, _, _ = await h.run_entry(monkeypatch, "llm_review", respond, regular_tools=h.loop_tools)

    finals = [body for body in sent if body["tools"] == {"submit_draft"}]
    assert finals and all(INCOMPLETE_CALL_ERROR in tool_results([body]) for body in finals)
    reviews = [message_text(body) for body in sent if "submit_review" in body["tools"]]
    assert reviews and all(("DRAFT:\nCut-off draft\n" in review) is not final_cut_off for review in reviews)


@needs_nested_call_tool
@pytest.mark.parametrize("member, first", [
    ("wrapped_unreadable_submission", wrapped_in_call_tool({"tool_name": "submit_draft", "params": "[]"})),
    ("wrapped_unavailable_submission", wrapped_in_call_tool(
        {"tool_name": "submit_review", "params": json.dumps({"key_feedback": "Not a writer's tool"})},
    )),
    ("wrapped_other_tool", wrapped_in_call_tool(h.LOOKUP_CALL)),
])
async def test_a_review_agents_call_tool_member_that_reaches_no_submission_lets_the_batch_and_turn_go_on(
    monkeypatch, member, first,
):
    executed = []
    batch = {"calls": [first, h.LOOKUP_CALL]}

    sent, _, _ = await h.run_entry(
        monkeypatch, "llm_review", h.calling(("call_tool", batch)), regular_tools=recording_tools(executed),
        settings=h.TOOL_SEARCH_SETTINGS,
    )

    found = {"tool_name": "lookup", "status": "completed", "output": [{"type": "input_text", "text": "found"}]}
    first_result = {
        "wrapped_unreadable_submission": "Error: Tool arguments must be a JSON object.",
        "wrapped_unavailable_submission": 'Error: Tool "submit_review" is not available. Search for an available tool.',
        "wrapped_other_tool": "found",
    }[member]
    followups = [body for body in sent if h.called(body, "call_tool") and "submit_review" not in body["tools"]]
    assert followups
    for body in followups:
        calls = [call["function"] for message in body["messages"] for call in message.get("tool_calls") or []]
        assert calls[0] == {"name": "call_tool", "arguments": json.dumps(batch)}
        assert json.loads(next(m["content"] for m in body["messages"] if m["role"] == "tool")) == {"results": [
            {"tool_name": first["tool_name"], "status": "completed" if first_result == "found" else "failed",
             "output": [{"type": "input_text", "text": first_result}]},
            found,
        ]}
    assert executed == ["key"] * len(followups) * (2 if member == "wrapped_other_tool" else 1)
    reviews = [message_text(body) for body in sent if "submit_review" in body["tools"]]
    assert reviews and all("DRAFT:\nA complete draft\n" in review for review in reviews)


@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_a_call_tool_batch_naming_a_tool_by_a_non_string_gets_cores_error_and_the_loop_goes_on(monkeypatch, entry):
    batch = {"calls": [{"tool_name": ["lookup"], "params": "{}"}, h.LOOKUP_CALL]}

    sent, _, _ = await h.run_entry(
        monkeypatch, entry, h.calling(("call_tool", batch)), regular_tools=h.loop_tools, settings=h.TOOL_SEARCH_SETTINGS,
    )

    results = [json.loads(result) for result in tool_results(sent) if result.startswith('{"results"')]
    assert results and all(
        [entry["output"][0]["text"] for entry in result["results"]]
        == ["Error: tool_name must be a non-empty string.", "found"]
        for result in results
    )


@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_a_call_tool_that_fails_to_find_its_tool_twice_stops_tool_use(monkeypatch, entry):
    from open_webui.utils.tool_calling import FINAL_ANSWER_PROMPT

    missing = 'Error: Tool "missing" is not available. Search for an available tool.'

    def respond(body):
        if "call_tool" in body["tools"]:
            return h.tool_call("call_tool", {"tool_name": "missing", "params": "{}"})
        return h.answer(body)

    sent, _, _ = await h.run_entry(
        monkeypatch, entry, respond, regular_tools=h.loop_tools, settings=h.TOOL_SEARCH_SETTINGS,
        valves={"MAX_ITERATIONS": 6},
    )

    histories = [tool_results([body]) for body in sent if missing in tool_results([body])]
    assert histories and max(results.count(missing) for results in histories) == 3
    stopped = [body for body in sent if tool_results([body]).count(missing) == 3]
    assert stopped and all(
        FINAL_ANSWER_PROMPT in str(body["messages"]) or "Tool use has stopped for this response." in str(body["messages"])
        for body in stopped
    )


async def test_agent_tools_run_together_by_parallel_tools_ask_one_question_at_a_time(monkeypatch):
    from pathlib import Path

    from open_webui.utils import chat as core_chat
    from open_webui.utils import models as core_models

    h.keep_core_config(monkeypatch, APPROVAL_SETTINGS)
    model = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    request = h.parallel_request(model)
    monkeypatch.setattr(core_models, "get_all_models", AsyncMock(return_value=[model]))
    agents = {name: Path(importlib.import_module(name).__file__).read_text() for name in ("sub_agent", "llm_review")}
    metadata = await h.core_chat_tools(
        monkeypatch, request, h.make_user("admin"), model,
        workspace={**agents, "record": ASKING_TOOL},
        params={"function_calling": "native", "tool_approval_mode": "ask"},
    )
    asked, waiting, most = [], [0], [0]

    async def event_call(event):
        if event.get("type") not in ("confirmation", "input"):
            return None
        asked.append(event["data"]["tool_call"]["name"] if event["type"] == "confirmation" else "input")
        waiting[0] += 1
        most[0] = max(most[0], waiting[0])
        await asyncio.sleep(0.01)
        waiting[0] -= 1
        return True

    respond = h.calling(("lookup", {"command": "key"}))

    async def provider(*, form_data, **_):
        return respond({"tools": h.tool_names(form_data), "messages": form_data["messages"]})

    monkeypatch.setattr(core_chat, "generate_openai_chat_completion", provider)
    await bind_browser(metadata, event_call)

    results = await h.call_parallel(
        metadata,
        ("run_sub_agent", {"description": "A", "prompt": "A"}),
        ("run_sub_agent", {"description": "B", "prompt": "B"}),
        ("llm_review", {"topic": "Write the draft"}),
    )

    assert all("error" not in result for result in results)
    assert asked.count("lookup") >= 3 and asked.count("input") >= 3 and most[0] == 1
