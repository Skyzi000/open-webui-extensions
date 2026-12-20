"""Parallel Tools on Core 0.14.0: file results keep Core's paragraph markers, and a program calls only the selected tools."""

import json
import re
from unittest.mock import AsyncMock

import pytest
from open_webui.tools import builtin
from open_webui.utils import middleware
from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

import parallel_tools
import test_core_agent_loops as h

RAG_TEMPLATE = "<context>\n[context]\n</context>"
REPORT = {"id": "file-1", "filename": "report.txt", "content": "First paragraph.\n\nSecond paragraph."}
CHUNKS = [
    {"file_id": "file-1", "source": "report.txt", "content": "First chunk."},
    {"file_id": "file-1", "source": "report.txt", "content": "Second chunk."},
]
CHAT_MODEL = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
PROGRAM_SETTINGS = {"chat.programmatic_tool_calling.enable": True, "chat.programmatic_tool_calling.timeout": 30}
PROGRAM_PATHS = [pytest.param(False, id="direct")]
if hasattr(builtin, "run_program"):
    PROGRAM_PATHS.append(pytest.param(True, id="program"))


def cited_numbers(result):
    return re.findall(r'<source id="(\d+)"', result)


@pytest.mark.skipif(
    not hasattr(middleware, "get_citation_ids"), reason="Open WebUI before 0.13.5 saves no citation numbers"
)
@pytest.mark.parametrize(("name", "result", "marked", "paragraphs"), [
    (
        "view_file",
        REPORT,
        {**REPORT, "content": "[1#1] First paragraph.\n\n[1#2] Second paragraph."},
        ["First paragraph.", "Second paragraph."],
    ),
    (
        "query_chat_files",
        CHUNKS,
        [{**CHUNKS[0], "content": "[1#1] First chunk."}, {**CHUNKS[1], "content": "[1#2] Second chunk."}],
        ["First chunk.", "Second chunk."],
    ),
])
async def test_parallel_hands_the_model_cores_paragraph_markers_with_their_sources(monkeypatch, name, result, marked, paragraphs):
    sources = []

    async def emit(event):
        if event["type"] == "source":
            sources.append(event["data"])

    async def read():
        return json.dumps(result)

    h.keep_core_config(monkeypatch, {"rag.template": RAG_TEMPLATE})
    [item] = json.loads(await parallel_tools.Tools().run_tools_parallel(
        [parallel_tools.ToolCallItem(name=name, args={})],
        __request__=h.parallel_request(CHAT_MODEL), __user__=h.make_user("admin").model_dump(),
        __metadata__={"model": CHAT_MODEL, "model_id": "chat", "tools": {
            name: {"type": "builtin", "tool_id": f"builtin:{name}", "spec": {"name": name}, "callable": read},
        }},
        __event_emitter__=emit,
    ))["results"]

    [source] = sources
    assert source["citation_ids"] == [1] * len(source["document"])
    assert cited_numbers(item["citation_context"]) == ["1"] * len(source["document"])
    if hasattr(middleware, "mark_tool_result"):
        assert item["result"] == marked
        assert [
            (paragraph["id"], document[paragraph["start"]:paragraph["end"]])
            for document, spans in zip(source["document"], source["paragraphs"])
            for paragraph in spans
        ] == list(enumerate(paragraphs, 1))
    else:
        assert item["result"] == result
        assert "paragraphs" not in source


@pytest.mark.parametrize("text", ["2024 was a leap year.\n\nSo was 2020.", "[1] not JSON", "{not JSON either"])
async def test_parallel_returns_an_uncited_text_result_unchanged(text):
    async def fetch(url: str):
        return text

    model = {**CHAT_MODEL, "info": {"meta": {"capabilities": {"citations": False}}}}
    [item] = json.loads(await parallel_tools.Tools().run_tools_parallel(
        [parallel_tools.ToolCallItem(name="fetch_url", args={"url": "https://example.com"})],
        __request__=h.parallel_request(model), __user__=h.make_user("admin").model_dump(),
        __metadata__={"model": model, "model_id": "chat", "tools": {
            "fetch_url": {
                "type": "builtin", "tool_id": "builtin:fetch_url", "callable": fetch,
                "spec": {"name": "fetch_url", "parameters": {"type": "object", "properties": {"url": {"type": "string"}}}},
            },
        }},
    ))["results"]

    assert item["result"] == text
    assert "citation_context" not in item


async def test_parallel_leaves_a_tool_merely_named_like_a_program_alone(monkeypatch):
    metadata = await h.core_chat_tools(
        monkeypatch, h.parallel_request(CHAT_MODEL), h.make_user("admin"), CHAT_MODEL,
        workspace={"workspace": (
            "import json\n\n\nclass Tools:\n"
            "    async def run_program(self, code: str = '', __metadata__: dict = None) -> str:\n"
            "        return json.dumps(sorted(__metadata__['tools']))\n"
        )},
    )

    [offered] = await h.call_parallel(metadata, ("run_program", {"code": "pass"}))

    assert "run_tools_parallel" in offered


@h.needs_saved_message_files
@pytest.mark.parametrize("program", PROGRAM_PATHS)
async def test_parallel_keeps_the_full_reply_attachment_list_in_db_and_ui(monkeypatch, program):
    from open_webui.models.chats import ChatForm, Chats
    from open_webui.models.users import Users
    from open_webui.socket import main as socket_main

    h.keep_core_config(monkeypatch, PROGRAM_SETTINGS)
    user = h.make_user("admin")
    await Users.insert_new_user(user.id, "Loop User", "loop-user@example.com", role="admin")
    old, new = [{"type": "image", "url": f"/{name}"} for name in ("old", "new")]
    chat = await Chats.insert_new_chat("file-events", user.id, ChatForm(chat={"history": {"messages": {
        "reply": {"id": "reply", "role": "assistant", "content": "", "files": [old]},
    }}}))
    shown = []

    async def capture(event, payload, **_):
        if payload["data"]["type"] == "files":
            shown.append(list(payload["data"]["data"]["files"]))

    monkeypatch.setattr(socket_main.sio, "emit", capture)
    try:
        metadata = await h.core_chat_tools(
            monkeypatch, h.parallel_request(CHAT_MODEL), user, CHAT_MODEL, chat_id=chat.id,
            workspace={"attach": (
                "class Tools:\n"
                "    async def attach(self, __event_emitter__=None) -> str:\n"
                f"        await __event_emitter__({{'type': 'files', 'data': {{'files': {[new]!r}}}}})\n"
                "        return 'attached'\n"
            )},
        )
        call = ("run_program", {"code": "print(await call_tool('attach', {}))"}) if program else ("attach", {})
        [result] = await h.call_parallel(metadata, call)
        saved = await Chats.get_message_metadata(chat.id, "reply", "files")
    finally:
        await Chats.delete_chat_by_id(chat.id)
        await Users.delete_user_by_id(user.id)

    if program:
        assert result["status"] == "success", result
        assert result["stdout"].strip() == "attached"
    else:
        assert result == "attached"
    assert saved == [old, new], (saved, shown)
    assert shown and all(files == saved for files in shown), shown


@pytest.mark.parametrize("program", PROGRAM_PATHS)
@pytest.mark.parametrize("entry", ["sub_agent", "parallel_sub_agents"])
async def test_parallel_uses_the_callers_status_source_and_confirmation_handlers(monkeypatch, entry, program):
    events = []
    source = {"document": ["Evidence"], "metadata": [{"source": "Probe"}], "source": {"name": "Probe"}}
    confirmation = {"type": "confirmation", "data": {"title": "Continue?", "message": "Continue?"}}
    caller = AsyncMock(return_value=True)

    async def emit(event):
        events.append(event)

    async def probe(__event_emitter__=None, __event_call__=None):
        await __event_emitter__({"type": "status", "data": {"description": "Probe progress"}})
        await __event_emitter__({"type": "source", "data": source})
        return "approved" if await __event_call__(confirmation) else "denied"

    async def bound_tools(extra_params):
        return {
            name: {
                "tool_id": "parallel" if name == "run_tools_parallel" else "probe",
                "callable": await get_async_tool_function_and_apply_extra_params(
                    function, {**extra_params, "__id__": "parallel", **params},
                ),
                "spec": {"name": name, "parameters": {"type": "object", "properties": properties}},
            }
            for name, function, properties, params in (
                ("run_tools_parallel", parallel_tools.Tools().run_tools_parallel, {"tool_calls": {"type": "array"}}, {}),
                ("probe", probe, {}, {"__event_call__": AsyncMock(return_value=False)}),
            )
        }

    call = (
        {"name": "run_program", "args": {"code": "print(await call_tool('probe', {}))"}}
        if program else {"name": "probe", "args": {}}
    )
    sent, _, _ = await h.run_entry(
        monkeypatch, entry, h.calls_in_order(("run_tools_parallel", {"tool_calls": [call]})),
        settings=PROGRAM_SETTINGS, bound_tools=bound_tools, extra_models={"child": h.child_model()},
        event_emitter=emit, event_call=caller,
    )
    [reply] = [message for message in sent[-1]["messages"] if message["role"] == "tool"]
    [item] = json.loads(reply["content"])["results"]
    statuses = [
        event["data"]["description"] for event in events
        if event["type"] == "status" and event["data"].get("description", "").endswith("Probe progress")
    ]
    assert statuses == ["[1] Probe progress" if entry == "parallel_sub_agents" else "Probe progress"]
    assert [event["data"] for event in events if event["type"] == "source"] == [source]
    caller.assert_awaited_once_with(confirmation)
    if program:
        assert item["result"]["status"] == "success", item
        assert item["result"]["stdout"].strip() == "approved"
    else:
        assert item["result"] == "approved"


if hasattr(builtin, "run_program"):

    async def test_a_program_a_parallel_sub_agent_runs_reports_through_its_own_emitter(monkeypatch):
        events = []

        async def emit(event):
            events.append(event)

        async def probe(__event_emitter__=None):
            await __event_emitter__({"type": "status", "data": {"description": "Probe progress"}})
            return "probed"

        async def generate_image(__event_emitter__=None):
            await __event_emitter__({"type": "chat:message:files", "data": {"files": [{"type": "image", "url": "/new"}]}})
            return "generated"

        async def bound_tools(extra_params):
            return {
                name: {
                    "tool_id": tool_id, "type": kind,
                    "callable": await get_async_tool_function_and_apply_extra_params(function, extra_params),
                    "spec": {"name": name, "parameters": {"type": "object", "properties": {}}},
                }
                for name, tool_id, kind, function in (
                    ("probe", "probe", "", probe), ("generate_image", "builtin:generate_image", "builtin", generate_image),
                )
            }

        code = "print(await call_tool('probe', {}))\nprint(await call_tool('generate_image', {}))"
        sent, _, _ = await h.run_entry(
            monkeypatch, "parallel_sub_agents", h.calls_in_order(("run_program", {"code": code})),
            settings=PROGRAM_SETTINGS, bound_tools=bound_tools, extra_models={"child": h.child_model()}, event_emitter=emit,
        )

        [reply] = [message for message in sent[-1]["messages"] if message["role"] == "tool"]
        assert json.loads(reply["content"])["stdout"] == "probed\ngenerated\n"
        statuses = [
            event["data"]["description"] for event in events
            if event["type"] == "status" and event["data"].get("description", "").endswith("Probe progress")
        ]
        assert statuses == ["[1] Probe progress"]
        assert [event.get("already_saved") for event in events if event["type"] == "chat:message:files"] == [True]

    async def test_a_childs_program_calls_tools_on_the_childs_own_request_and_metadata(monkeypatch):
        from open_webui.models.notes import NoteForm, Notes
        from open_webui.models.users import Users

        monkeypatch.setattr(Users, "get_user_by_id", AsyncMock(return_value=h.make_user("admin")))
        note = await Notes.insert_new_note("loop-user", NoteForm(title="Plan", data={"content": {"md": "old"}}))
        edit_tool, edit_arguments = h.note_edit(note.id)
        parent_reads = {}

        async def probe(__request__=None, __metadata__: dict = None):
            return json.dumps([__metadata__.get("task"), id(__request__)])

        async def bound_tools(extra_params):
            load = {key: extra_params[key] for key in ("__request__", "__metadata__", "__user__")}
            return {
                "run_tools_parallel": {
                    "tool_id": "parallel",
                    "callable": await get_async_tool_function_and_apply_extra_params(
                        parallel_tools.Tools().run_tools_parallel, {**extra_params, "__id__": "parallel"},
                    ),
                    "spec": {"name": "run_tools_parallel", "parameters": {
                        "type": "object", "properties": {"tool_calls": {"type": "array"}},
                    }},
                },
                "probe": {
                    "tool_id": "probe", "callable": await get_async_tool_function_and_apply_extra_params(probe, load),
                    "spec": {"name": "probe", "parameters": {"type": "object", "properties": {}}},
                },
            }

        code = (
            "await call_tool({!r}, {})\n".format(*h.note_view(note.id))
            + "print(json.dumps(await call_tool('probe', {})))"
        )
        try:
            sent, _, _ = await h.run_entry(
                monkeypatch, "sub_agent", h.calls_in_order(
                    ("run_tools_parallel", {"tool_calls": [
                        {"name": "run_program", "args": {"code": code}}, {"name": "probe", "args": {}},
                    ]}),
                    (edit_tool, edit_arguments),
                ),
                extra_models={"child": h.child_model()},
                settings={
                    "notes.enable": True,
                    "chat.programmatic_tool_calling.enable": True,
                    "chat.programmatic_tool_calling.timeout": 30,
                },
                valves={"ENABLE_NOTES_TOOLS": True}, bound_tools=bound_tools,
                request_state={"note_page_revisions": parent_reads},
            )
        finally:
            await Notes.delete_note_by_id(note.id)

        replies = {message["tool_call_id"]: message["content"] for message in sent[-1]["messages"] if message["role"] == "tool"}
        program, direct = json.loads(replies["run_tools_parallel"])["results"]

        edit = json.loads(replies[edit_tool])
        assert edit.get("status") == "success" and parent_reads == {}, (edit, parent_reads)
        assert program["result"]["status"] == "success", program
        inner = json.loads(program["result"]["stdout"])
        assert inner == direct["result"] and inner[0] == "sub_agent"

    async def test_cores_run_program_through_parallel_calls_only_the_selected_tools(monkeypatch):
        h.keep_core_config(monkeypatch, {"chat.programmatic_tool_calling.enable": True})
        metadata = await h.core_chat_tools(
            monkeypatch, h.parallel_request(CHAT_MODEL), h.make_user("admin"), CHAT_MODEL,
            workspace={
                "allowed": h.workspace_tool("allowed", "yes "),
                "excluded": h.workspace_tool("excluded", "no "),
            },
            valves={"EXCLUDED_TOOL_IDS": "excluded"},
        )

        [result] = await h.call_parallel(metadata, ("run_program", {"code": (
            "print(json.dumps(sorted(tools)))\n"
            "print(await call_tool('excluded', {}))\n"
            "print(await call_tool('run_tools_parallel', {}))\n"
            "print(await call_tool('allowed', {}))"
        )}))

        assert result["status"] == "success", result
        offered, *replies = result["stdout"].splitlines()
        offered = set(json.loads(offered))
        assert "allowed" in offered and not {"excluded", "run_tools_parallel"} & offered
        assert replies == [
            'Error: No tool named "excluded". Use the exact name from your tool list.',
            'Error: No tool named "run_tools_parallel". Use the exact name from your tool list.',
            "yes ",
        ]

    async def test_a_program_run_through_parallel_calls_the_selected_tools_on_the_bindings_core_gave_them(monkeypatch):
        h.keep_core_config(monkeypatch, PROGRAM_SETTINGS)
        request = h.parallel_request(CHAT_MODEL)
        metadata = await h.core_chat_tools(
            monkeypatch, request, h.make_user("admin"), CHAT_MODEL,
            workspace={
                "where": (
                    "import json\n\n\nclass Tools:\n"
                    "    async def where(self, __request__=None, __metadata__: dict = None) -> str:\n"
                    "        return json.dumps([id(__request__), __metadata__['model_id']])\n"
                ),
                "excluded": h.workspace_tool("excluded", "no "),
            },
            valves={"EXCLUDED_TOOL_IDS": "excluded"},
        )
        chat_tools = metadata["tools"]
        # Core's run_program leaves itself and ask_user out of the list it offers a program.
        offered = sorted(name for name in chat_tools if name not in ("ask_user", "run_program", "excluded", "run_tools_parallel"))

        [result] = await h.call_parallel(metadata, ("run_program", {"code": (
            "print(json.dumps(sorted(tools)))\n"
            "print(json.dumps(await call_tool('where', {})))\n"
            "print(await call_tool('excluded', {}))"
        )}))

        assert result["status"] == "success", result
        listed, where, excluded = result["stdout"].splitlines()
        assert json.loads(listed) == offered
        assert json.loads(where) == [id(request), "chat"]
        assert excluded == 'Error: No tool named "excluded". Use the exact name from your tool list.'
        assert metadata["tools"] is chat_tools

    @pytest.mark.parametrize("program", [False, True], ids=["direct", "program"])
    async def test_parallel_saves_an_automation_with_only_the_selected_tools(monkeypatch, program):
        from open_webui.models.automations import AutomationRuns, Automations
        from open_webui.models.users import Users

        h.keep_core_config(monkeypatch, {"automations.enable": True, "automations.code_timeout": 30, **PROGRAM_SETTINGS})
        user = h.make_user("admin")
        await Users.insert_new_user(user.id, "Loop User", "loop-user@example.com", role="admin")
        saved = []
        try:
            metadata = await h.core_chat_tools(
                monkeypatch, h.parallel_request(CHAT_MODEL), user, CHAT_MODEL,
                workspace={"allowed": h.workspace_tool("allowed", "yes "), "excluded": h.workspace_tool("excluded", "no ")},
                valves={"EXCLUDED_TOOL_IDS": "excluded"},
            )
            replies = {}
            for tool in ("allowed", "excluded"):
                manage = {"method": "create", "automation": {
                    "name": f"Check {tool}",
                    "action": {"type": "code", "code": f'await call_tool("{tool}.{tool}", {{}})\nreturn None'},
                }}
                if program:
                    [result] = await h.call_parallel(metadata, ("run_program", {
                        "code": f"print(json.dumps(await call_tool('manage_automation', {json.dumps(manage)})))",
                    }))
                    assert result["status"] == "success", result
                    replies[tool] = json.loads(result["stdout"])
                else:
                    [result] = await h.call_parallel(metadata, ("manage_automation", manage))
                    replies[tool] = json.loads(result) if isinstance(result, str) else result
                if "id" in replies[tool]:
                    saved.append(replies[tool]["id"])

            action = (await Automations.get_by_id(replies["allowed"]["id"])).data["action"]
            assert [tool["name"] for tool in action["tools"]] == ["allowed"]
            assert 'No tool "excluded.excluded" in this chat' in replies["excluded"]["error"]
        finally:
            for automation_id in saved:
                await AutomationRuns.delete_by_automation(automation_id)
                await Automations.delete(automation_id)
            await Users.delete_user_by_id(user.id)

    async def test_a_program_run_through_parallel_leaves_tool_searchs_call_tool_without_a_callable(monkeypatch):
        from open_webui.utils.tool_search import apply_tool_search

        h.keep_core_config(monkeypatch, {**PROGRAM_SETTINGS, **h.TOOL_SEARCH_SETTINGS})
        metadata = await h.core_chat_tools(
            monkeypatch, h.parallel_request(CHAT_MODEL), h.make_user("admin"), CHAT_MODEL,
            workspace={"allowed": h.workspace_tool("allowed", "yes ")},
        )
        chat_tools = metadata["tools"]
        chat_tools.update(h.loop_tools())
        if "call_tool" not in chat_tools:
            assert await apply_tool_search({"messages": []}, metadata, chat_tools) == {"lookup"}
        assert "callable" not in chat_tools["call_tool"]
        code = "print(json.dumps(sorted(tools)))"

        core = json.loads(json.loads(await chat_tools["run_program"]["callable"](code=code))["stdout"])
        [result] = await h.call_parallel(metadata, ("run_program", {"code": code}))

        assert "call_tool" not in core and "search_tools" in core
        assert json.loads(result["stdout"]) == [name for name in core if name != "run_tools_parallel"]
