"""Nested agents on Core 0.14.0: machine tools, attached knowledge, chat context and request metadata of a child."""

import asyncio
import copy
import importlib
import importlib.util
import inspect
import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from open_webui.tools import builtin
from open_webui.utils import tools as core_tools

import test_core_agent_loops as h

SHELL_TOOLS = ("read_user_terminal", "send_user_terminal_input")
CORE_TIMERS = (
    importlib.import_module("open_webui.utils.timers") if importlib.util.find_spec("open_webui.utils.timers") else None
)
needs_timer_chat_context = pytest.mark.skipif(
    CORE_TIMERS is None or "chat_context" not in inspect.getsource(CORE_TIMERS.create_timer),
    reason="Core before 0.12.0 saves no chat_context with a timer",
)


def core_filters_knowledge():
    """Whether Core leaves out the attached files the user cannot read."""
    get_attached_knowledge = getattr(core_tools, "get_attached_knowledge", None)
    return get_attached_knowledge is not None and "user" in inspect.signature(get_attached_knowledge).parameters


def stub_machine(monkeypatch, posted):
    """Core's real ``get_machine_tools`` for a machine of the user's own whose ``run_command`` leaves a process running."""
    machines = importlib.import_module("open_webui.utils.machines")
    subagents = importlib.import_module("open_webui.utils.subagents")

    async def find_machine_connection(user, machine_id, metadata, request=None):
        return {"id": machine_id, "owner_id": user.id, "url": "http://machine.invalid", "auth_type": "none"}

    monkeypatch.setattr(machines, "find_machine_connection", find_machine_connection)
    h.patch_core_machines(monkeypatch, agents_md=AsyncMock(return_value=None))
    monkeypatch.setattr(core_tools, "ENABLE_TOOL_SERVERS", True)
    monkeypatch.setattr(core_tools, "get_tool_server_data", AsyncMock(return_value={"paths": {
        f"/{name}": {"post": {"operationId": name, "parameters": [{"name": name, "in": "query", "schema": {"type": "string"}}]}}
        for name in ("run_command", *SHELL_TOOLS)
    }}))
    monkeypatch.setattr(core_tools, "get_machine_cwd", AsyncMock(return_value=None))
    monkeypatch.setattr(core_tools, "get_machine_system_prompt", AsyncMock(return_value=None))

    async def execute_tool_server(*, name, **_):
        return {"id": "process", "status": "running"} if name == "run_command" else "shell output"

    monkeypatch.setattr(core_tools, "execute_tool_server", execute_tool_server)
    if importlib.util.find_spec("open_webui.utils.machines.tunnel") is not None:
        monkeypatch.setattr(
            importlib.import_module("open_webui.utils.machines.tunnel"), "get_tunnel", AsyncMock(), raising=False
        )

    async def insert_process_message(request, user, metadata, connection, process):
        posted.append(metadata)

    monkeypatch.setattr(subagents, "insert_process_message", insert_process_message, raising=False)


def tool_results(sent, name):
    return [message["content"] for body in sent for message in body["messages"] if message.get("tool_call_id") == name]


@h.needs_machines
@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_children_run_machine_commands_as_an_internal_run(monkeypatch, entry):
    posted = []
    stub_machine(monkeypatch, posted)
    parent_metadata = {
        **h.ENTRY_METADATA, "chat_id": "chat-1", "machine_id": "machine-1",
        "tools": {name: {"type": "terminal", "tool_id": "machine:machine-1", "spec": {"name": name}} for name in SHELL_TOOLS},
    }
    sent, _, _ = await h.run_entry(
        monkeypatch, entry, h.calls_in_order(("run_command", {"run_command": "sleep 60"})),
        parent_metadata=parent_metadata, valves={"ENABLE_TERMINAL_TOOLS": True},
    )
    await asyncio.sleep(0)

    assert posted == []
    results = tool_results(sent, "run_command")
    assert results and all(json.loads(result) == {"id": "process", "status": "running"} for result in results)
    [command] = {tool["function"]["description"] for body in sent for tool in body["raw_tools"] if tool["function"]["name"] == "run_command"}
    assert "starts your next reply" not in command
    assert any(set(SHELL_TOOLS) <= body["tools"] for body in sent)
    assert "internal" not in parent_metadata


@h.needs_display_file
@pytest.mark.parametrize("role", ["user", "admin"])
async def test_children_keep_knowledge_viewers_only_for_knowledge_core_lets_the_user_read(monkeypatch, role):
    from open_webui.models.files import FileForm, Files

    shown = role == "admin" or not core_filters_knowledge()
    file_id = str(uuid.uuid4())
    await Files.insert_new_file(
        "another-user", FileForm(id=file_id, filename="secret.pdf", path="", meta={"name": "secret.pdf"}),
    )
    try:
        sent, _, _ = await h.run_entry(
            monkeypatch, "sub_agent", h.answer, role=role,
            extra_models={"child": h.child_model(capabilities={"file_context": False}, knowledge=[
                {"type": "file", "id": file_id, "name": "secret.pdf"},
            ])},
            parent_metadata={**h.ENTRY_METADATA, "files": [{"type": "file", "id": "upload"}, {"type": "note", "id": "note"}]},
            valves={"ENABLE_FILE_TOOLS": False},
        )
    finally:
        await Files.delete_file_by_id(file_id)

    children = [body for body in sent if body["model"] == "child"]
    assert children and all("query_knowledge_files" in body["tools"] for body in children)
    assert all(("view_file" in body["tools"]) is shown and ("display_file" in body["tools"]) is shown for body in children)
    assert all("list_chat_files" not in body["tools"] for body in children)


@pytest.mark.parametrize("valves", [
    {},
    {"ENABLE_FILE_TOOLS": False},
    {"ENABLE_NOTES_TOOLS": False},
    {"ENABLE_FILE_TOOLS": False, "ENABLE_NOTES_TOOLS": False},
    {"ENABLE_FILE_TOOLS": False, "ENABLE_KNOWLEDGE_TOOLS": False},
    {"ENABLE_NOTES_TOOLS": False, "ENABLE_KNOWLEDGE_TOOLS": False},
], ids=[
    "default valves", "file tools off", "notes tools off", "file and notes tools off", "file and knowledge tools off",
    "notes and knowledge tools off",
])
async def test_children_keep_knowledge_viewers_by_cores_own_file_access_check(monkeypatch, valves):
    from open_webui.models.files import FileForm, Files

    checked = []
    has_access_to_file = getattr(core_tools, "has_access_to_file", None)

    async def count_access(file_id, access_type, user, *args, **kwargs):
        checked.append(file_id)
        return await has_access_to_file(file_id, access_type, user, *args, **kwargs)

    if has_access_to_file is not None:
        monkeypatch.setattr(core_tools, "has_access_to_file", count_access)
    files = {owner: str(uuid.uuid4()) for owner in ("loop-user", "another-user")}
    for owner, file_id in files.items():
        await Files.insert_new_file(owner, FileForm(id=file_id, filename="plan.pdf", path="", meta={"name": "plan.pdf"}))
    try:
        sent, _, _ = await h.run_entry(
            monkeypatch, "sub_agent", h.answer, role="user",
            extra_models={"child": h.child_model(knowledge=[
                *({"type": "file", "id": file_id, "name": "plan.pdf"} for file_id in files.values()),
                {"type": "note", "id": "attached-note", "name": "Plan"},
            ])},
            valves=valves,
        )
    finally:
        for file_id in files.values():
            await Files.delete_file_by_id(file_id)

    children = [body for body in sent if body["model"] == "child"]
    assert children
    assert sorted(checked) == sorted(files.values() if core_filters_knowledge() else [])
    knowledge = valves.get("ENABLE_KNOWLEDGE_TOOLS", True)
    assert all(("view_file" in body["tools"]) is knowledge for body in children)
    notes = valves.get("ENABLE_NOTES_TOOLS", True)
    assert all(("view_note" in body["tools"]) is (notes or knowledge) for body in children)


@pytest.mark.parametrize("knowledge, expected", [
    ([{"type": "note", "id": "attached-note"}], True),
    ([{"type": "file", "id": "attached-file"}], False),
    ([{"type": "note"}], False),
    ([], False),
], ids=["note", "file", "note without id", "none"])
async def test_child_keeps_view_note_only_for_bound_note_knowledge(monkeypatch, knowledge, expected):
    sent, _, _ = await h.run_entry(
        monkeypatch, "sub_agent", h.answer,
        extra_models={"child": h.child_model(knowledge=knowledge)},
        settings={"notes.enable": True},
        valves={"ENABLE_NOTES_TOOLS": False, "ENABLE_KNOWLEDGE_TOOLS": True},
    )

    children = [body for body in sent if body["model"] == "child"]
    assert children and all(("view_note" in body["tools"]) is expected for body in children)


@needs_timer_chat_context
@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_children_set_timers_that_continue_the_parent_chat_with_its_chat_context(monkeypatch, entry):
    from open_webui.models.chats import Chats

    saved = []

    async def insert_new_chat(chat_id, user_id, form_data, *args, **kwargs):
        saved.append(kwargs.get("internal_meta") or {})
        return SimpleNamespace(id=chat_id)

    monkeypatch.setattr(Chats, "insert_new_chat", insert_new_chat)
    chat_context = {
        "messages": [{"role": "system", "content": "Parent instructions."}],
        "params": {
            "system": "Parent instructions.", "tool_approval_mode": "full", "temperature": 0.2,
            "model_controls": {"parent": {"reasoning_effort": "low"}},
        },
        "chat_variables": {"PROJECT": "Aurora"},
    }
    parent_metadata = {**h.ENTRY_METADATA, "chat_id": "chat-1", "chat_context": chat_context}
    parent_before = copy.deepcopy(parent_metadata)
    sent, _, _ = await h.run_entry(
        monkeypatch, entry, h.calls_in_order(("timer", {"prompt": "Continue", "at": "10s"})),
        settings={"subagents.enable": True}, valves={"ENABLE_SUBAGENT_TOOLS": True},
        parent_metadata=parent_metadata, entry_kwargs={"__chat_id__": "chat-1"},
    )

    assert any("timer" in body["tools"] for body in sent)
    results = tool_results(sent, "timer")
    assert results and all(json.loads(result)["status"] == "set" for result in results)
    runs = [meta["run"] for meta in saved]
    assert len(runs) == len(results)
    assert all(run["chat_context"] == chat_context for run in runs)
    h.assert_parent_metadata_unchanged(parent_metadata, parent_before)


@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_children_search_chats_and_memories_within_the_parents_folder(monkeypatch, entry):
    from starlette.requests import Request
    from open_webui.models.chats import ChatForm, Chats
    from open_webui.models.folders import FolderForm, Folders
    from open_webui.models.memories import Memories
    from open_webui.models.users import Users

    memory = importlib.import_module("open_webui.utils.memory") if importlib.util.find_spec("open_webui.utils.memory") else None
    scopes_search = hasattr(memory, "get_chat_search_condition")
    user = h.make_user("admin")
    await Users.insert_new_user(user.id, "Loop User", "loop-user@example.com", role=user.role)
    parent_id, inside_id, outside_id = (str(uuid.uuid4()) for _ in range(3))
    folder = await Folders.insert_new_folder(user.id, FolderForm(name="Project", data={"memory": "folder"}))
    chats, memories = [], []
    try:
        for chat_id, folder_id in ((parent_id, folder.id), (inside_id, folder.id), (outside_id, None)):
            chats.append(chat_id)
            await Chats.insert_new_chat(chat_id, user.id, ChatForm(chat={"title": "needle plan"}, folder_id=folder_id))
        memories.append((await Memories.insert_new_memory(user.id, "needle account memory")).id)
        if scopes_search:
            memories.append((await Memories.insert_new_memory(user.id, "needle folder memory", folder_id=folder.id)).id)
        parent_metadata = {
            **h.ENTRY_METADATA, "chat_id": parent_id, "folder_id": folder.id, "features": {"memory": True},
        }
        sent, _, _ = await h.run_entry(
            monkeypatch, entry, h.calls_in_order(("search_chats", {"query": "needle"}), ("search_memories", {"query": "needle"})),
            settings={"memories.enable": True}, valves={"ENABLE_MEMORY_TOOLS": True}, parent_metadata=parent_metadata,
            extra_models={"child": h.child_model()}, entry_kwargs={"__chat_id__": parent_id},
        )
        own = Request({"type": "http", "state": {"metadata": parent_metadata}})
        user_dict = user.model_dump()
        expected = {
            "search_chats": json.loads(await builtin.search_chats(
                query="needle", __request__=own, __user__=user_dict, __chat_id__=parent_id,
            )),
            "search_memories": json.loads(await builtin.search_memories(
                query="needle", __request__=own, __user__=user_dict,
            )),
        }
    finally:
        for chat_id in chats:
            await Chats.delete_chat_by_id(chat_id)
        for memory_id in memories:
            await Memories.delete_memory_by_id(memory_id)
        await Folders.delete_folder_by_id_and_user_id(folder.id, user.id)
        await Users.delete_user_by_id(user.id)

    if scopes_search:
        assert [chat["id"] for chat in expected["search_chats"]] == [inside_id]
        assert [memory["content"] for memory in expected["search_memories"]] == ["needle folder memory"]
    for name, results in expected.items():
        found = tool_results(sent, name)
        assert found and all(json.loads(result) == results for result in found)


if hasattr(builtin, "run_program"):

    @pytest.mark.parametrize("entry", h.ENTRIES)
    async def test_a_program_a_child_calls_itself_runs_tools_on_the_childs_own_request_and_metadata(monkeypatch, entry):
        from open_webui.models.notes import NoteForm, Notes
        from open_webui.models.users import Users
        from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

        monkeypatch.setattr(Users, "get_user_by_id", AsyncMock(return_value=h.make_user("admin")))
        note = await Notes.insert_new_note("loop-user", NoteForm(title="Plan", data={"content": {"md": "old"}}))
        edit_tool, edit_arguments = h.note_edit(note.id)
        parent_reads = {}

        async def probe(__request__=None, __metadata__: dict = None):
            return json.dumps([__metadata__.get("task"), id(__request__)])

        async def bound_tools(extra_params):
            return {
                **h.loop_tools(),
                "probe": {
                    "tool_id": "probe", "type": "tool",
                    "callable": await get_async_tool_function_and_apply_extra_params(probe, extra_params),
                    "spec": {"name": "probe", "parameters": {"type": "object", "properties": {}}},
                },
            }

        code = (
            f"await call_tool('view_note', {{'note_id': {json.dumps(note.id)}}})\n"
            "print(json.dumps(await call_tool('probe', {})))"
        )
        try:
            sent, _, _ = await h.run_entry(
                monkeypatch, entry, h.calls_in_order(
                    ("run_program", {"code": code}), ("probe", {}), (edit_tool, edit_arguments),
                ),
                bound_tools=bound_tools, extra_models={"child": h.child_model()},
                settings={
                    "notes.enable": True, "chat.programmatic_tool_calling.enable": True,
                    "chat.programmatic_tool_calling.timeout": 30,
                },
                valves={"ENABLE_NOTES_TOOLS": True}, request_state={"note_page_revisions": parent_reads},
            )
        finally:
            await Notes.delete_note_by_id(note.id)

        replies = {}
        for body in sent:
            for message in body["messages"]:
                if message.get("role") == "tool":
                    replies.setdefault(message["tool_call_id"], set()).add(message["content"])
        edits = [json.loads(content) for content in replies[edit_tool]]
        programs = [json.loads(content) for content in replies["run_program"]]
        # Agents that run at once and read before another's edit get Core's conflict.
        codes = [edit.get("code") or edit.get("status") for edit in edits]
        assert "success" in codes and set(codes) <= {"success", "page_conflict"}, (edits, parent_reads)
        assert parent_reads == {}
        assert programs and all(program["status"] == "success" for program in programs), programs
        inner = {tuple(json.loads(program["stdout"])) for program in programs}
        assert inner == {tuple(json.loads(content)) for content in replies["probe"]}
        assert all(task for task, _ in inner)


@h.needs_request_filters
@pytest.mark.parametrize("entry", ["parallel_sub_agents", "magi_decision_support", "multi_model_council", "llm_review"])
async def test_agents_sharing_one_loaded_tool_set_each_write_to_their_own_metadata(monkeypatch, entry):
    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

    async def probe(__metadata__: dict = None):
        __metadata__["probed"] = __metadata__.get("probed", 0) + 1
        return "ok"

    async def bound_tools(extra_params):
        return {
            **h.loop_tools(),
            "probe": {
                "tool_id": "probe", "type": "tool",
                "callable": await get_async_tool_function_and_apply_extra_params(probe, extra_params),
                "spec": {"name": "probe", "parameters": {"type": "object", "properties": {}}},
            },
        }

    loops = {}

    def observe(filter_type, form_data, extra_params, request):
        if "probe" in h.tool_names(form_data):
            loops[id(extra_params["__metadata__"])] = extra_params["__metadata__"]

    parent_metadata = {**h.ENTRY_METADATA}
    parent_before = copy.deepcopy(parent_metadata)
    await h.run_entry(
        monkeypatch, entry, h.calls_in_order(("probe", {})), bound_tools=bound_tools, observe=observe,
        parent_metadata=parent_metadata,
        entry_kwargs={"tasks": [{"description": "Task", "prompt": "Task"}, {"description": "Task", "prompt": "Task"}]}
        if entry == "parallel_sub_agents" else None,
    )

    assert len(loops) >= 2 and all(metadata["probed"] == 1 for metadata in loops.values())
    h.assert_parent_metadata_unchanged(parent_metadata, parent_before)
