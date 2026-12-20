"""The builtin Valves added or changed for Open WebUI 0.14 each gate exactly the tools Core ships under them.

Which of a Valve's tools the running Core ships is read from ``open_webui.tools.builtin``: v0.14.1 adds the canvas
and artifact tools; v0.14.0 has ``write_todos``, ``search_tasks``, ``manage_task``, ``manage_model`` and
``run_program``; v0.13.5 has ``create_tasks`` and ``update_task`` for the checklist instead of ``write_todos``, and
none of the others.
"""

import importlib
import json
from pathlib import Path

import pytest
from open_webui.tools import builtin

import parallel_tools
import test_core_agent_loops as h

VALVES = {
    "ENABLE_MODEL_TOOLS": {"manage_model"},
    "ENABLE_PROGRAM_TOOLS": {"run_program"},
    "ENABLE_TODO_TOOLS": {"create_tasks", "update_task", "write_todos"},
    "ENABLE_FOLDER_TASK_TOOLS": {"search_tasks", "manage_task"},
    "ENABLE_CANVAS_TOOLS": {"search_canvases", "manage_canvas"},
    "ENABLE_ARTIFACT_TOOLS": {"search_artifacts", "manage_artifact"},
}
OFF_BY_DEFAULT = {
    "ENABLE_MODEL_TOOLS": set(h.AGENT_MODULES),
    "ENABLE_TODO_TOOLS": {"llm_review"},
    "ENABLE_FOLDER_TASK_TOOLS": {"llm_review"},
    "ENABLE_CANVAS_TOOLS": {"llm_review"},
    "ENABLE_ARTIFACT_TOOLS": {"llm_review"},
}
CORE_GATES = {"ENABLE_CANVAS_TOOLS": "canvas", "ENABLE_ARTIFACT_TOOLS": "artifacts"}
SETTINGS = {
    "tasks.enable": True, "chat.programmatic_tool_calling.enable": True, "canvas.enable": True, "artifacts.enable": True,
}


async def child_run(monkeypatch, entry, valves):
    """The tool names a child agent is given, and the entry's JSON result, under *valves*."""
    results = []
    sent, _, _ = await h.run_entry(
        monkeypatch, entry, h.answer, settings=SETTINGS, valves=valves, results=results,
        parent_metadata={**h.ENTRY_METADATA, "chat_id": "chat-1"}, extra_models={"child": h.child_model()},
        entry_kwargs={"__chat_id__": "chat-1"},
    )
    return set().union(*(body["tools"] for body in sent)), json.loads(results[-1])


@pytest.mark.parametrize("entry", h.ENTRIES)
@pytest.mark.parametrize("valve", sorted(VALVES))
async def test_a_valve_removes_exactly_the_builtin_tools_core_ships_under_it(monkeypatch, entry, valve):
    shipped = {name for name in VALVES[valve] if hasattr(builtin, name)}
    default, on, off = [await child_run(monkeypatch, entry, valves) for valves in (None, {valve: True}, {valve: False})]

    assert "get_current_timestamp" in off[0]
    assert shipped <= on[0]
    assert on[0] - off[0] == shipped and not off[0] - on[0]
    module = importlib.import_module("sub_agent" if entry == "parallel_sub_agents" else entry).__name__
    assert default[0] == (off[0] if module in OFF_BY_DEFAULT.get(valve, ()) else on[0])
    assert default[1] == on[1] == off[1]


@pytest.mark.parametrize("entry", h.ENTRIES)
@pytest.mark.parametrize("valve", sorted(CORE_GATES))
@pytest.mark.parametrize("withheld", [None, "setting", "model", "permission"])
async def test_a_valve_on_never_offers_tools_core_withheld(monkeypatch, entry, valve, withheld):
    from open_webui import env

    monkeypatch.setattr(env, "BYPASS_MODEL_ACCESS_CONTROL", True)
    category, shipped = CORE_GATES[valve], {name for name in VALVES[valve] if hasattr(builtin, name)}
    sent, _, _ = await h.run_entry(
        monkeypatch, entry, h.answer, role="user", valves={valve: True},
        settings={
            **SETTINGS, f"{category}.enable": withheld != "setting",
            "user.permissions": {"features": {category: withheld != "permission"}},
        },
        parent_metadata={**h.ENTRY_METADATA, "chat_id": "chat-1"}, entry_kwargs={"__chat_id__": "chat-1"},
        extra_models={"child": h.child_model(builtinTools={category: withheld != "model"})},
    )

    assert sent
    assert set().union(*(body["tools"] for body in sent)) & VALVES[valve] == (set() if withheld else shipped)


@pytest.mark.parametrize("valve", sorted(VALVES))
def test_parallel_tools_has_none_of_these_valves(valve):
    assert not hasattr(parallel_tools.Tools().valves, valve)


@pytest.mark.parametrize("name", h.AGENT_MODULES)
async def test_valves_saved_with_enable_task_tools_load_and_save_through_core_without_it(name):
    from open_webui.models.tools import ToolForm, ToolMeta, Tools
    from open_webui.models.users import Users
    from open_webui.routers import tools as tools_router
    from open_webui.utils.plugin import get_tools_cache, load_tool_module_by_id
    from open_webui.utils.tools import get_tool_specs, get_tools

    module = importlib.import_module(name)
    source = Path(module.__file__).read_text()
    defaults = module.Tools.Valves()
    stored = {
        "ENABLE_TASK_TOOLS": not defaults.ENABLE_FOLDER_TASK_TOOLS,
        "ENABLE_TODO_TOOLS": not defaults.ENABLE_TODO_TOOLS,
    }
    user = h.make_user("admin").model_copy(update={"id": "valves-user", "email": "valves@example.com"})
    tool_id, request = f"stored_valves_{name}", h.make_request()
    if not await Users.get_user_by_id(user.id):
        await Users.insert_new_user(user.id, user.name, user.email, role=user.role)
    loaded = (await load_tool_module_by_id(tool_id, content=source))[0]
    await Tools.insert_new_tool(
        user.id, ToolForm(id=tool_id, name=name, content=source, meta=ToolMeta(description=name)), get_tool_specs(loaded)
    )
    await Tools.update_tool_valves_by_id(tool_id, stored)

    assert await get_tools(request, [tool_id], user, {"__user__": user.model_dump()})
    valves = get_tools_cache(request)[tool_id].valves
    assert not hasattr(valves, "ENABLE_TASK_TOOLS")
    assert valves.ENABLE_TODO_TOOLS == stored["ENABLE_TODO_TOOLS"]
    assert valves.ENABLE_FOLDER_TASK_TOOLS == defaults.ENABLE_FOLDER_TASK_TOOLS

    saved = await tools_router.update_tools_valves_by_id(
        request, tool_id, await Tools.get_tool_valves_by_id(tool_id), user=user, db=None
    )
    assert saved == {"ENABLE_TODO_TOOLS": stored["ENABLE_TODO_TOOLS"]}
    assert await Tools.get_tool_valves_by_id(tool_id) == saved
