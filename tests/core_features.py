"""What the running Core has, and the names it gives a chat's machine and the browser's connections."""

import contextlib
import importlib
import importlib.util
import inspect
import json
import re
import sys

import pytest


def make_user(role="user"):
    from open_webui.models.users import UserModel

    profile = UserModel.model_fields.get("profile_image_url")
    return UserModel(
        id="loop-user", email="loop@example.com", name="Loop User", role=role,
        last_active_at=0, updated_at=0, created_at=0,
        **({"profile_image_url": "/user.png"} if profile is not None and profile.is_required() else {}),
    )


@contextlib.asynccontextmanager
async def saved_user(role="admin"):
    """``make_user(role)`` in Core's users table for the block, as Core 0.14.1+ reads a machine's user from there."""
    from open_webui.models.users import Users

    user = make_user(role)
    existing = await Users.get_user_by_id(user.id)
    assert existing is None or existing.role == role
    if existing is None:
        await Users.insert_new_user(user.id, user.name, user.email, role=role)
    try:
        yield user
    finally:
        if existing is None:
            await Users.delete_user_by_id(user.id)


def _optional_module(name):
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _module_exists(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


machines = _optional_module("open_webui.utils.machines")
MACHINE = "machine" if machines is not None else "terminal"
if machines is None:
    machines = _optional_module("open_webui.utils.terminals")
ID_KEY = f"{MACHINE}_id"
ID_PREFIX = f"{MACHINE}:"
CONNECTIONS_SETTING = "machines.connections" if MACHINE == "machine" else "terminal_server.connections"

_tether = _optional_module("open_webui.utils.tether")
_HELPERS = {"tools": "get_{}_tools", "connections": "get_{}_connections", "json": "get_{}_json",
            "agents_md": "get_{}_agents_md", "skill": "get_{}_skill"}

_middleware = _optional_module("open_webui.utils.middleware")
_process_chat_payload = getattr(_middleware, "process_chat_payload", None)
_process_tool_result = getattr(_middleware, "process_tool_result", None)
_get_reasoning_format = getattr(_middleware, "get_reasoning_format", None)
_builtin = _optional_module("open_webui.tools.builtin")
CORE_RUNS_DIRECT_TOOLS = callable(_process_tool_result) and "direct_tool" in inspect.signature(_process_tool_result).parameters
_core_version = tuple(map(int, re.findall(r"\d+", importlib.import_module("open_webui.env").VERSION)[:3]))
_core_minor = _core_version[:2]
CORE_GIVES_EACH_REPLY_ITS_MODEL_ID = _core_version >= (0, 13, 4)
CORE_KEEPS_CHANNEL_PROMPTS_FROM_SUB_AGENTS = _core_version >= (0, 14, 3)
needs_builtin_session_gate = pytest.mark.skipif(
    _core_minor < (0, 10), reason="Core before 0.10.0 does not gate builtin tools on session_id"
)
needs_builtin_native_gate = pytest.mark.skipif(
    _core_minor >= (0, 10), reason="Core 0.10.0+ does not require an explicit native mode for builtin tools"
)
needs_builtin_note_gate = pytest.mark.skipif(
    _core_minor < (0, 11), reason="Core before 0.11.0 has no builtin tool exception for note chats"
)
_execute_tool_call = getattr(_middleware, "execute_tool_call", None)
CORE_STOPS_AT_AN_OFFLINE_TETHER = callable(_execute_tool_call) and "tether_unavailable" in inspect.getsource(_execute_tool_call)
_get_builtin_tools = getattr(_optional_module("open_webui.utils.tools"), "get_builtin_tools", None)
CORE_GIVES_NOTE_CHATS_ONLY_NOTE_TOOLS = callable(_get_builtin_tools) and (
    "is_note_chat and not get_model_capability('builtin_tools')" in inspect.getsource(_get_builtin_tools)
)


def _core_sends_a_models_custom_tools():
    merge = getattr(_optional_module("open_webui.utils.misc"), "merge_model_params", None)
    apply = getattr(_optional_module("open_webui.utils.payload"), "apply_params_to_form_data", None)
    if not callable(merge) or not callable(apply):
        return False
    tools = [{"type": "web_search"}]
    return apply({}, {}, merge({}, {"custom_params": {"tools": json.dumps(tools)}})).get("tools") == tools


CORE_SENDS_A_MODELS_CUSTOM_TOOLS = _core_sends_a_models_custom_tools()


def _core_unwraps_a_nested_call_tool():
    tool_search = _optional_module("open_webui.utils.tool_search")
    if not hasattr(tool_search, "resolve_tool_call"):
        return False
    name = tool_search.CALL_TOOL_NAME
    inner = json.dumps({"tool_name": "lookup", "params": "{}"})
    call = {"function": {"name": name, "arguments": json.dumps({"tool_name": name, "params": inner})}}
    return tool_search.resolve_tool_call(call, {name: {"tool_id": f"builtin:{name}"}, "lookup": {}}) is None


needs_nested_call_tool = pytest.mark.skipif(
    not _core_unwraps_a_nested_call_tool(), reason="Core before 0.14.1 rejects a call_tool wrapped in another"
)
needs_machines = pytest.mark.skipif(MACHINE != "machine", reason="Core before 0.13.5 has no machine_id")
needs_direct_connections = pytest.mark.skipif(
    not CORE_RUNS_DIRECT_TOOLS, reason="Core 0.13.4+ replaced the browser's Direct connections with Tether"
)
needs_no_direct_connections = pytest.mark.skipif(
    CORE_RUNS_DIRECT_TOOLS, reason="Core before 0.13.4 still runs the browser's Direct connections"
)
needs_arena_models = pytest.mark.skipif(
    not callable(_process_chat_payload) or "'arena'" not in inspect.getsource(_process_chat_payload),
    reason="Core 0.13.5 replaced arena models with router models",
)
_get_all_models = getattr(_optional_module("open_webui.utils.models"), "get_all_models", None)
needs_legacy_arena_access = pytest.mark.skipif(
    not callable(_get_all_models) or "arena_models" not in inspect.getsource(_get_all_models),
    reason="Core 0.13.5 replaced Arena access with Router access",
)
CORE_PRE_RESOLVES_ARENA = callable(_process_chat_payload) and "arena_model_ids" in inspect.getsource(_process_chat_payload)
needs_router_models = pytest.mark.skipif(
    not _module_exists("open_webui.utils.router_models"), reason="Core before 0.13.5 has no router models"
)
needs_routing_before_the_payload = pytest.mark.skipif(
    not hasattr(_middleware, "route_chat_model"),
    reason="Core before 0.14.1 routes a router model while preparing the payload and leaves the router in metadata",
)
needs_tether_device = pytest.mark.skipif(
    not hasattr(_tether, "Connection"), reason="Core before 0.13.4 holds a Tether device's socket in another form",
)
needs_tether_without_device_sockets = pytest.mark.skipif(
    _tether is None or hasattr(_tether, "Connection"),
    reason="Only Core 0.13.1 to 0.13.3 has personal terminals but no device socket a test can hold",
)
needs_tether_models = pytest.mark.skipif(
    not hasattr(_optional_module("open_webui.routers.openai"), "get_tether_model"),
    reason="Core before 0.13.4 lists no Tether models",
)
needs_send_message = pytest.mark.skipif(not hasattr(_builtin, "send_message"), reason="Core before 0.13.5 has no send_message")
needs_video_tools = pytest.mark.skipif(not hasattr(_builtin, "generate_video"), reason="Core before 0.13.4 has no generate_video")
needs_users_tools = pytest.mark.skipif(not hasattr(_builtin, "search_users"), reason="Core before 0.13.4 has no search_users")
needs_visualizations = pytest.mark.skipif(
    not hasattr(_builtin, "render_visualization"), reason="Core before 0.13.4 has no render_visualization"
)
needs_last_tool_result = pytest.mark.skipif(
    not hasattr(_optional_module("open_webui.utils.misc"), "get_last_tool_result"),
    reason="Core before 0.13.4 has no get_last_tool_result",
)
needs_reasoning_field = pytest.mark.skipif(
    not callable(_get_reasoning_format) or _get_reasoning_format({"provider": "vllm"}) != "reasoning",
    reason="Core before 0.13.5 replays no reasoning field",
)


def helper(kind: str) -> str:
    """The running Core's name of its machine helper of *kind*: ``helper("json")`` is ``get_machine_json`` on 0.13.5."""
    return _HELPERS[kind].format(MACHINE)


def patch_core_machines(monkeypatch, **replacements):
    """Stand in for Core's machine helpers (*tools*, *connections*, *json*, *agents_md*, *skill*) under the running Core's names."""
    for kind, replacement in replacements.items():
        name = helper(kind)
        if kind == "tools":
            module = sys.modules.get("open_webui.utils.tools") or _optional_module("open_webui.utils.tools")
        else:
            module = _tether if kind == "connections" else machines
        if module is None or (kind != "tools" and not hasattr(module, name)):
            pytest.skip(f"Core has no {name} helper")
        # The tests/tools stub of open_webui.utils.tools starts without the name Core 0.13.5 uses.
        monkeypatch.setattr(module, name, replacement, raising=kind != "tools" or hasattr(module, name))
        middleware = sys.modules.get("open_webui.utils.middleware")
        if kind == "tools" and hasattr(middleware, name):
            monkeypatch.setattr(middleware, name, replacement)
    if set(replacements) - {"tools", "connections"}:
        monkeypatch.setitem(sys.modules, machines.__name__, machines)
