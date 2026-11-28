"""Open WebUI module stubs scoped to tests/tools/ only.

Importing ``open_webui.utils.tools`` or ``open_webui.utils.middleware``
triggers a deep import chain (builtin -> retrieval -> torch/scipy) that
segfaults in the test environment.  This fixture installs thin stubs via
monkeypatch so they are automatically cleaned up after each test, and the
rest of the suite can still import the real modules.
"""

import importlib
import json
import sys
import types

import pytest


def _build_module(name: str, **attrs):
    """Create a minimal module object populated with known attributes."""
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _build_package(name: str):
    """Create a minimal package-like module for parent package imports."""
    package = types.ModuleType(name)
    package.__path__ = []
    return package


@pytest.fixture(autouse=True)
def install_open_webui_tool_stubs(monkeypatch):
    """Install child-module stubs needed by tool tests only."""
    open_webui = importlib.import_module("open_webui")
    utils_package = _build_package("open_webui.utils")
    models_package = _build_package("open_webui.models")
    monkeypatch.setitem(sys.modules, "open_webui.utils", utils_package)
    monkeypatch.setitem(sys.modules, "open_webui.models", models_package)
    monkeypatch.setattr(open_webui, "utils", utils_package, raising=False)
    monkeypatch.setattr(open_webui, "models", models_package, raising=False)

    async def _noop_get_tools(request, tool_ids, user, extra_params):
        return {}

    tools_module = _build_module(
        "open_webui.utils.tools",
        get_updated_tool_function=lambda function, extra_params: function,
        get_tools=_noop_get_tools,
        get_builtin_tools=lambda request, extra_params, **kw: {},
        has_tool_server_access=lambda user, connection, user_group_ids=None: True,
        get_terminal_tools=None,
    )
    monkeypatch.setitem(sys.modules, "open_webui.utils.tools", tools_module)
    monkeypatch.setattr(utils_package, "tools", tools_module, raising=False)
    # Real modules another test imported would otherwise switch these tests to the paths of newer Core.
    for newer_core_module in ("tool_calling", "tool_permissions", "tether", "terminals", "machines"):
        monkeypatch.setitem(sys.modules, f"open_webui.utils.{newer_core_module}", None)

    # Unit tests in tests/tools/ should not depend on a real Open WebUI DB or
    # access-control configuration. Real helper-path compatibility is checked by
    # tests/test_open_webui_imports.py.
    access_control_module = _build_module(
        "open_webui.utils.access_control",
        has_connection_access=lambda user, connection, user_group_ids=None: True,
    )
    monkeypatch.setitem(sys.modules, "open_webui.utils.access_control", access_control_module)
    monkeypatch.setattr(utils_package, "access_control", access_control_module, raising=False)
    models_utils_module = _build_module("open_webui.utils.models", check_model_access=lambda user, model: None)
    monkeypatch.setitem(sys.modules, "open_webui.utils.models", models_utils_module)
    monkeypatch.setattr(utils_package, "models", models_utils_module, raising=False)

    async def _process_tool_result(
        request,
        tool_function_name,
        tool_result,
        tool_type,
        direct_tool=False,
        metadata=None,
        user=None,
    ):
        if isinstance(tool_result, tuple):
            tool_result = tool_result[0] if tool_result else ""
        elif direct_tool and isinstance(tool_result, list) and len(tool_result) == 2:
            tool_result = tool_result[0]

        if isinstance(tool_result, (dict, list)):
            tool_result = json.dumps(tool_result, indent=2, ensure_ascii=False)
        elif tool_result is not None and not isinstance(tool_result, str):
            tool_result = str(tool_result)

        return tool_result, [], []

    def _build_terminal_file_tool_result(
        tool_function_name,
        tool_function_params,
        tool_result,
        tool,
        metadata,
    ):
        if isinstance(tool_result, (list, tuple)) and tool_result:
            tool_result = tool_result[0]
        if tool_function_name != "display_file" or not isinstance(tool_result, dict):
            return None
        terminal_id = (tool or {}).get("tool_id", "").removeprefix("terminal:")
        path = tool_result.get("path") or tool_function_params.get("path")
        if not terminal_id or not path:
            return None
        return {
            **tool_result,
            "type": "file",
            "source": "open_terminal",
            **({"displayed": True} if tool_function_params.get("inline") is True else {}),
            "terminal_selector": terminal_id,
            "terminal_id": terminal_id,
            "session_id": (metadata or {}).get("chat_id"),
            "path": path,
        }

    middleware_module = _build_module(
        "open_webui.utils.middleware",
        process_tool_result=_process_tool_result,
        build_terminal_file_tool_result=_build_terminal_file_tool_result,
        get_citation_source_from_tool_result=lambda *a, **kw: [],
        get_file_url_from_base64=None,
    )
    monkeypatch.setitem(sys.modules, "open_webui.utils.middleware", middleware_module)
    monkeypatch.setattr(utils_package, "middleware", middleware_module, raising=False)

    files_module = _build_module(
        "open_webui.utils.files",
        get_file_url_from_base64=None,
    )
    monkeypatch.setitem(sys.modules, "open_webui.utils.files", files_module)
    monkeypatch.setattr(utils_package, "files", files_module, raising=False)

    class _UserModel:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    users_module = _build_module(
        "open_webui.models.users",
        UserModel=_UserModel,
    )
    monkeypatch.setitem(sys.modules, "open_webui.models.users", users_module)
    monkeypatch.setattr(models_package, "users", users_module, raising=False)

    functions_module = _build_module("open_webui.models.functions")
    monkeypatch.setitem(sys.modules, "open_webui.models.functions", functions_module)
    monkeypatch.setattr(models_package, "functions", functions_module, raising=False)

    class _Models:
        @staticmethod
        async def get_model_by_id(_model_id):
            return None

    models_db_module = _build_module(
        "open_webui.models.models",
        Models=_Models,
    )
    monkeypatch.setitem(sys.modules, "open_webui.models.models", models_db_module)
    monkeypatch.setattr(models_package, "models", models_db_module, raising=False)

    class _Config:
        @staticmethod
        async def get(key, default=None):
            return default

    config_module = _build_module("open_webui.models.config", Config=_Config)
    monkeypatch.setitem(sys.modules, "open_webui.models.config", config_module)
    monkeypatch.setattr(models_package, "config", config_module, raising=False)

    filter_module = _build_module("open_webui.utils.filter")
    monkeypatch.setitem(sys.modules, "open_webui.utils.filter", filter_module)
    monkeypatch.setattr(utils_package, "filter", filter_module, raising=False)
