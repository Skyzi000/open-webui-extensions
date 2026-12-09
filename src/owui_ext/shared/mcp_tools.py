"""MCP tool resolution shared by agent-loop and batch tool plugins.

Open WebUI's tool catalogue can include ``server:mcp:<id>`` entries that
``open_webui.utils.tools.get_tools()`` silently skips, so callers that
want MCP support have to resolve these IDs themselves: look up the
server connection, run access control, build auth headers, connect an
``MCPClient``, list its tool specs, and wrap them in callables that are
compatible with the shared tool execution path. ``cleanup_mcp_clients``
is the matching teardown that disconnects each client when the caller is
done using those tools.

This module is its own shared dep (rather than living next to the
direct-tool-server helpers in ``shared.tool_servers``) on purpose:
Some plugins import from ``shared.tool_servers`` without needing MCP,
and the inliner has no tree-shaking. If the MCP code lived in
``tool_servers``, every plugin that imports any direct-tool helper would
include the MCP block in its bundle as unused code.

The module also can't import from sibling shared modules
(``shared.notifications`` / ``shared.async_utils``) because the inliner
forbids a shared dep from mixing external imports (``asyncio``,
``open_webui.*``, etc.) with cross-shared imports. The notification
emission and ``maybe_await`` helpers it needs are inlined privately
below.
"""

import asyncio
import hashlib
import logging
import re
from typing import Any, Callable, Optional

from fastapi import Request

_mcp_tools_log = logging.getLogger("owui_ext.shared.mcp_tools")


async def _mcp_maybe_await(value: Any) -> Any:
    if hasattr(value, "__await__"):
        return await value
    return value


async def _emit_warning_notification(
    event_emitter: Optional[Callable], content: str
) -> None:
    if not callable(event_emitter):
        return
    if not isinstance(content, str) or not content.strip():
        return
    try:
        await event_emitter(
            {
                "type": "notification",
                "data": {"type": "warning", "content": content.strip()},
            }
        )
    except Exception as exc:
        _mcp_tools_log.debug(f"Error emitting MCP warning notification: {exc}")


async def _build_mcp_headers_with_core(
    *,
    connection: dict,
    request: Request,
    user: Any,
    server_id: str,
    metadata: dict,
    extra_params: dict,
) -> Optional[dict[str, Any]]:
    try:
        from open_webui.utils.tools import build_tool_server_headers
    except ImportError:
        return None

    headers, _cookies = await build_tool_server_headers(
        connection,
        request,
        user,
        server_id=server_id,
        metadata=metadata,
        extra_params=extra_params,
    )
    if not isinstance(headers, dict):
        # Only a missing helper is a legacy Open WebUI compatibility case.
        # Once the core helper exists, exceptions or contract violations point
        # to a v0.9.6+ auth/header bug that should fail visibly instead of
        # being masked by the older hand-built header path.
        raise TypeError(
            "open_webui.utils.tools.build_tool_server_headers() returned "
            f"non-dict headers: {type(headers).__name__}"
        )
    return dict(headers)


async def _build_mcp_headers_legacy(
    *,
    connection: dict,
    request: Request,
    user: Any,
    server_id: str,
    metadata: dict,
    extra_params: dict,
) -> dict[str, Any]:
    from open_webui.utils.headers import include_user_info_headers
    from open_webui.env import ENABLE_FORWARD_USER_INFO_HEADERS

    try:
        from open_webui.env import (
            FORWARD_SESSION_INFO_HEADER_CHAT_ID,
            FORWARD_SESSION_INFO_HEADER_MESSAGE_ID,
        )
    except ImportError:
        FORWARD_SESSION_INFO_HEADER_CHAT_ID = None
        FORWARD_SESSION_INFO_HEADER_MESSAGE_ID = None

    auth_type = connection.get("auth_type", "")
    headers: dict[str, Any] = {}
    if auth_type == "bearer":
        headers["Authorization"] = f'Bearer {connection.get("key", "")}'
    elif auth_type == "none":
        pass
    elif auth_type == "session":
        token = getattr(getattr(request.state, "token", None), "credentials", "")
        headers["Authorization"] = f"Bearer {token}"
    elif auth_type == "system_oauth":
        oauth_token = extra_params.get("__oauth_token__", None)
        if oauth_token:
            headers["Authorization"] = f'Bearer {oauth_token.get("access_token", "")}'
    elif auth_type in ("oauth_2.1", "oauth_2.1_static"):
        # Open WebUI core (utils/middleware.py) looks up OAuth tokens under
        # the colon-trailing segment of ``server_id`` so that ``host:port``
        # style ids resolve to the key the UI stored. Mirror that for the
        # lookup only -- keep the full ``server_id`` for the ``mcp_clients``
        # cache key, otherwise two servers sharing a trailing segment would
        # collide and the earlier client would be overwritten without cleanup.
        try:
            splits = server_id.split(":")
            oauth_lookup_id = splits[-1] if len(splits) > 1 else server_id

            oauth_token = await request.app.state.oauth_client_manager.get_oauth_token(
                user.id, f"mcp:{oauth_lookup_id}"
            )

            if oauth_token:
                headers["Authorization"] = f'Bearer {oauth_token.get("access_token", "")}'
        except Exception as e:
            _mcp_tools_log.error(
                f"Error getting OAuth token for MCP server {server_id}: {e}"
            )

    connection_headers = connection.get("headers", None)
    if connection_headers and isinstance(connection_headers, dict):
        headers.update(connection_headers)

    if ENABLE_FORWARD_USER_INFO_HEADERS and user:
        headers = include_user_info_headers(headers, user)
        if FORWARD_SESSION_INFO_HEADER_CHAT_ID and metadata.get("chat_id"):
            headers[FORWARD_SESSION_INFO_HEADER_CHAT_ID] = metadata["chat_id"]
        if FORWARD_SESSION_INFO_HEADER_MESSAGE_ID and metadata.get("message_id"):
            headers[FORWARD_SESSION_INFO_HEADER_MESSAGE_ID] = metadata["message_id"]

    return headers


async def _get_tool_server_connections(request: Request) -> list[dict]:
    try:
        from open_webui.models.config import Config
    except ImportError:
        Config = None

    if Config is not None:
        try:
            connections = await Config.get("tool_server.connections", None)
            if connections is not None:
                return connections if isinstance(connections, list) else []
        except Exception as exc:
            _mcp_tools_log.debug(
                f"Could not read tool_server.connections from Config: {exc}"
            )

    legacy_connections = (
        getattr(getattr(request.app.state, "config", None), "TOOL_SERVER_CONNECTIONS", [])
        or []
    )
    return legacy_connections if isinstance(legacy_connections, list) else []


async def resolve_mcp_tools(
    request: Request,
    user: Any,
    mcp_tool_ids: list[str],
    extra_params: dict,
    metadata: dict,
    debug: bool,
) -> tuple[dict, dict]:
    """Resolve MCP ``server:mcp:`` tool IDs into tool callables and live clients.

    Returns ``(mcp_tools_dict, mcp_clients)``. ``mcp_tools_dict`` maps
    prefixed tool names to ``{"spec", "callable", "type": "mcp", "client", "direct"}``
    entries compatible with the shared tool execution path.
    ``mcp_clients`` maps server IDs to the live ``MCPClient`` instances
    so the caller can ``cleanup_mcp_clients`` them when tool execution
    is complete.
    """
    from open_webui.utils.mcp.client import MCPClient

    from open_webui.utils.misc import is_string_allowed

    try:
        from open_webui.utils.access_control import has_connection_access
    except ImportError:
        from open_webui.utils.tools import (
            has_tool_server_access as has_connection_access,
        )

    try:
        from open_webui.utils.tools import connect_mcp_server
    except ImportError:
        connect_mcp_server = None

    event_emitter = (extra_params or {}).get("__event_emitter__")

    async def emit_warning(description: str) -> None:
        await _emit_warning_notification(event_emitter, description)

    metadata = metadata or {}
    extra_params = extra_params or {}
    mcp_tools_dict: dict[str, dict] = {}
    mcp_clients: dict[str, Any] = {}
    server_connections = (
        [] if connect_mcp_server else await _get_tool_server_connections(request)
    )

    ordered_server_ids: list[str] = []
    seen_server_ids: set[str] = set()
    for tool_id in mcp_tool_ids:
        if not isinstance(tool_id, str) or not tool_id.startswith("server:mcp:"):
            continue
        server_id = tool_id[len("server:mcp:") :].strip()
        if not server_id:
            continue
        if server_id not in seen_server_ids:
            seen_server_ids.add(server_id)
            ordered_server_ids.append(server_id)

    async def connect_server(server_id):
        try:
            connected = await connect_mcp_server(
                request,
                server_id,
                user,
                {**extra_params, "__metadata__": metadata},
            )
            if connected is not None:
                mcp_clients[server_id] = connected[0]
            return connected
        except Exception as exc:
            return exc

    try:
        results = {}
        # Older Core clients must close AnyIO scopes in the task that opened them.
        if connect_mcp_server is not None and hasattr(MCPClient, "run_session"):
            tasks = [asyncio.create_task(connect_server(server_id)) for server_id in ordered_server_ids]
            try:
                results = dict(zip(ordered_server_ids, await asyncio.gather(*tasks)))
            except BaseException:
                for task in tasks:
                    if not task.cancelling():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            mcp_clients = {
                server_id: mcp_clients[server_id]
                for server_id in ordered_server_ids
                if server_id in mcp_clients
            }

        for server_id in ordered_server_ids:
            client = None
            try:
                function_name_filter_list = None
                if connect_mcp_server is not None:
                    connected = (
                        results[server_id] if results else await connect_server(server_id)
                    )
                    if isinstance(connected, Exception):
                        raise connected
                    if connected is None:
                        await emit_warning(f"MCP server '{server_id}' is not available")
                        continue
                    client, tool_specs = connected
                else:
                    mcp_server_connection = next(
                        (
                            server_connection
                            for server_connection in server_connections
                            if server_connection.get("type", "") == "mcp"
                            and server_connection.get("info", {}).get("id") == server_id
                        ),
                        None,
                    )

                    if not mcp_server_connection:
                        _mcp_tools_log.warning(f"MCP server with id {server_id} not found")
                        await emit_warning(f"MCP server '{server_id}' was not found")
                        continue

                    if not mcp_server_connection.get("config", {}).get("enable", True):
                        if debug:
                            _mcp_tools_log.info(
                                f"MCP server {server_id} is disabled; skipping"
                            )
                        await emit_warning(f"MCP server '{server_id}' is disabled")
                        continue

                    has_access = await _mcp_maybe_await(
                        has_connection_access(user, mcp_server_connection)
                    )

                    if not has_access:
                        _mcp_tools_log.warning(
                            f"Access denied to MCP server {server_id} for user {user.id}"
                        )
                        await emit_warning(f"Access denied to MCP server '{server_id}'")
                        continue

                    headers = await _build_mcp_headers_with_core(
                        connection=mcp_server_connection,
                        request=request,
                        user=user,
                        server_id=server_id,
                        metadata=metadata,
                        extra_params=extra_params,
                    )
                    if headers is None:
                        headers = await _build_mcp_headers_legacy(
                            connection=mcp_server_connection,
                            request=request,
                            user=user,
                            server_id=server_id,
                            metadata=metadata,
                            extra_params=extra_params,
                        )

                    function_name_filter_list = mcp_server_connection.get("config", {}).get(
                        "function_name_filter_list", ""
                    )
                    if isinstance(function_name_filter_list, str):
                        function_name_filter_list = [
                            item.strip()
                            for item in function_name_filter_list.split(",")
                            if item.strip()
                        ]

                    client = MCPClient()
                    # Own the client before connect/listing can be cancelled.
                    mcp_clients[server_id] = client

                    await client.connect(
                        url=mcp_server_connection.get("url", ""),
                        headers=headers if headers else None,
                    )

                    tool_specs = await client.list_tool_specs() or []

                client_lock = asyncio.Lock()

                def make_tool_function(
                    mcp_client: Any,
                    function_name: str,
                    lock: asyncio.Lock,
                ) -> Callable[..., Any]:
                    async def tool_function(**kwargs):
                        async with lock:
                            return await mcp_client.call_tool(
                                function_name,
                                function_args=kwargs,
                            )

                    return tool_function

                loaded_tool_count = 0
                for tool_spec in tool_specs:
                    if not isinstance(tool_spec, dict):
                        continue

                    tool_name = tool_spec.get("name")
                    if not isinstance(tool_name, str) or not tool_name:
                        continue

                    if function_name_filter_list and not is_string_allowed(
                        tool_name, function_name_filter_list
                    ):
                        continue

                    prefixed_name = re.sub(r"[^a-zA-Z0-9_-]", "_", f"{server_id}_{tool_name}")
                    # Providers reject tool names over 64 characters.
                    if len(prefixed_name) > 64:
                        prefixed_name = (
                            f"{prefixed_name[:55]}_"
                            f"{hashlib.sha256(prefixed_name.encode()).hexdigest()[:8]}"
                        )
                    mcp_tools_dict[prefixed_name] = {
                        "spec": {
                            **tool_spec,
                            "name": prefixed_name,
                        },
                        "callable": make_tool_function(client, tool_name, client_lock),
                        "tool_id": f"server:mcp:{server_id}",
                        "type": "mcp",
                        "client": client,
                        "direct": False,
                    }
                    loaded_tool_count += 1

                if debug:
                    _mcp_tools_log.info(
                        f"Loaded {loaded_tool_count} MCP tools from server {server_id}"
                    )
            except Exception as e:
                _mcp_tools_log.warning(
                    f"Failed to load MCP tools from {server_id}: {e}"
                )
                if client is not None:
                    mcp_clients.pop(server_id, None)
                    await cleanup_mcp_clients({server_id: client})
                await emit_warning(f"Could not load MCP tools from '{server_id}': {e}")
    except BaseException:
        await cleanup_mcp_clients(mcp_clients)
        raise

    return mcp_tools_dict, mcp_clients


async def cleanup_mcp_clients(mcp_clients: dict | None = None, *more_clients: dict) -> None:
    """Close client groups in reverse acquisition order.

    Legacy callers must close clients in the task that opened them.
    Preserve the response on internal cleanup errors, but re-raise genuine
    task cancellation after attempting the remaining clients.
    """
    cancelled = None
    for clients in reversed((mcp_clients, *more_clients)):
        for client in reversed(list((clients or {}).values())):
            try:
                await client.disconnect()
            except asyncio.CancelledError as exc:
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    cancelled = exc
                else:
                    _mcp_tools_log.debug(f"Internal MCP cleanup cancellation: {exc}")
            except BaseException as exc:
                _mcp_tools_log.debug(f"Error cleaning up MCP client: {exc}")
    if cancelled is not None:
        raise cancelled
