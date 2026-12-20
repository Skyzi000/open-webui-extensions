"""Canonical tool loader shared by ``parallel_tools`` / ``llm_review`` /
``sub_agent`` / ``multi_model_council``.

These plugins need to assemble the ``tools_dict`` that their spawned
agent loop or batch executor will hand to ``get_updated_tool_function``
— and they all need the same five tool sources merged in the same
priority order:

1. **Regular tools** loaded by ``open_webui.utils.tools.get_tools()``
   (filtering out ``builtin:`` and ``server:mcp:`` IDs first because
   ``get_tools`` silently skips them).
2. **MCP tools** resolved via ``shared.mcp_tools.resolve_mcp_tools``
   for any ``server:mcp:`` IDs the user has selected.
3. **Terminal tools** from ``get_terminal_tools()`` when the user has
   bound a terminal in chat metadata and ``ENABLE_TERMINAL_TOOLS`` is
   on.
4. **Direct tools** from ``metadata.tool_servers`` (OpenAPI servers).
5. **Builtin tools** from ``get_builtin_tools()``, filtered by the
   plugin's per-category Valves (``ENABLE_*_TOOLS``) plus overlap handling
   for the note reader, ``view_file``, and ``display_file``.

Each merge step warns on duplicate names (debug-only) and surfaces
load failures to the user via ``shared.notifications.emit_notification``.

Caller responsibilities (kept outside this helper):

- Parse ``AVAILABLE_TOOL_IDS`` / ``EXCLUDED_TOOL_IDS`` valves into the
  ``tool_id_list`` / ``excluded_tool_ids`` arguments.
- Add the plugin's own tool ID to ``excluded_tool_ids`` when the
  loaded tool set could otherwise invoke the same plugin recursively.
- After the caller is done using the loaded tools, call
  ``shared.mcp_tools.cleanup_mcp_clients`` on the returned
  ``mcp_clients`` mapping so MCP connections don't leak.

Top-level imports are cross-shared only; ``logging`` and the
``open_webui.*`` helpers are imported lazily inside the function so
this module satisfies the inliner's "no mixing external + cross-shared
imports at top level" rule for shared deps.
"""

from owui_ext.shared.async_utils import maybe_await
from owui_ext.shared.builtin_tools import BUILTIN_TOOL_CATEGORIES, NESTED_EXCLUDED_BUILTIN_IDS, VALVE_TO_CATEGORY
from owui_ext.shared.mcp_tools import cleanup_mcp_clients, resolve_mcp_tools
from owui_ext.shared.model_features import bound_knowledge_types, model_knowledge_tools_enabled
from owui_ext.shared.notifications import emit_notification
from owui_ext.shared.tool_execution import (
    MANAGE_NOTE,
    NOTE_READER,
    core_version,
    is_terminal_tool,
    normalize_terminal_tools_result,
)
from owui_ext.shared.tool_servers import (
    build_direct_tools_dict,
    extract_direct_tool_server_prompts,
    normalize_direct_tool_servers,
    resolve_direct_tool_servers_from_request_and_metadata,
    resolve_terminal_id_from_request_and_metadata,
)


def core_finds_machine_connection() -> bool:
    """Whether Core's machine tools find the chat's machine themselves, as 0.13.4+ does for a shared chat's owner pick."""
    try:
        from open_webui.utils.machines import find_machine_connection  # noqa: F401
    except ImportError:
        try:
            from open_webui.utils.terminals import find_terminal_connection  # noqa: F401
        except ImportError:
            return False
    return True


async def build_tools_dict(
    request,
    model,
    metadata,
    user,
    valves,
    extra_params,
    tool_id_list,
    excluded_tool_ids,
    resolved_terminal_id=None,
    resolved_direct_tool_servers=None,
):
    """Assemble a tools_dict from regular, MCP, terminal, direct, and
    builtin sources.

    Returns ``(tools_dict, mcp_clients)``. Caller must call
    ``shared.mcp_tools.cleanup_mcp_clients(mcp_clients)`` once tool
    execution is done so MCP connections don't leak. ``mcp_clients``
    is empty when no ``server:mcp:`` tool IDs are present.

    ``resolved_terminal_id`` / ``resolved_direct_tool_servers`` are
    optional pre-resolved values: when omitted, the helper resolves
    them from ``request.body()`` / ``metadata`` itself. Pre-resolving
    avoids re-reading ``request.body()`` when the caller already did
    so for its own bookkeeping.

    Loads Core's terminal instructions once and omits ``play_animation``,
    which Core withholds from internal requests.
    """
    import hashlib
    import inspect
    import json
    import logging

    log = logging.getLogger("owui_ext.shared.tool_loader")
    debug = bool(getattr(valves, "DEBUG", False))

    from open_webui.utils.tools import get_builtin_tools, get_tools

    from open_webui.utils import tools as core_tools

    get_terminal_tools = getattr(core_tools, "get_terminal_tools", None)
    if hasattr(core_tools, "get_machine_tools"):

        async def get_machine_tools(*, terminal_id, **kwargs):
            return await core_tools.get_machine_tools(machine_id=terminal_id, **kwargs)

        get_terminal_tools = get_machine_tools

    metadata = metadata or {}
    extra_params = extra_params or {}
    model = model or {}
    terminal_context_enabled = (
        bool(getattr(valves, "ENABLE_TERMINAL_TOOLS", True))
        and (model.get("info", {}).get("meta", {}).get("capabilities") or {}).get("terminal", True)
    )
    tools_dict: dict = {}
    extra_metadata = extra_params.get("__metadata__")
    event_emitter = extra_params.get("__event_emitter__")

    if resolved_terminal_id is None:
        terminal_id = await resolve_terminal_id_from_request_and_metadata(
            request=request,
            metadata=metadata,
            debug=debug,
        )
    elif isinstance(resolved_terminal_id, str):
        terminal_id = resolved_terminal_id.strip()
    else:
        terminal_id = ""

    if terminal_id:
        # Core 0.13.5 reads the chat's machine as machine_id; earlier Core as terminal_id.
        metadata.update(machine_id=terminal_id, terminal_id=terminal_id)
        extra_metadata = extra_params.get("__metadata__")
        if isinstance(extra_metadata, dict):
            extra_metadata.update(machine_id=terminal_id, terminal_id=terminal_id)
        else:
            extra_params["__metadata__"] = metadata
            extra_metadata = metadata

    is_terminal_connection = True
    if terminal_id and terminal_context_enabled and not core_finds_machine_connection():
        try:
            from open_webui.utils.tether import get_terminal_connections
        except ImportError:
            # Core before 0.13.1 serves only the admin's terminal connections.
            try:
                from open_webui.models.config import Config
            except ImportError:
                pass
            else:
                terminal_connections = await Config.get("terminal_server.connections", None)
                if terminal_connections is not None:
                    is_terminal_connection = terminal_id in {
                        connection.get("id") for connection in terminal_connections
                    }
        else:
            is_terminal_connection = terminal_id in {
                connection.get("id") for connection in await get_terminal_connections(user)
            }

    if resolved_direct_tool_servers is None:
        direct_tool_servers = await resolve_direct_tool_servers_from_request_and_metadata(
            request=request,
            metadata=metadata,
            debug=debug,
        )
    else:
        direct_tool_servers = normalize_direct_tool_servers(resolved_direct_tool_servers)

    if direct_tool_servers:
        metadata["tool_servers"] = direct_tool_servers
        if isinstance(extra_metadata, dict):
            extra_metadata["tool_servers"] = direct_tool_servers
        else:
            extra_params["__metadata__"] = metadata
            extra_metadata = metadata

    # Fetch file instructions before opening MCP clients so cancellation during
    # this network request cannot strand clients not yet returned to the caller.
    extra_params.pop("__terminal_agents_md__", None)
    if terminal_id and terminal_context_enabled:
        try:
            from open_webui.utils.machines import get_machine_agents_md as get_terminal_agents_md
        except ImportError:
            try:
                from open_webui.utils.terminals import get_terminal_agents_md
            except ImportError:
                get_terminal_agents_md = None
        if get_terminal_agents_md is not None:
            agents_md = await get_terminal_agents_md(request, user, metadata, extra_params)
            if agents_md:
                extra_params["__terminal_agents_md__"] = agents_md

    # Open WebUI's get_tools() silently skips ``server:mcp:`` entries, so
    # split them out and resolve via resolve_mcp_tools().
    regular_tool_ids = [tid for tid in tool_id_list if not tid.startswith("builtin:")]
    if excluded_tool_ids:
        regular_tool_ids = [tid for tid in regular_tool_ids if tid not in excluded_tool_ids]

    mcp_tool_ids = [tid for tid in regular_tool_ids if tid.startswith("server:mcp:")]
    non_mcp_tool_ids = [
        tid for tid in regular_tool_ids if not tid.startswith("server:mcp:")
    ]

    if debug:
        log.info(f"Regular tool IDs: {regular_tool_ids}")
        if mcp_tool_ids:
            log.info(f"MCP tool IDs: {mcp_tool_ids}")
        if non_mcp_tool_ids != regular_tool_ids:
            log.info(f"Non-MCP regular tool IDs: {non_mcp_tool_ids}")

    mcp_clients: dict = {}

    if non_mcp_tool_ids:
        try:
            tools_dict = await get_tools(
                request=request,
                tool_ids=non_mcp_tool_ids,
                user=user,
                extra_params=extra_params,
            )
            if debug:
                log.info(f"Loaded {len(tools_dict)} regular tools")
        except Exception as e:
            log.exception(f"Error loading tools: {e}")
            await emit_notification(
                event_emitter,
                level="warning",
                content=f"Could not load tools: {e}",
            )

    try:
        if mcp_tool_ids:
            try:
                mcp_tools, mcp_clients = await resolve_mcp_tools(
                    request=request,
                    user=user,
                    mcp_tool_ids=mcp_tool_ids,
                    extra_params=extra_params,
                    metadata=metadata,
                    debug=debug,
                )
                if mcp_tools:
                    duplicate_names = set(tools_dict.keys()) & set(mcp_tools.keys())
                    tools_dict.update(mcp_tools)
                    if debug:
                        if duplicate_names:
                            log.warning(
                                "MCP tools overrode existing tool names: "
                                f"{sorted(duplicate_names)}"
                            )
                        log.info(f"Loaded {len(mcp_tools)} MCP tools")
            except Exception as e:
                log.exception(f"Error loading MCP tools: {e}")
                await emit_notification(
                    event_emitter,
                    level="warning",
                    content=f"Could not load MCP tools: {e}",
                )

        if terminal_id and terminal_context_enabled and is_terminal_connection:
            if get_terminal_tools is None:
                if debug:
                    log.info("get_terminal_tools is unavailable in this Open WebUI version")
            else:
                try:
                    # Core 0.14.0 continues a saved chat with a command that outlasts its call, as it does not for internal runs.
                    terminal_tools_result = await get_terminal_tools(
                        request=request,
                        terminal_id=terminal_id,
                        user=user,
                        extra_params={
                            **extra_params,
                            "__metadata__": {
                                **(extra_params.get("__metadata__") or {}),
                                "internal": True,
                            },
                        },
                    )
                    terminal_tools = normalize_terminal_tools_result(
                        terminal_tools_result=terminal_tools_result,
                        extra_params=extra_params,
                    )
                    if terminal_tools:
                        duplicate_names = set(tools_dict.keys()) & set(terminal_tools.keys())
                        tools_dict = {**tools_dict, **terminal_tools}
                        if debug:
                            if duplicate_names:
                                log.warning(
                                    "Terminal tools overrode existing tool names: "
                                    f"{sorted(duplicate_names)}"
                                )
                            log.info(
                                f"Loaded {len(terminal_tools)} terminal tools for terminal_id={terminal_id}"
                            )
                except Exception as e:
                    log.exception(f"Error loading terminal tools: {e}")
                    await emit_notification(
                        event_emitter,
                        level="warning",
                        content=f"Could not load terminal tools: {e}",
                    )
        elif terminal_id and not terminal_context_enabled and debug:
            log.info("Terminal tools disabled by the plugin valve or model capability")

        if direct_tool_servers:
            try:
                direct_tools = build_direct_tools_dict(
                    tool_servers=[
                        server for server in direct_tool_servers
                        if server.get("is_terminal") is not True or terminal_context_enabled
                    ],
                    debug=debug,
                )
                if direct_tools:
                    duplicate_names = set(tools_dict.keys()) & set(direct_tools.keys())
                    tools_dict = {**tools_dict, **direct_tools}
                    direct_tool_server_prompts = extract_direct_tool_server_prompts(direct_tools)
                    if direct_tool_server_prompts:
                        extra_params["__direct_tool_server_system_prompts__"] = direct_tool_server_prompts
                    else:
                        extra_params.pop("__direct_tool_server_system_prompts__", None)
                    if debug:
                        if duplicate_names:
                            log.warning(
                                "Direct tools overrode existing tool names: "
                                f"{sorted(duplicate_names)}"
                            )
                        log.info(f"Loaded {len(direct_tools)} direct tools")
                else:
                    extra_params.pop("__direct_tool_server_system_prompts__", None)
            except Exception as e:
                log.exception(f"Error loading direct tools: {e}")
                extra_params.pop("__direct_tool_server_system_prompts__", None)
                await emit_notification(
                    event_emitter,
                    level="warning",
                    content=f"Could not load direct tools: {e}",
                )
        else:
            extra_params.pop("__direct_tool_server_system_prompts__", None)

        mcp_instructions = [
            f"MCP server {json.dumps(server_id, ensure_ascii=False)} instructions:\n{client.instructions}"
            for server_id, client in mcp_clients.items()
            if getattr(client, "instructions", None)
        ]
        if mcp_instructions:
            extra_params["__direct_tool_server_system_prompts__"] = [
                *extra_params.get("__direct_tool_server_system_prompts__", []),
                *mcp_instructions,
            ]

        extra_params["__nested_builtin_tools_enabled__"] = False
        extra_params["__note_chat_without_tool_search__"] = False
        try:
            features = metadata.get("features", {})

            # Core 0.8.x lists skills without IDs, so __skill_ids__ is empty and callers add view_skill themselves.
            builtin_extra_params = {
                "__user__": extra_params.get("__user__"),
                "__event_emitter__": extra_params.get("__event_emitter__"),
                "__event_call__": extra_params.get("__event_call__"),
                "__metadata__": extra_params.get("__metadata__"),
                "__chat_id__": extra_params.get("__chat_id__"),
                "__message_id__": extra_params.get("__message_id__"),
                "__oauth_token__": extra_params.get("__oauth_token__"),
                "__skill_ids__": extra_params.get("__skill_ids__"),
            }

            builtin_kwargs = {
                "request": request,
                "extra_params": builtin_extra_params,
                "features": features,
                "model": model,
            }
            try:
                supports_note_chat = (
                    "is_note_chat" in inspect.signature(get_builtin_tools).parameters
                )
            except (TypeError, ValueError):
                supports_note_chat = False
            version = core_version()
            is_note_chat = False
            chat_id = metadata.get("chat_id")
            if chat_id and (supports_note_chat or version[:2] == (0, 11)):
                from open_webui.models.chats import Chats
                from open_webui.utils.chat_id import is_saved_chat_id

                read_chat = getattr(Chats, "get_chat_metadata_by_id", Chats.get_chat_by_id)
                chat = await read_chat(chat_id) if is_saved_chat_id(chat_id) else None
                is_note_chat = bool(
                    chat
                    and (chat.meta or {}).get("internal") is True
                    and (chat.meta or {}).get("type") == "note"
                )
            if supports_note_chat:
                builtin_kwargs["is_note_chat"] = is_note_chat

            builtin_capability = (model.get("info", {}).get("meta", {}).get("capabilities") or {}).get(
                "builtin_tools", True
            )
            use_builtin_tools = is_note_chat or (
                (
                    metadata.get("params", {}).get("function_calling") == "native"
                    if version < (0, 10)
                    else bool(metadata.get("session_id"))
                    and metadata.get("params", {}).get("function_calling") != "legacy"
                )
                and builtin_capability
            )
            extra_params["__nested_builtin_tools_enabled__"] = use_builtin_tools
            extra_params["__note_chat_without_tool_search__"] = (
                is_note_chat and not builtin_capability and version >= (0, 14, 1)
            )
            all_builtin_tools = (
                await maybe_await(get_builtin_tools(**builtin_kwargs)) if use_builtin_tools else {}
            )

            disabled_builtin_tools: set = set()
            # Core before 0.12.0 keeps a single browser event callback and no
            # call timeout, so concurrent ask_user prompts can wait forever.
            if version < (0, 12):
                disabled_builtin_tools.update(BUILTIN_TOOL_CATEGORIES["user_input"])
            for valve_field, category in VALVE_TO_CATEGORY.items():
                if not getattr(valves, valve_field, True):
                    disabled_builtin_tools.update(BUILTIN_TOOL_CATEGORIES.get(category, set()))
            if not getattr(valves, "ENABLE_SKILLS_TOOLS", True):
                disabled_builtin_tools.update(BUILTIN_TOOL_CATEGORIES["skills_write"])
            disabled_builtin_tools.add("play_animation")

            knowledge_tools_enabled = bool(getattr(valves, "ENABLE_KNOWLEDGE_TOOLS", True))
            file_tools_enabled = bool(getattr(valves, "ENABLE_FILE_TOOLS", True))
            notes_tools_enabled = bool(getattr(valves, "ENABLE_NOTES_TOOLS", True))
            knowledge_types = bound_knowledge_types(all_builtin_tools)
            keep_note_reader_for_knowledge = (
                (not notes_tools_enabled)
                and knowledge_tools_enabled
                and model_knowledge_tools_enabled(model)
                and "note" in knowledge_types
            )
            knowledge_file_viewers = (
                knowledge_tools_enabled
                and model_knowledge_tools_enabled(model)
                and "kb_exec" not in all_builtin_tools
                and (
                    not knowledge_types.isdisjoint({"file", "collection"})
                    # Core 0.14.0 browses knowledge with view_file; older Core used view_knowledge_file.
                    or (
                        "search_knowledge_bases" in all_builtin_tools
                        and "view_knowledge_file" not in all_builtin_tools
                    )
                )
            )
            keep_view_file = (
                file_tools_enabled and "list_chat_files" in all_builtin_tools
            ) or knowledge_file_viewers

            keep_display_file = (
                file_tools_enabled and "list_chat_files" in all_builtin_tools
            ) or (
                knowledge_tools_enabled
                and (
                    not {"kb_exec", "view_knowledge_file"}.isdisjoint(all_builtin_tools)
                    or knowledge_file_viewers
                )
            )

            # Regular tools take priority over builtin tools with the same name.
            builtin_count = 0
            for name, tool_dict in all_builtin_tools.items():
                if tool_dict.get("tool_id") in NESTED_EXCLUDED_BUILTIN_IDS:
                    continue
                if name in disabled_builtin_tools and not (
                    (name == "view_note" and keep_note_reader_for_knowledge)
                    or (
                        name == MANAGE_NOTE
                        and keep_note_reader_for_knowledge
                        and "view_note" not in all_builtin_tools
                    )
                    or (name == "view_file" and keep_view_file)
                    or (name == "display_file" and keep_display_file)
                ):
                    continue
                if name == MANAGE_NOTE and (
                    name in disabled_builtin_tools or "search_notes" not in all_builtin_tools
                ):
                    tool_dict = {
                        **{key: value for key, value in tool_dict.items() if key != "callable"},
                        NOTE_READER: "valve" if name in disabled_builtin_tools else "core",
                    }
                if name not in tools_dict:
                    tools_dict[name] = tool_dict
                    builtin_count += 1
                elif name == "display_file" and is_terminal_tool(tools_dict[name]):
                    tools_dict[name] = {**tools_dict[name], "file_tool": tool_dict}
                elif debug:
                    log.warning(
                        f"Builtin tool '{name}' skipped: "
                        "regular tool with same name takes priority"
                    )

            if debug:
                log.info(
                    f"Loaded {builtin_count} builtin tools "
                    f"(disabled categories: {[c for v, c in VALVE_TO_CATEGORY.items() if not getattr(valves, v, True)]}). "
                    f"Total tools: {len(tools_dict)}"
                )
        except Exception as e:
            log.exception(f"Error loading builtin tools: {e}")
            await emit_notification(
                event_emitter,
                level="warning",
                content=f"Could not load builtin tools: {e}",
            )

        # Core already checked that the user's shell is available. Do not
        # restore shell tools it withheld when rebuilding a nested tool catalogue.
        parent_tools = metadata.get("tools") or {}
        inherit_user_shell = (
            terminal_context_enabled
            and not metadata.get("automation_id")
            and not metadata.get("internal")
        )

        def is_selected_terminal_tool(tool):
            return isinstance(tool, dict) and bool(terminal_id) and (
                (
                    tool.get("type") == "terminal"
                    and tool.get("tool_id") in (f"machine:{terminal_id}", f"terminal:{terminal_id}")
                )
                or (
                    tool.get("direct")
                    and tool.get("server", {}).get("is_terminal") is True
                    and tool.get("server", {}).get("url") == terminal_id
                )
            )

        for name in ("read_user_terminal", "send_user_terminal_input"):
            tool = tools_dict.get(name)
            if tool and is_terminal_tool(tool):
                parent_tool = parent_tools.get(name)
                if not (
                    inherit_user_shell
                    and is_selected_terminal_tool(tool)
                    and is_selected_terminal_tool(parent_tool)
                ):
                    tools_dict.pop(name)
                elif "description" in (parent_tool.get("spec") or {}):
                    # Core 0.13.0+ adds to the description it offered the parent.
                    tools_dict[name] = {
                        **tool,
                        "spec": {**tool["spec"], "description": parent_tool["spec"]["description"]},
                    }
    except BaseException:
        await cleanup_mcp_clients(mcp_clients)
        raise

    # Providers reject tool names over 64 characters; Core 0.13.5 shortens every one it offers.
    for original in [name for name in tools_dict if len(name) > 64]:
        tool = tools_dict.pop(original)
        if tool.get("direct"):
            tool = {**tool, "original_name": original}
        name = f"{original[:55]}_{hashlib.sha256(original.encode()).hexdigest()[:8]}"
        tools_dict[name] = {**tool, "spec": {**tool["spec"], "name": name}}

    return tools_dict, mcp_clients
