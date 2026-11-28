"""Open WebUI builtin tool catalogues.

Two related maps used by plugins that expose category-level on/off Valves:

* ``BUILTIN_TOOL_CATEGORIES`` -- category name -> set of tool function names
  shipped under that category by Open WebUI. Source of truth: ``open_webui/
  utils/tools.py:get_builtin_tools()``. Update whenever the core ships a new
  builtin tool.

* ``VALVE_TO_CATEGORY`` -- ``ENABLE_<X>_TOOLS`` Valves field name -> category
  name. Plugins iterate this to decide which categories to disable based on
  their Valves; ``getattr(valves, name, True)`` makes the lookup safe even
  when a plugin's Valves doesn't declare every entry (a missing Valve is
  treated as "enabled").
"""

BUILTIN_TOOL_CATEGORIES: dict[str, set[str]] = {
    "time": {"get_current_timestamp", "calculate_timestamp"},
    "user_input": {"ask_user"},
    "web": {"search_web", "fetch_url"},
    "image": {"generate_image", "edit_image"},
    "video": {"generate_video"},
    "files": {
        "list_chat_files",
        "query_chat_files",
        "grep_chat_files",
        "view_file",
        "display_file",
    },
    "knowledge": {
        "list_knowledge",
        "list_knowledge_bases",
        "search_knowledge_bases",
        "query_knowledge_bases",
        "search_knowledge_files",
        "query_knowledge_files",
        "grep_knowledge_files",
        "kb_exec",
        "view_file",
        "view_knowledge_file",
        "display_file",
    },
    "chat": {"search_chats", "view_chat"},
    "users": {"search_users"},
    "memory": {
        "search_memories",
        "list_memory_paths",
        "read_memory_path",
        "list_memories",
        "update_memory",
        "add_memory",
        "replace_memory_content",
        "delete_memory",
    },
    "notes": {
        "search_notes",
        "view_note",
        "write_note",
        "replace_note_content",
    },
    "channels": {
        "search_channels",
        "search_channel_messages",
        "view_channel_thread",
        "view_channel_message",
    },
    "code_interpreter": {"execute_code"},
    "skills": {"view_skill", "read_skill_file", "grep_skill_files"},
    "skills_write": {"update_skill_files", "create_skill"},
    "tool_creation": {"create_tool"},
    "subagents": {"delegate_task", "timer", "send_message"},
    "tasks": {"create_tasks", "update_task"},
    "automations": {
        "create_automation",
        "update_automation",
        "list_automations",
        "toggle_automation",
        "delete_automation",
    },
    "calendar": {
        "search_calendar_events",
        "create_calendar_event",
        "update_calendar_event",
        "delete_calendar_event",
    },
    "notifications": {"notify"},
}


NESTED_EXCLUDED_BUILTIN_IDS: frozenset[str] = frozenset({"builtin:render_visualization"})


VALVE_TO_CATEGORY: dict[str, str] = {
    "ENABLE_TIME_TOOLS": "time",
    "ENABLE_WEB_TOOLS": "web",
    "ENABLE_IMAGE_TOOLS": "image",
    "ENABLE_VIDEO_TOOLS": "video",
    "ENABLE_FILE_TOOLS": "files",
    "ENABLE_KNOWLEDGE_TOOLS": "knowledge",
    "ENABLE_CHAT_TOOLS": "chat",
    "ENABLE_USERS_TOOLS": "users",
    "ENABLE_MEMORY_TOOLS": "memory",
    "ENABLE_NOTES_TOOLS": "notes",
    "ENABLE_CHANNELS_TOOLS": "channels",
    "ENABLE_CODE_INTERPRETER_TOOLS": "code_interpreter",
    "ENABLE_SKILLS_TOOLS": "skills",
    "ENABLE_SKILLS_WRITE_TOOLS": "skills_write",
    "ENABLE_TOOL_CREATION_TOOLS": "tool_creation",
    "ENABLE_SUBAGENT_TOOLS": "subagents",
    "ENABLE_TASK_TOOLS": "tasks",
    "ENABLE_AUTOMATION_TOOLS": "automations",
    "ENABLE_CALENDAR_TOOLS": "calendar",
    "ENABLE_NOTIFICATION_TOOLS": "notifications",
}
