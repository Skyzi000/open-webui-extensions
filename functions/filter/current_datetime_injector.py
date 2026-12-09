"""
title: Current DateTime Injector
author: Skyzi000
author_url: https://github.com/Skyzi000/open-webui-extensions
description: Appends the current date/time to the user's latest message instead of using a built-in system prompt variable such as {{CURRENT_DATETIME}}, which changes the system prompt on every request. The aim is to avoid breaking prompt caching. A system role is available in Valves.
version: 1.1.1
license: MIT
"""

import re
from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

try:
    from open_webui.utils.misc import is_user_text_part  # type: ignore
except Exception:  # pragma: no cover - Open WebUI before 0.14.0, or outside Open WebUI
    # Open WebUI 0.14.0 added this match for the attached-files block add_file_context puts before the user's text
    FILE_CONTEXT_RE = re.compile(r"^<attached_files>\n.*?\n</attached_files>\n\n", re.DOTALL)

    def is_user_text_part(item: object) -> bool:
        return (
            isinstance(item, dict) and item.get("type") == "text" and not FILE_CONTEXT_RE.fullmatch(item.get("text") or "")
        )


try:
    from open_webui.utils.misc import get_content_from_message  # type: ignore
    from open_webui.utils.skills import SKILLS_CREATE_RE  # type: ignore
except Exception:  # pragma: no cover - Open WebUI before 0.11.4, which has no /skills:create command, or outside Open WebUI
    get_content_from_message = SKILLS_CREATE_RE = None


def is_skills_create_command(message: dict) -> bool:
    """Decided on the text Open WebUI itself reads: it sees through the attached-files block from 0.14.0 on, so an older Open WebUI sends the message on."""
    if get_content_from_message is None:
        return False
    content = get_content_from_message(message)
    return isinstance(content, str) and bool(SKILLS_CREATE_RE.match(content.strip()))


def with_appended_text(message: dict, addition: str) -> dict:
    """Copy of the message with addition appended to the text Open WebUI reads as the prompt, after any attached-files block."""
    content = message.get("content")
    if not isinstance(content, list):
        return {**message, "content": f"{content}\n\n{addition}" if content else addition}
    index = next((i for i, part in enumerate(content) if is_user_text_part(part)), None)
    if index is None:
        return {**message, "content": [*content, {"type": "text", "text": addition}]}
    text = content[index].get("text")
    part = {**content[index], "text": f"{text}\n\n{addition}" if text else addition}
    return {**message, "content": [*content[:index], part, *content[index + 1 :]]}


class Filter:
    class Valves(BaseModel):
        priority: int = Field(
            default=50,
            description="Priority level for the filter operations. Higher values run later.",
        )
        message_role: Literal["user", "system", "system_after"] = Field(
            default="user",
            description="Role and position of the injected message. 'user' appends it to the text of the latest user message, wrapped in <SYSTEM_CONTEXT> tags; nothing is injected when that message is a /skills:create command. 'system' inserts it as a system message just before the latest user message. 'system_after' inserts that system message right after the latest user message instead; standard Open WebUI then adds RAG context as a separate user message instead of adding it to the user's message, unless RETRIEVAL_SYSTEM_CONTEXT is enabled. Open WebUI merges all system messages into one at the start of the conversation.",
        )
        pass

    class UserValves(BaseModel):
        timezone: str = Field(
            default="",
            description="Timezone for displaying current date/time (e.g., Asia/Tokyo, UTC, America/New_York). Leave empty to use server's local timezone.",
        )
        pass

    def __init__(self):
        self.valves = self.Valves()

    def inlet(self, body: dict, __user__: dict | None = None) -> dict:
        """Inject current date/time into or next to the user's latest message, depending on message_role."""
        messages = body.get("messages", [])
        if not messages:
            return body

        # Find the index of the last user message
        last_user_idx = None
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                last_user_idx = i
                break

        if last_user_idx is None:
            return body

        # Get user valves
        user_valves = self.UserValves.model_validate(
            (__user__ or {}).get("valves", {})
        )

        # Get current date/time with timezone
        if user_valves.timezone:
            try:
                tz = ZoneInfo(user_valves.timezone)
                now = datetime.now(tz)
                tz_name = user_valves.timezone
            except Exception:
                now = datetime.now().astimezone()
                tz_name = str(now.tzinfo)
        else:
            now = datetime.now().astimezone()
            tz_name = str(now.tzinfo)

        weekday = now.strftime("%A")

        content = (
            f"# Current DateTime\n"
            f"{now.strftime('%Y-%m-%d')} ({weekday}) {now.strftime('%H:%M:%S')} ({tz_name})"
        )

        if self.valves.message_role == "system":
            messages.insert(last_user_idx, {"role": "system", "content": content})
        elif self.valves.message_role == "system_after":
            messages.insert(last_user_idx + 1, {"role": "system", "content": content})
        elif not is_skills_create_command(messages[last_user_idx]):
            messages[last_user_idx] = with_appended_text(
                messages[last_user_idx], f"<SYSTEM_CONTEXT>\n{content}\n</SYSTEM_CONTEXT>"
            )
        body["messages"] = messages

        return body
