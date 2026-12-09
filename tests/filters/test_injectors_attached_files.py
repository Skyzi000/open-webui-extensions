"""Open WebUI 0.14.0 gives a saved chat's attached files to the model as a block in front of the user's text."""

import ast
import copy
import importlib
import importlib.util
import inspect
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

filter_dir = Path(__file__).parent.parent.parent / "functions" / "filter"
sys.path.insert(0, str(filter_dir))

QUESTION = "What is the weather in Tokyo?"
USER = {"id": "u1", "name": "Test User", "role": "user", "valves": {"timezone": "UTC"}}
ATTACHED_FILE = {
    "type": "file",
    "id": "f1",
    "url": "/api/v1/files/f1",
    "content_type": "text/plain",
    "name": "notes.txt",
}
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
SKILLS_CREATE_TEXTS = ["/skills:create", "  /Skills:Create summarize\nthis chat  ", "/skills:createx", "please /skills:create"]


class FixedDateTime(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 10, 4, 9, 5, 0, tzinfo=tz or timezone.utc)


def current_datetime_filter(monkeypatch):
    import current_datetime_injector

    monkeypatch.setattr(current_datetime_injector, "datetime", FixedDateTime)
    return current_datetime_injector.Filter()


def user_info_filter(monkeypatch):
    from user_info_injector import Filter

    f = Filter()
    f.valves.include_groups = False
    return f


FILTERS = {"current_datetime_injector": current_datetime_filter, "user_info_injector": user_info_filter}


def as_sent(question: str, parts: bool):
    """The user's message as sent: a string, or text parts once an image is attached."""
    return [{"type": "text", "text": question}, IMAGE] if parts else question


def attached(content):
    """The content Open WebUI builds for a user message with notes.txt attached: its attached-files block, then the content."""
    from open_webui.utils.middleware import add_file_context

    return add_file_context([{"role": "user", "content": content, "files": [ATTACHED_FILE]}])[0]["content"]


async def inlet(filter_name: str, monkeypatch, content) -> list[dict]:
    """What the named filter leaves of a chat whose only message has this content."""
    result = FILTERS[filter_name](monkeypatch).inlet({"messages": [{"role": "user", "content": content}]}, __user__=USER)
    if inspect.isawaitable(result):
        result = await result
    return result["messages"]


def open_webui_reads_without_the_attached_files_block() -> bool:
    """Open WebUI 0.14.0 leaves the attached-files block out of the user's text when its features read it; 0.13.5 does not."""
    return hasattr(importlib.import_module("open_webui.utils.misc"), "FILE_CONTEXT_RE")


async def appended_context(filter_name: str, monkeypatch, parts: bool) -> str:
    """What the named filter appends to a plain question, without the question."""
    plain = (await inlet(filter_name, monkeypatch, as_sent(QUESTION, parts)))[0]["content"]
    return (plain[0]["text"] if parts else plain).removeprefix(f"{QUESTION}\n\n")


def open_webui_adds_the_block_before_the_inlets() -> bool:
    """Open WebUI 0.12.0+ writes the block into the request before any inlet runs; 0.11.x writes it after them, from the stored chat."""
    from open_webui.utils.middleware import add_file_context

    return "chat_id" not in inspect.signature(add_file_context).parameters


@pytest.mark.skipif(
    not open_webui_adds_the_block_before_the_inlets(),
    reason="Open WebUI before 0.12.0 adds the attached-files block after the inlet filters",
)
class TestAttachedFiles:
    """The attached-files block Open WebUI puts in front of the user's text is not what the user said."""

    @pytest.mark.parametrize("filter_name", FILTERS)
    @pytest.mark.parametrize("parts", [False, True], ids=["string", "text parts"])
    async def test_context_follows_the_users_text_and_leaves_the_block_as_open_webui_wrote_it(
        self, monkeypatch, filter_name, parts
    ):
        plain = (await inlet(filter_name, monkeypatch, as_sent(QUESTION, parts)))[0]["content"]
        sent = (await inlet(filter_name, monkeypatch, attached(as_sent(QUESTION, parts))))[0]["content"]
        text = plain[0]["text"] if parts else plain

        assert isinstance(plain, list) == parts
        assert text.startswith(f"{QUESTION}\n\n<SYSTEM_CONTEXT>\n")
        assert sent == ([{"type": "text", "text": attached("")}, *plain] if parts else attached("") + plain)
        if open_webui_reads_without_the_attached_files_block():
            from open_webui.utils.misc import get_content_from_message

            assert get_content_from_message({"role": "user", "content": sent}) == text

    @pytest.mark.parametrize("filter_name", FILTERS)
    @pytest.mark.parametrize("parts", [False, True], ids=["string", "text parts"])
    @pytest.mark.parametrize("question", SKILLS_CREATE_TEXTS)
    async def test_skills_create_with_files_attached_is_skipped_exactly_when_open_webui_rewrites_the_message(
        self, monkeypatch, filter_name, question, parts
    ):
        """Open WebUI 0.14.0 sees the command through the attached-files block; 0.13.5 does not, sends the message on, and it gets the context."""
        from open_webui.utils.skills import apply_skills_create_prompt

        content = attached(as_sent(question, parts))

        messages = await inlet(filter_name, monkeypatch, content)

        rewrites = apply_skills_create_prompt([{"role": "user", "content": copy.deepcopy(content)}], allowed=True)
        assert rewrites == (
            open_webui_reads_without_the_attached_files_block()
            and apply_skills_create_prompt([{"role": "user", "content": question}], allowed=True)
        )
        if rewrites:
            assert messages == [{"role": "user", "content": content}]
        else:
            context = await appended_context(filter_name, monkeypatch, parts)
            assert messages == [{"role": "user", "content": attached(as_sent(f"{question}\n\n{context}", parts))}]


@pytest.mark.parametrize("filter_name", FILTERS)
async def test_skills_create_gets_the_context_exactly_when_open_webui_has_no_such_command(monkeypatch, filter_name):
    messages = await inlet(filter_name, monkeypatch, "/skills:create")

    if importlib.util.find_spec("open_webui.utils.skills") is None:
        assert messages[0]["content"].startswith("/skills:create\n\n<SYSTEM_CONTEXT>\n")
    else:
        assert messages == [{"role": "user", "content": "/skills:create"}]


@pytest.mark.skipif(
    not hasattr(importlib.import_module("open_webui.env"), "RETRIEVAL_SYSTEM_CONTEXT"),
    reason="Open WebUI before 0.14.0 names the variable RAG_SYSTEM_CONTEXT",
)
@pytest.mark.parametrize("filter_name", FILTERS)
def test_message_role_description_names_the_variable_open_webui_reads_for_rag_context_in_the_system_message(filter_name):
    from open_webui import env

    valves = importlib.import_module(filter_name).Filter.Valves
    description = valves.model_json_schema()["properties"]["message_role"]["description"]
    assignment = next(
        node
        for node in ast.parse(inspect.getsource(env)).body
        if isinstance(node, ast.Assign) and [getattr(target, "id", None) for target in node.targets] == ["RETRIEVAL_SYSTEM_CONTEXT"]
    )
    read = {
        call.args[0].value
        for call in ast.walk(assignment)
        if isinstance(call, ast.Call) and getattr(call.func, "attr", None) == "getenv"
    }

    assert "RETRIEVAL_SYSTEM_CONTEXT" in read
    assert "RETRIEVAL_SYSTEM_CONTEXT" in re.findall(r"[A-Z_]+", description)
