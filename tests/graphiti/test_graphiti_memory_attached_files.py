"""Attached files on Open WebUI 0.12.0+: the block Open WebUI writes in front of a user message is not what the user said; a quoted one is."""

import copy
import importlib
import importlib.util
import inspect
import json
import re
from unittest.mock import AsyncMock

import pytest
from graphiti.test_graphiti_memory_filter import (
    FACT,
    QUESTION,
    filter_with_one_fact,
    new_request,
    run_inlet,
    saved_episode_body,
)

USER = {"id": "u1", "email": "u1@example.com", "role": "user", "valves": {}}
ATTACHED_FILE = {
    "type": "file",
    "id": "f1",
    "url": "/api/v1/files/f1",
    "content_type": "text/plain",
    "name": "notes.txt",
}
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
SKILLS_CREATE_TEXTS = ["/skills:create", "  /Skills:Create summarize\nthis chat  ", "/skills:createx", "please /skills:create"]
DELETE_COMMAND = "/graphiti-delete-entity 11111111-1111-4111-8111-111111111111"
SCOPED_DELETE_COMMAND = '/graphiti-delete-entity --source="graphiti-memory" 11111111-1111-4111-8111-111111111111'
DIFFERENT_DELETE_COMMANDS = [
    pytest.param(DELETE_COMMAND, DELETE_COMMAND.replace("1", "2"), id="different uuid"),
    pytest.param(SCOPED_DELETE_COMMAND.replace("graphiti-memory", "other-memory"), SCOPED_DELETE_COMMAND, id="different source"),
    pytest.param(DELETE_COMMAND + "\nCoffee", DELETE_COMMAND + "\nTea", id="different multiline name"),
]
# What a user pastes as an example: the text Open WebUI writes for ATTACHED_FILE
QUOTED_BLOCK = (
    "<attached_files>\n"
    '<file type="file" id="f1" url="/api/v1/files/f1" content_type="text/plain" name="notes.txt"/>\n'
    "</attached_files>\n\n"
)
QUOTED_BLOCK_CASES = [
    pytest.param(QUOTED_BLOCK + QUESTION, QUOTED_BLOCK + QUESTION, id="string"),
    pytest.param([{"type": "text", "text": QUOTED_BLOCK}, IMAGE], QUOTED_BLOCK, id="text parts"),
]


def as_sent(question: str, parts: bool):
    """The user's message as sent: a string, or text parts once an image is attached."""
    return [{"type": "text", "text": question}, IMAGE] if parts else question


def attached(content):
    """The content Open WebUI 0.12.0+ builds for a user message with notes.txt attached: its attached-files block, then the content."""
    from open_webui.utils.middleware import add_file_context

    return add_file_context([{"role": "user", "content": content, "files": [ATTACHED_FILE]}])[0]["content"]


def open_webui_adds_the_block_before_the_inlets() -> bool:
    """Open WebUI 0.12.0+ writes the block into the request before any inlet runs; 0.11.x writes it after them, from the stored chat."""
    from open_webui.utils.middleware import add_file_context

    return "chat_id" not in inspect.signature(add_file_context).parameters


def open_webui_reads_without_the_attached_files_block() -> bool:
    """Open WebUI 0.14.0 leaves the attached-files block out of the user's text when its features read it; earlier versions do not."""
    return hasattr(importlib.import_module("open_webui.utils.misc"), "FILE_CONTEXT_RE")


if open_webui_adds_the_block_before_the_inlets():

    class TestBlockOpenWebUIAdded:
        """The block Open WebUI 0.12.0+ writes in front of a user message with files (middleware.py:2549, :2322), before the inlets at :2685."""

        def test_the_quoted_block_fixture_is_what_open_webui_writes(self):
            assert attached("") == QUOTED_BLOCK

        @pytest.mark.parametrize("parts", [False, True], ids=["string", "text parts"])
        @pytest.mark.asyncio
        async def test_memory_follows_the_users_text_and_leaves_the_block_as_open_webui_wrote_it(self, parts):
            plain, with_file = filter_with_one_fact(), filter_with_one_fact()

            expected = (await run_inlet(plain))[2]["content"]
            sent = (await run_inlet(with_file, attached(as_sent(QUESTION, parts))))[2]["content"]

            assert expected.startswith(f"{QUESTION}\n\n<") and FACT in expected
            assert sent == (
                [{"type": "text", "text": attached("")}, {"type": "text", "text": expected}, IMAGE]
                if parts
                else attached("") + expected
            )
            if open_webui_reads_without_the_attached_files_block():
                from open_webui.utils.misc import get_content_from_message

                assert get_content_from_message({"role": "user", "content": sent}) == expected

        @pytest.mark.parametrize("parts", [False, True], ids=["string", "text parts"])
        @pytest.mark.asyncio
        async def test_the_block_is_not_searched_for(self, parts):
            """Only while Open WebUI's include_file_context flag (middleware.py:2400-2402) says it wrote the block."""
            plain, with_file = filter_with_one_fact(), filter_with_one_fact()

            await run_inlet(plain)
            await run_inlet(with_file, attached(as_sent(QUESTION, parts)), include_file_context=True)

            query = with_file.graphiti.search_.await_args.kwargs["query"]

            assert query == plain.graphiti.search_.await_args.kwargs["query"]
            assert QUESTION in query and "notes.txt" not in query

        @pytest.mark.parametrize("parts", [False, True], ids=["string", "text parts"])
        @pytest.mark.parametrize("question", SKILLS_CREATE_TEXTS)
        @pytest.mark.asyncio
        async def test_skills_create_with_files_attached_is_skipped_exactly_when_open_webui_rewrites_the_message(
            self, question, parts
        ):
            """Open WebUI 0.14.0 sees the command through the attached-files block; earlier versions do not, send the message on, and it gets the memory."""
            from open_webui.utils.skills import apply_skills_create_prompt

            content = attached(as_sent(question, parts))
            f = filter_with_one_fact()

            messages = await run_inlet(f, content, include_file_context=True)

            rewrites = apply_skills_create_prompt([{"role": "user", "content": copy.deepcopy(content)}], allowed=True)
            assert rewrites == (
                open_webui_reads_without_the_attached_files_block()
                and apply_skills_create_prompt([{"role": "user", "content": question}], allowed=True)
            )
            if rewrites:
                assert messages[2] == {"role": "user", "content": content} and not f.graphiti.search_.await_count
            else:
                memory = (await run_inlet(filter_with_one_fact()))[2]["content"].removeprefix(f"{QUESTION}\n\n")

                assert f.graphiti.search_.await_count == 1
                assert messages[2]["content"] == attached(as_sent(f"{question}\n\n{memory}", parts))

        @pytest.mark.parametrize(
            "delete_command",
            [DELETE_COMMAND, SCOPED_DELETE_COMMAND + "\nTea"],
            ids=["uuid only", "source and multiline name"],
        )
        @pytest.mark.parametrize("parts", [False, True], ids=["string", "text parts"])
        @pytest.mark.asyncio
        async def test_delete_command_is_run_after_the_block_open_webui_added(self, parts, delete_command):
            f = filter_with_one_fact()
            f._handle_delete_command = AsyncMock(side_effect=lambda **kwargs: kwargs["body"])
            original = as_sent(delete_command, parts)
            user_message = {"id": "m1", "role": "user", "content": original, "files": [ATTACHED_FILE]}

            await run_inlet(f, attached(copy.deepcopy(original)), include_file_context=True, user_message=user_message)

            assert f._handle_delete_command.await_count == 1
            assert f._handle_delete_command.await_args.kwargs["content"] == delete_command
            assert not f.graphiti.search_.await_count

        @pytest.mark.parametrize("parts", [False, True], ids=["string", "text parts"])
        @pytest.mark.asyncio
        async def test_a_delete_command_after_a_quoted_block_is_not_run_with_a_real_attachment(self, parts):
            f = filter_with_one_fact()
            f._handle_delete_command = AsyncMock(side_effect=lambda **kwargs: kwargs["body"])
            original = (
                [{"type": "text", "text": QUOTED_BLOCK}, *as_sent(DELETE_COMMAND, True)]
                if parts
                else QUOTED_BLOCK + DELETE_COMMAND
            )
            user_message = {"id": "m1", "role": "user", "content": original, "files": [ATTACHED_FILE]}

            await run_inlet(f, attached(copy.deepcopy(original)), include_file_context=True, user_message=user_message)

            f._handle_delete_command.assert_not_awaited()

        @pytest.mark.parametrize("original_command, body_command", DIFFERENT_DELETE_COMMANDS)
        @pytest.mark.asyncio
        async def test_attached_delete_command_must_match_the_original(self, original_command, body_command):
            f = filter_with_one_fact()
            f._handle_delete_command = AsyncMock(side_effect=lambda **kwargs: kwargs["body"])
            user_message = {"id": "m1", "role": "user", "content": original_command, "files": [ATTACHED_FILE]}

            await run_inlet(f, attached(body_command), include_file_context=True, user_message=user_message)

            f._handle_delete_command.assert_not_awaited()

        @pytest.mark.parametrize(
            "parent_text, child_command",
            [
                pytest.param(QUESTION, DELETE_COMMAND, id="plain parent"),
                pytest.param(QUOTED_BLOCK + DELETE_COMMAND, DELETE_COMMAND, id="quoted parent"),
                pytest.param(DELETE_COMMAND, DELETE_COMMAND, id="same command"),
                *DIFFERENT_DELETE_COMMANDS,
            ],
        )
        @pytest.mark.asyncio
        async def test_parallel_child_quoting_the_parents_attachment_block_cannot_delete(
            self, monkeypatch, parent_text, child_command
        ):
            import test_core_agent_loops as h
            from open_webui.utils import filter as core_filter

            f = filter_with_one_fact()
            f._handle_delete_command = AsyncMock(side_effect=lambda **kwargs: kwargs["body"])
            quote = QUOTED_BLOCK + child_command
            user_message = {
                "id": "m1", "role": "user", "content": parent_text,
                "files": [ATTACHED_FILE],
            }
            seen = []
            call_entry = h.call_entry

            async def call_with_graphiti(*args, **kwargs):
                dispatch = core_filter.process_filter_functions

                async def process_filters(**params):
                    body, extra_tools = await dispatch(**params)
                    if params["filter_type"] == "inlet":
                        extra = params["extra_params"]
                        prompt = body["messages"][-1]["content"]
                        body = await f.inlet(
                            body,
                            __metadata__=extra["__metadata__"],
                            __user__=USER,
                            __event_emitter__=extra["__event_emitter__"],
                        )
                        seen.append((prompt, extra["__metadata__"]))
                    return body, extra_tools

                monkeypatch.setattr(core_filter, "process_filter_functions", process_filters)
                return await call_entry(*args, **kwargs)

            monkeypatch.setattr(h, "call_entry", call_with_graphiti)
            results = []
            sent, _, _ = await h.run_entry(
                monkeypatch,
                "parallel_sub_agents",
                h.answer,
                parent_metadata={
                    "model_id": "parent",
                    "include_file_context": True,
                    "user_message": user_message,
                },
                entry_kwargs={"tasks": [{"description": "Quote a file block", "prompt": quote}]},
                event_emitter=AsyncMock(),
                results=results,
            )

            assert sent and len(seen) == 1
            assert "result" in json.loads(results[0])["results"][0]
            prompt, metadata = seen[0]
            assert prompt == quote
            assert metadata["include_file_context"] is True and metadata["user_message"] == user_message
            assert metadata["task"] == "sub_agent"
            f._handle_delete_command.assert_not_awaited()

        @pytest.mark.parametrize(
            "files",
            [None, [], [{"type": "image", "id": "img1", "url": "data:image/png;base64,AAAA", "name": "paste.png"}]],
            ids=["no files", "no files either", "an inline image only"],
        )
        @pytest.mark.asyncio
        async def test_a_delete_command_after_a_quoted_block_is_not_run_while_open_webui_wrote_no_block(self, files):
            """Open WebUI writes no block for a message without a file it lists, so the block in front is the user's own words."""
            f = filter_with_one_fact()
            text = QUOTED_BLOCK + "/graphiti-delete-entity "
            user_message = {"id": "m1", "role": "user", "content": text, "files": files}

            messages = await run_inlet(f, text, include_file_context=True, user_message=user_message)

            assert [m["role"] for m in messages] == ["user", "assistant", "user"]
            assert messages[2]["content"].startswith(text)

        @pytest.mark.asyncio
        async def test_a_delete_command_after_the_block_of_other_files_is_not_run(self):
            """The user quoted the block of another message: it is not the one Open WebUI wrote for this message's own file."""
            f = filter_with_one_fact()
            other = QUOTED_BLOCK.replace('id="f1"', 'id="f2"').replace('name="notes.txt"', 'name="report.pdf"')
            user_message = {"id": "m1", "role": "user", "content": other + "/graphiti-delete-entity ", "files": [ATTACHED_FILE]}

            messages = await run_inlet(
                f, user_message["content"], include_file_context=True, user_message=user_message
            )

            assert [m["role"] for m in messages] == ["user", "assistant", "user"]
            assert messages[2]["content"].startswith(other + "/graphiti-delete-entity ")


class TestBlockTheUserQuoted:
    """A block in the text may be the user's own words: where Open WebUI did not write one, nothing is left out."""

    @pytest.mark.parametrize("chat_id", ["local:abc123", ""], ids=["temporary chat", "API call"])
    @pytest.mark.asyncio
    async def test_a_delete_command_after_a_quoted_block_is_not_run(self, chat_id):
        """Core adds no block to a temporary or API chat (middleware.py:2393-2402), so the message is whatever the user typed."""
        f = filter_with_one_fact()

        messages = await run_inlet(f, QUOTED_BLOCK + "/graphiti-delete-entity ", chat_id=chat_id)

        assert [m["role"] for m in messages] == ["user", "assistant", "user"]
        assert messages[2]["content"].startswith(QUOTED_BLOCK + "/graphiti-delete-entity ")

    @pytest.mark.asyncio
    async def test_search_text_keeps_a_quoted_block_of_a_chat_open_webui_adds_no_block_to(self):
        f = filter_with_one_fact()

        await run_inlet(f, QUOTED_BLOCK + QUESTION, chat_id="")

        query = f.graphiti.search_.await_args.kwargs["query"]

        assert QUESTION in query and "notes.txt" in query

    @pytest.mark.parametrize("include_file_context", [False, True], ids=["no block written", "blocks written"])
    @pytest.mark.asyncio
    async def test_history_search_text_keeps_a_block_at_the_start_of_the_previous_assistant_reply(self, include_file_context):
        """Open WebUI writes the block in front of user messages only (middleware.py:1687-1689)."""
        f = filter_with_one_fact()
        body = {
            "messages": [
                {"role": "user", "content": "Which file did I attach?"},
                {"role": "assistant", "content": QUOTED_BLOCK + "This one."},
                {"role": "user", "content": QUESTION},
            ]
        }

        await f.inlet(
            body,
            __event_emitter__=AsyncMock(),
            __user__=USER,
            __metadata__={"chat_id": "c1", "message_id": "m1", "include_file_context": include_file_context},
        )

        query = f.graphiti.search_.await_args.kwargs["query"]

        assert "This one." in query and "notes.txt" in query

    @pytest.mark.parametrize("content, whole", QUOTED_BLOCK_CASES)
    @pytest.mark.asyncio
    async def test_outlet_of_a_saved_chat_keeps_a_block_the_user_quoted(self, content, whole):
        """Open WebUI hands outlet the stored messages of a saved chat (middleware.py:4297-4324), which never carry its own block."""
        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": content},
        ]

        assert await saved_episode_body(filter_with_one_fact(), messages, new_request()) == (
            f"Assistant: Hello\n\n---\n\nU: {whole}"
        )

    @pytest.mark.asyncio
    async def test_outlet_of_a_saved_chat_keeps_a_block_at_the_start_of_the_previous_assistant_reply(self):
        reply = f"{QUOTED_BLOCK}This is the block Open WebUI writes for attached files."
        messages = [
            {"role": "user", "content": "What does the attached-files block look like?"},
            {"role": "assistant", "content": reply},
            {"role": "user", "content": QUESTION},
        ]

        saved = await saved_episode_body(filter_with_one_fact(), messages, new_request())

        assert saved == f"Assistant: {reply}\n\n---\n\nU: {QUESTION}"

    @pytest.mark.parametrize("content, whole", QUOTED_BLOCK_CASES)
    @pytest.mark.asyncio
    async def test_outlet_of_an_unsaved_chat_removes_only_its_own_memory_and_keeps_a_block_the_user_quoted(
        self, content, whole
    ):
        """Open WebUI hands outlet the inlet's messages for a chat it does not store (middleware.py:4274-4296): no block of its own."""
        f = filter_with_one_fact()
        request = new_request()

        sent = await run_inlet(f, content, chat_id="", request=request)

        assert await saved_episode_body(f, sent, request) == f"Assistant: Hello\n\n---\n\nU: {whole}"


@pytest.mark.asyncio
async def test_skills_create_gets_the_memory_exactly_when_open_webui_has_no_such_command():
    f = filter_with_one_fact()

    messages = await run_inlet(f, "/skills:create")

    if importlib.util.find_spec("open_webui.utils.skills") is None:
        assert f.graphiti.search_.await_count == 1 and FACT in messages[2]["content"]
    else:
        assert messages[2] == {"role": "user", "content": "/skills:create"} and not f.graphiti.search_.await_count


@pytest.mark.skipif(
    not hasattr(importlib.import_module("open_webui.env"), "RETRIEVAL_SYSTEM_CONTEXT"),
    reason="Open WebUI before 0.14.0 names the variable RAG_SYSTEM_CONTEXT",
)
def test_memory_role_description_names_the_variable_open_webui_reads_for_rag_context_in_the_system_message():
    import graphiti_memory

    description = graphiti_memory.Filter.Valves.model_json_schema()["properties"]["memory_message_role"]["description"]

    assert "RETRIEVAL_SYSTEM_CONTEXT" in re.findall(r"[A-Z_]+", description)
