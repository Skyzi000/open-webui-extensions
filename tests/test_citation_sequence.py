"""One parent reply numbers the citations of Core's own call, Parallel Tools, a nested agent and the Graphiti filter alike."""

import asyncio
import copy
import importlib
import json
import re

import parallel_tools
import pytest

import test_core_agent_loops as h

URLS = [f"https://example.invalid/page{index}" for index in range(3)]
RAG_TEMPLATE = "<context>\n[context]\n</context>"


def fetch_tool(page):
    async def fetch_url(url: str):
        return page

    return {
        "type": "builtin", "tool_id": "builtin:fetch_url", "callable": fetch_url,
        "spec": {"name": "fetch_url", "parameters": {"type": "object", "properties": {"url": {"type": "string"}}}},
    }


def cited_numbers(result):
    return re.findall(r'<source id="(\d+)"', result)


@pytest.mark.parametrize("entry", h.ENTRIES)
async def test_legacy_unsaved_reply_numbers_core_sources_after_a_child_cites(monkeypatch, entry):
    from open_webui.utils import middleware

    if not hasattr(middleware, "get_citation_ids"):
        pytest.skip("Core does not number citation sources")
    metadata = {**h.ENTRY_METADATA, "model": {"id": "parent"}, "params": {"function_calling": "default"}}
    sources = []

    async def emit(event):
        if event["type"] == "source":
            sources.append(event["data"])

    await h.run_entry(
        monkeypatch, entry, h.calling(("fetch_url", {"url": URLS[0]})),
        regular_tools=lambda: {"fetch_url": {**fetch_tool("child page"), "type": "tool", "tool_id": "pages"}},
        parent_metadata=metadata, event_emitter=emit, settings={"rag.template": RAG_TEMPLATE},
    )
    assert sources and all(source["citation_ids"] == [1] for source in sources)
    messages = await middleware.apply_source_context_to_messages(
        None, [{"role": "user", "content": "Compare pages"}],
        [{"source": {"name": "Core page", "id": URLS[1]}, "document": ["Core page"], "metadata": [{"url": URLS[1]}]}],
        metadata.setdefault("citation_source_ids", {}), "Compare pages",
    )
    assert [number for message in messages for number in cited_numbers(message["content"])] == ["2"]


async def test_citations_of_core_parallel_a_nested_agent_and_graphiti_memory_share_one_numbering(monkeypatch):
    from open_webui.utils import middleware

    saves_numbers = hasattr(middleware, "get_citation_ids")
    chat_model = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    metadata = {
        **h.ENTRY_METADATA, "model": chat_model, "chat_id": "c1", "message_id": "m1",
        "tools": {"fetch_url": fetch_tool("page 1")},
    }
    emitted = []

    async def emit(event):
        emitted.append(copy.deepcopy(event))

    h.keep_core_config(monkeypatch, {"rag.template": RAG_TEMPLATE})
    if saves_numbers:
        native = await middleware.tool_result_with_citations(
            "fetch_url", {"url": URLS[0]}, "page 0", metadata["tools"]["fetch_url"], chat_model,
            metadata.setdefault("citation_source_ids", {}), "Compare the pages", emit,
        )
        assert cited_numbers(native) == ["1"]

    parallel = json.loads(await parallel_tools.Tools().run_tools_parallel(
        [parallel_tools.ToolCallItem(name="fetch_url", args={"url": URLS[1]})],
        __request__=h.parallel_request(chat_model), __user__=h.make_user("admin").model_dump(),
        __metadata__=metadata, __event_emitter__=emit,
    ))["results"][0]

    sent, _, _ = await h.run_entry(
        monkeypatch, "sub_agent", h.calling(("fetch_url", {"url": URLS[2]})),
        regular_tools=lambda: {"fetch_url": {**fetch_tool("page 2"), "type": "tool", "tool_id": "pages"}},
        parent_metadata=metadata, event_emitter=emit, settings={"rag.template": RAG_TEMPLATE}, skill_context="",
    )
    child = next(message["content"] for message in sent[-1]["messages"] if message["role"] == "tool")

    sources = [event["data"] for event in emitted if event["type"] == "source"]
    if saves_numbers:
        assert [source["citation_ids"] for source in sources] == [[1], [2], [3]]
        assert cited_numbers(parallel["citation_context"]) == ["2"] and cited_numbers(child) == ["3"]
    else:
        assert [(source["metadata"][0]["url"], "citation_ids" in source) for source in sources] == [
            (URLS[1], False), (URLS[2], False),
        ]
        assert child == "page 2"
    assert parallel["result"] == "page 1"

    from graphiti.test_graphiti_memory_filter import filter_with_one_fact, flushed_citations, run_inlet

    memory = filter_with_one_fact()
    await run_inlet(memory)
    outlet_body = [{
        "role": "assistant", "content": "Answer",
        "sources": [event["data"] for event in emitted if event["type"] == "source"],
    }]
    memories = await flushed_citations(
        memory, outlet_body, chat_id="c1", citation_source_ids=metadata.setdefault("citation_source_ids", {}),
    )

    if saves_numbers:
        assert [citation["citation_ids"] for citation in memories] == [[4]]
        assert sorted(number for source, number in metadata["citation_source_ids"].items() if source != "") == [1, 2, 3, 4]
    else:
        assert len(memories) == 1 and "citation_ids" not in memories[0]


async def test_two_graphiti_outlets_allocate_different_numbers_for_one_reply():
    from open_webui.utils import middleware
    from graphiti.test_graphiti_memory_filter import filter_with_one_fact, flushed_citations, run_inlet

    if not hasattr(middleware, "get_citation_ids"):
        pytest.skip("Core does not number citation sources")
    memories = [(filter_id, filter_with_one_fact()) for filter_id in ("memory-one", "memory-two")]
    source_ids = {}
    numbers = []
    for filter_id, memory in memories:
        messages = await run_inlet(memory, filter_id=filter_id)
        citations = await flushed_citations(memory, messages, filter_id=filter_id, chat_id="c1",
                                            citation_source_ids=source_ids)
        numbers.extend(citation["citation_ids"] for citation in citations)
    assert numbers == [[1], [2]]


@pytest.mark.parametrize("citations", [True, False])
async def test_parallel_uses_the_reply_models_citation_capability(monkeypatch, citations):
    from open_webui.utils import middleware

    if not hasattr(middleware, "get_citation_ids"):
        pytest.skip("Core does not number citation sources")
    first, reply = [
        {"id": name, "owned_by": "openai", "info": {"meta": {"capabilities": {"citations": enabled}}}}
        for name, enabled in (("first", not citations), ("reply", citations))
    ]
    h.keep_core_config(monkeypatch, {"rag.template": RAG_TEMPLATE})
    metadata = await h.core_chat_tools(
        monkeypatch, h.parallel_request(first, reply), h.make_user("admin"), first, sent_to=reply,
        workspace={"pages": "class Tools:\n    async def fetch_url(self, url: str) -> str:\n        return 'page'\n"},
    )
    raw = await metadata["tools"]["run_tools_parallel"]["callable"](
        tool_calls=[{"name": "fetch_url", "args": {"url": URLS[0]}}],
    )
    [item] = json.loads(raw)["results"]
    assert bool(cited_numbers(item.get("citation_context", ""))) is citations


@pytest.mark.parametrize(("name", "result"), [
    ("view_file", {"id": "file-1", "filename": "report", "content": "first page"}),
    ("query_chat_files", [{"file_id": "file-1", "source": "report", "content": "first chunk"}]),
])
@pytest.mark.parametrize("citations", [True, False])
async def test_parallel_keeps_file_tool_result_structured_and_separates_citation_context(monkeypatch, name, result, citations):
    from open_webui.utils import middleware

    if not hasattr(middleware, "get_citation_ids"):
        pytest.skip("Core does not append citation context")
    model = {"id": "chat", "info": {"meta": {"capabilities": {"citations": citations}}}}
    h.keep_core_config(monkeypatch, {"rag.template": RAG_TEMPLATE})

    async def read():
        return json.dumps(result)

    raw = await parallel_tools.Tools().run_tools_parallel(
        [parallel_tools.ToolCallItem(name=name, args={})],
        __request__=h.parallel_request(model), __user__=h.make_user("admin").model_dump(),
        __metadata__={"model": model, "model_id": "chat", "tools": {
            name: {"type": "builtin", "tool_id": f"builtin:{name}", "spec": {"name": name}, "callable": read},
        }},
    )
    [item] = json.loads(raw)["results"]
    assert item["result"] == result
    if citations:
        assert cited_numbers(item["citation_context"]) == ["1"]
    else:
        assert "citation_context" not in item


@h.needs_saved_message_files
async def test_parallel_sources_survive_reloading_the_saved_reply(monkeypatch):
    from open_webui.models.chats import Chats
    from open_webui.socket import main as socket_main
    from open_webui.utils import middleware

    if not hasattr(middleware, "get_citation_ids"):
        pytest.skip("Core does not number citation sources")
    h.capture_file_lists(monkeypatch)
    h.keep_core_config(monkeypatch, {"rag.template": RAG_TEMPLATE})
    chat, metadata = await h.files_chat("parallel-sources")
    metadata["tools"] = {"fetch_url": fetch_tool("page")}
    read = Chats.get_message_metadata
    first_read, second_read = asyncio.Event(), asyncio.Event()

    async def stagger_sources(chat_id, message_id, key):
        if key != "sources":
            return await read(chat_id, message_id, key)
        if first_read.is_set():
            value = await read(chat_id, message_id, key)
            second_read.set()
            return value
        value = await read(chat_id, message_id, key)
        first_read.set()
        try:
            await asyncio.wait_for(second_read.wait(), timeout=1)
        except TimeoutError:
            pass
        return value

    monkeypatch.setattr(Chats, "get_message_metadata", stagger_sources)
    try:
        await parallel_tools.Tools().run_tools_parallel(
            [parallel_tools.ToolCallItem(name="fetch_url", args={"url": url}) for url in URLS[:2]],
            __request__=h.parallel_request(), __user__=h.FILES_USER,
            __metadata__=metadata, __event_emitter__=await socket_main.get_event_emitter(metadata),
        )
        saved = await read(chat.id, "reply", "sources")
    finally:
        await Chats.delete_chat_by_id(chat.id)
    assert sorted(source["metadata"][0]["url"] for source in saved) == URLS[:2]
    assert sorted(source["citation_ids"] for source in saved) == [[1], [2]]


@h.needs_saved_message_files
async def test_sub_agent_parallel_citations_complete_and_persist_in_the_same_reply(monkeypatch):
    from open_webui.models.chats import Chats
    from open_webui.socket import main as socket_main
    from open_webui.utils import middleware
    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

    if not hasattr(middleware, "get_citation_ids"):
        pytest.skip("Core does not number citation sources")
    h.capture_file_lists(monkeypatch)
    chat, metadata = await h.files_chat("nested-parallel-sources")
    parallel = parallel_tools.Tools().run_tools_parallel

    async def bound_tools(extra_params):
        return {
            "fetch_url": fetch_tool("page"),
            "run_tools_parallel": {
                "type": "tool", "tool_id": "regular",
                "spec": {"name": "run_tools_parallel", "parameters": {
                    "type": "object", "properties": {"tool_calls": {"type": "array"}},
                }},
                "callable": await get_async_tool_function_and_apply_extra_params(parallel, extra_params),
            },
        }

    calls = [{"name": "fetch_url", "args": {"url": url}} for url in URLS[:2]]
    try:
        async with asyncio.timeout(5):
            sent, _, _ = await h.run_entry(
                monkeypatch, "sub_agent", h.calling(("run_tools_parallel", {"tool_calls": calls})),
                parent_metadata=metadata, event_emitter=await socket_main.get_event_emitter(metadata),
                bound_tools=bound_tools, settings={"rag.template": RAG_TEMPLATE},
            )
        saved = await Chats.get_message_metadata(chat.id, "reply", "sources")
    finally:
        await Chats.delete_chat_by_id(chat.id)
    assert h.called(sent[-1], "run_tools_parallel")
    assert sorted(source["metadata"][0]["url"] for source in saved) == URLS[:2]
    assert sorted(source["citation_ids"] for source in saved) == [[1], [2]]


@pytest.mark.skipif(
    not hasattr(importlib.import_module("open_webui.utils.middleware"), "get_citation_ids"),
    reason="Core before 0.13.5 numbers no citation sources",
)
async def test_a_child_without_citations_reads_plain_results_while_the_reply_shows_their_numbered_sources(monkeypatch):
    from open_webui.utils import middleware

    chat_model = {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}
    child = {"id": "child", "owned_by": "openai", "info": {"meta": {"capabilities": {"citations": False}}, "params": {}}}
    metadata = {
        **h.ENTRY_METADATA, "model": chat_model, "chat_id": "c1", "message_id": "m1",
        "tools": {"fetch_url": fetch_tool("page 0")},
    }
    emitted = []

    async def emit(event):
        emitted.append(copy.deepcopy(event))

    async def parent_cites(url, page):
        return await middleware.tool_result_with_citations(
            "fetch_url", {"url": url}, page, metadata["tools"]["fetch_url"], chat_model,
            metadata.setdefault("citation_source_ids", {}), "Compare the pages", emit,
        )

    h.keep_core_config(monkeypatch, {"rag.template": RAG_TEMPLATE})
    before = await parent_cites(URLS[0], "page 0")
    sent, _, _ = await h.run_entry(
        monkeypatch, "sub_agent", h.calling(("fetch_url", {"url": URLS[2]})),
        regular_tools=lambda: {"fetch_url": {**fetch_tool("page 2"), "type": "tool", "tool_id": "pages"}},
        parent_metadata=metadata, event_emitter=emit, settings={"rag.template": RAG_TEMPLATE},
        extra_models={"child": child},
    )
    after = await parent_cites(URLS[1], "page 1")

    assert {body["model"] for body in sent} == {"child"}
    child_results = [message["content"] for message in sent[-1]["messages"] if message["role"] == "tool"]
    assert child_results == ["page 2"]
    sources = [event["data"] for event in emitted if event["type"] == "source"]
    assert [(source["metadata"][0]["url"], source["citation_ids"]) for source in sources] == [
        (URLS[0], [1]), (URLS[2], [2]), (URLS[1], [3]),
    ]
    assert cited_numbers(before) == ["1"] and cited_numbers(after) == ["3"]


@pytest.mark.skipif(
    not hasattr(importlib.import_module("open_webui.utils.middleware"), "get_citation_ids"),
    reason="Core before 0.13.5 numbers no citation sources",
)
@pytest.mark.parametrize("child_cites", [False, True])
async def test_parallel_under_a_child_shows_numbered_sources_and_marks_up_only_for_a_citing_child(
    monkeypatch, child_cites
):
    from open_webui.utils.tools import get_async_tool_function_and_apply_extra_params

    child = {
        "id": "child", "owned_by": "openai",
        "info": {"meta": {"capabilities": {"citations": child_cites}}, "params": {}},
    }
    metadata = {**h.ENTRY_METADATA, "model": {"id": "chat", "owned_by": "openai", "info": {"meta": {}}}}
    emitted = []

    async def emit(event):
        emitted.append(copy.deepcopy(event))

    async def bound_tools(extra_params):
        return {
            "fetch_url": {**fetch_tool("page 0"), "type": "tool", "tool_id": "pages"},
            "run_tools_parallel": {
                "type": "tool", "tool_id": "regular",
                "spec": {"name": "run_tools_parallel", "parameters": {
                    "type": "object", "properties": {"tool_calls": {"type": "array"}},
                }},
                "callable": await get_async_tool_function_and_apply_extra_params(
                    parallel_tools.Tools().run_tools_parallel, extra_params
                ),
            },
        }

    sent, _, _ = await h.run_entry(
        monkeypatch, "sub_agent",
        h.calling(("run_tools_parallel", {"tool_calls": [{"name": "fetch_url", "args": {"url": URLS[0]}}]})),
        parent_metadata=metadata, event_emitter=emit, bound_tools=bound_tools,
        settings={"rag.template": RAG_TEMPLATE}, extra_models={"child": child},
    )

    sources = [event["data"] for event in emitted if event["type"] == "source"]
    assert [(source["metadata"][0]["url"], source["citation_ids"]) for source in sources] == [(URLS[0], [1])]
    [result] = json.loads(next(message["content"] for message in sent[-1]["messages"] if message["role"] == "tool"))[
        "results"
    ]
    assert result["result"] == "page 0"
    assert ("citation_context" in result) is child_cites
