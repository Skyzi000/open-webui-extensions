"""Sub Agent's compaction summary takes the System Model params the way Core's context compaction does.

The summaries go through Open WebUI's real OpenAI and Ollama routers; only the provider behind them is faked.
"""

import importlib.util
import json
from unittest.mock import AsyncMock

import pytest
from open_webui.utils import payload

import test_core_agent_loops as h

CORE_APPLIES_PARAMS = hasattr(payload, "apply_params_to_form_data")
PARAMS_KEY = (
    "system_model.params"
    if importlib.util.find_spec("open_webui.routers.system_model") is not None
    else "task.model.params"
)
CONNECTIONS = {
    "openai.enable": True,
    "openai.api_base_urls": ["https://api.openai.com/v1", "https://llm.example/v1", "https://api.openai.com/v1"],
    "openai.api_keys": ["key", "key", "key"],
    "openai.api_configs": {"2": {"api_type": "responses"}},
    "ollama.enable": True,
    "ollama.base_urls": ["http://ollama.example"],
    "ollama.api_configs": {},
}
CONNECTION = {"api.openai.com": 0, "another provider": 1, "responses": 2}
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}}
RESPONSE_FORMAT = {"type": "json_schema", "json_schema": {"name": "a", "schema": SCHEMA}}


class ProviderResponse:
    status = 200
    ok = True
    closed = False

    def __init__(self, url):
        self.url = url
        self.headers = {"Content-Type": "application/json"}

    async def json(self, **_):
        if self.url.endswith("/responses"):
            return {"id": "r", "object": "response", "status": "completed", "output": [{
                "type": "message", "id": "m", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": "Summary.", "annotations": []}],
            }]}
        if self.url.endswith("/api/chat"):
            return {"model": "summarizer", "message": {"role": "assistant", "content": "Summary."}, "done": True}
        return {"id": "c", "object": "chat.completion", "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "Summary."}, "finish_reason": "stop"},
        ]}

    async def text(self):
        return json.dumps(await self.json())

    def raise_for_status(self):
        pass

    def close(self):
        self.closed = True

    def release(self):
        pass


class Provider:
    def __init__(self):
        self.requests = []

    async def request(self, method, url, data=None, **_):
        self.requests.append({"url": url, "body": json.loads(data)})
        return ProviderResponse(url)


async def run_with_summaries_to(monkeypatch, model_id, owned_by, loop_keys, params, connection="api.openai.com"):
    """Run a compacting sub-agent whose summaries go to model_id; return the loop's requests and what the provider got."""
    from open_webui.routers import ollama as core_ollama
    from open_webui.routers import openai as core_openai
    from open_webui.utils import chat

    provider = Provider()
    monkeypatch.setattr(core_openai, "get_session", AsyncMock(return_value=provider))
    monkeypatch.setattr(core_ollama, "get_session", AsyncMock(return_value=provider))
    if hasattr(core_openai, "get_tether_model"):
        monkeypatch.setattr(core_openai, "get_tether_model", AsyncMock(return_value=None))
    openai_router, ollama_router = core_openai.generate_chat_completion, chat.generate_ollama_chat_completion

    async def through_openai(*, request, **kwargs):
        request.app.state.OPENAI_MODELS = {model_id: {"id": model_id, "urlIdx": CONNECTION[connection]}}
        return await openai_router(request=request, **kwargs)

    async def through_ollama(*, request, **kwargs):
        request.app.state.OLLAMA_MODELS = {model_id: {"id": model_id, "urls": [0]}}
        return await ollama_router(request=request, **kwargs)

    monkeypatch.setattr(chat, "generate_ollama_chat_completion", through_ollama)
    results = []
    sent, _, _ = await h.run_entry(
        monkeypatch, "sub_agent", h.lookup_rounds_then_answer(4), regular_tools=h.big_lookup_tools,
        valves={**h.COMPACTION_VALVES, "COMPACTION_SUMMARY_MODEL": model_id},
        extra_models={model_id: {"id": model_id, "owned_by": owned_by, "info": {"meta": {}, "params": {}}}},
        inlet=lambda form_data: {**form_data, **loop_keys},
        settings={**CONNECTIONS, **({PARAMS_KEY: params} if params else {})},
        routed={model_id: through_openai}, results=results,
    )
    [result] = results
    assert json.loads(result).get("result") == json.dumps({"vote": "A", "reasoning": "done"})
    assert (len(sent), len(provider.requests)) == (5, 2)
    return sent, provider.requests


def token_limits(body):
    return {key: body[key] for key in ("max_tokens", "max_completion_tokens", "max_output_tokens") if key in body}


async def test_the_compaction_summary_carries_the_system_model_params_and_the_loop_does_not(monkeypatch):
    loop, summaries = await run_with_summaries_to(
        monkeypatch, "gpt-4o", "openai", {}, {"temperature": 0.123, "max_tokens": 321, "top_p": "", "seed": None},
    )

    for request in summaries:
        if CORE_APPLIES_PARAMS:
            assert (request["body"]["temperature"], request["body"]["max_tokens"]) == (0.123, 321)
            assert not {"top_p", "seed"} & set(request["body"])
        else:
            assert not {"temperature", "max_tokens"} & set(request["body"])
    for body in loop:
        assert body["temperature"] != 0.123 and "max_tokens" not in body["keys"]


async def test_the_system_model_params_win_over_the_loops_own_settings_in_the_summary(monkeypatch):
    loop, summaries = await run_with_summaries_to(monkeypatch, "gpt-4o", "openai", {"temperature": 0.9}, {"temperature": 0.123})

    assert {body["temperature"] for body in loop} == {0.9}
    assert {request["body"]["temperature"] for request in summaries} == {0.123 if CORE_APPLIES_PARAMS else 0.9}
    assert all(request["body"]["tools"] for request in summaries)


async def test_the_summary_resends_the_loops_tool_choice_and_parallel_tool_calls(monkeypatch):
    loop, summaries = await run_with_summaries_to(
        monkeypatch, "gpt-4o", "openai", {"tool_choice": "auto", "parallel_tool_calls": False}, {"temperature": 0.123},
    )

    assert {(body["tool_choice"], body["parallel_tool_calls"]) for body in loop} == {("auto", False)}
    assert {(r["body"]["tool_choice"], r["body"]["parallel_tool_calls"]) for r in summaries} == {("auto", False)}


@pytest.mark.parametrize(("system_choice", "sent_choice"), [("none", "none"), ("required", "none"), ("auto", "auto")])
async def test_the_system_models_own_tool_choice_wins_over_the_loops(monkeypatch, system_choice, sent_choice):
    _, summaries = await run_with_summaries_to(
        monkeypatch, "gpt-4o", "openai", {"tool_choice": "auto", "parallel_tool_calls": False},
        {"tool_choice": system_choice, "parallel_tool_calls": True},
    )

    for request in summaries:
        sent = (request["body"]["tool_choice"], request["body"]["parallel_tool_calls"])
        assert sent == ((sent_choice, True) if CORE_APPLIES_PARAMS else ("auto", False))


async def test_system_model_options_leave_the_loops_parallel_tool_calls_alone(monkeypatch):
    _, summaries = await run_with_summaries_to(
        monkeypatch, "gpt-4o", "openai", {"tool_choice": "auto", "parallel_tool_calls": False},
        {"custom_params": {"options": '{"parallel_tool_calls": true}'}},
    )

    for request in summaries:
        assert (request["body"]["tool_choice"], request["body"]["parallel_tool_calls"]) == ("auto", False)
        assert request["body"].get("options") == ({"parallel_tool_calls": True} if CORE_APPLIES_PARAMS else None)


async def test_the_system_model_params_cannot_make_the_summary_stream(monkeypatch):
    _, summaries = await run_with_summaries_to(
        monkeypatch, "gpt-4o", "openai", {}, {"temperature": 0.123, "custom_params": {"stream": "true"}},
    )

    assert {request["body"]["stream"] for request in summaries} == {False}


@pytest.mark.parametrize("connection", ["api.openai.com", "another provider"])
async def test_a_chat_model_summary_sends_the_system_model_token_limit(monkeypatch, connection):
    _, summaries = await run_with_summaries_to(
        monkeypatch, "gpt-4o", "openai", {"max_completion_tokens": 16}, {"max_tokens": 321}, connection,
    )

    for request in summaries:
        assert list(token_limits(request["body"]).values()) == [321 if CORE_APPLIES_PARAMS else 16]


@pytest.mark.parametrize("loop_key", ["max_tokens", "max_completion_tokens"])
async def test_a_reasoning_model_summary_sends_the_system_model_completion_token_limit(monkeypatch, loop_key):
    _, summaries = await run_with_summaries_to(monkeypatch, "o3", "openai", {loop_key: 16}, {"max_completion_tokens": 321})

    for request in summaries:
        assert token_limits(request["body"]) == {"max_completion_tokens": 321 if CORE_APPLIES_PARAMS else 16}


@pytest.mark.parametrize("loop_key", ["max_tokens", "max_completion_tokens"])
async def test_a_responses_summary_sends_the_system_model_output_token_limit(monkeypatch, loop_key):
    _, summaries = await run_with_summaries_to(
        monkeypatch, "gpt-4.1", "openai", {loop_key: 16}, {"max_output_tokens": 321}, "responses",
    )

    for request in summaries:
        assert request["url"].endswith("/responses")
        if CORE_APPLIES_PARAMS:
            assert token_limits(request["body"]) == {"max_output_tokens": 321}
        else:
            assert 321 not in token_limits(request["body"]).values()


async def test_a_responses_summary_sends_the_system_model_text_format(monkeypatch):
    _, summaries = await run_with_summaries_to(
        monkeypatch, "gpt-4.1", "openai", {"response_format": RESPONSE_FORMAT},
        {"custom_params": {"text": '{"format": {"type": "text"}}'}}, "responses",
    )

    for request in summaries:
        text_format = (request["body"].get("text") or {}).get("format")
        if CORE_APPLIES_PARAMS:
            assert text_format == {"type": "text"} and "response_format" not in request["body"]
        else:
            assert text_format != {"type": "text"}


async def test_an_explicitly_empty_text_setting_replaces_the_loops_response_format(monkeypatch):
    _, summaries = await run_with_summaries_to(
        monkeypatch, "gpt-4.1", "openai", {"response_format": RESPONSE_FORMAT, "temperature": 0.9},
        {"custom_params": {"text": "{}"}}, "responses",
    )

    for request in summaries:
        if CORE_APPLIES_PARAMS:
            assert request["body"]["text"] == {} and "temperature" not in request["body"]
        else:
            assert request["body"]["temperature"] == 0.9


async def test_an_explicitly_empty_logit_bias_replaces_the_loops(monkeypatch):
    _, summaries = await run_with_summaries_to(
        monkeypatch, "gpt-4o", "openai", {"logit_bias": {"42": -100}}, {"custom_params": {"logit_bias": "{}"}},
    )

    assert [request["body"].get("logit_bias") for request in summaries] == (
        [{}, {}] if CORE_APPLIES_PARAMS else [{"42": -100}, {"42": -100}]
    )


async def test_summaries_leave_the_system_model_settings_as_saved(monkeypatch):
    params = {"custom_params": {"prompt_cache_key": "123"}}

    _, summaries = await run_with_summaries_to(monkeypatch, "gpt-4o", "openai", {}, params)

    assert params == {"custom_params": {"prompt_cache_key": "123"}}
    assert len({json.dumps(request["body"].get("prompt_cache_key")) for request in summaries}) == 1


async def test_an_ollama_summary_predicts_as_many_tokens_as_the_system_model_says(monkeypatch):
    _, summaries = await run_with_summaries_to(monkeypatch, "summarizer", "ollama", {"max_tokens": 16}, {"num_predict": 321})

    for request in summaries:
        assert request["url"].endswith("/api/chat")
        predicted = (request["body"].get("options") or {}).get("num_predict")
        assert predicted == 321 if CORE_APPLIES_PARAMS else predicted != 321


async def test_an_ollama_summary_takes_the_system_model_format(monkeypatch):
    _, summaries = await run_with_summaries_to(
        monkeypatch, "summarizer", "ollama", {"response_format": RESPONSE_FORMAT}, {"format": "json"},
    )

    for request in summaries:
        if CORE_APPLIES_PARAMS:
            assert request["body"]["format"] == "json"
        else:
            assert request["body"].get("format") != "json"


async def test_an_ollama_summary_takes_the_system_model_temperature(monkeypatch):
    _, summaries = await run_with_summaries_to(monkeypatch, "summarizer", "ollama", {"temperature": 0.9}, {"temperature": 0.123})

    for request in summaries:
        temperature = (request["body"].get("options") or {}).get("temperature")
        assert temperature == 0.123 if CORE_APPLIES_PARAMS else temperature != 0.123


async def test_the_summary_still_runs_where_core_has_no_params_helper(monkeypatch):
    monkeypatch.delattr(payload, "apply_params_to_form_data", raising=False)

    _, summaries = await run_with_summaries_to(
        monkeypatch, "gpt-4o", "openai", {"temperature": 0.9}, {"temperature": 0.123, "max_tokens": 321},
    )

    for request in summaries:
        assert request["body"]["temperature"] == 0.9 and "max_tokens" not in request["body"]


@pytest.mark.parametrize("params", [None, {"custom_params": {}}, {"top_p": "", "seed": None}], ids=["none", "empty custom params", "unset"])
async def test_without_system_model_params_the_summary_resends_the_loops_last_request(monkeypatch, params):
    loop_keys = {"tool_choice": "auto", "parallel_tool_calls": False, "temperature": 0.9, "max_tokens": 50}
    sent, _, _ = await h.run_entry(
        monkeypatch, "sub_agent", h.lookup_rounds_then_answer(4), regular_tools=h.big_lookup_tools,
        valves=h.COMPACTION_VALVES, inlet=lambda form_data: {**form_data, **loop_keys},
        settings={PARAMS_KEY: params} if params is not None else None,
    )

    summaries = [i for i, body in enumerate(sent) if body["metadata"].get("task") == "sub_agent_summary"]
    assert summaries
    for i in summaries:
        assert sent[i]["body"] == {**sent[i - 1]["body"], "stream": False}


@pytest.mark.parametrize(("model_id", "owned_by"), [("gpt-4o", "openai"), ("summarizer", "ollama")])
async def test_empty_custom_params_send_the_same_summary_as_no_params(monkeypatch, model_id, owned_by):
    loop_keys = {"temperature": 0.9, "max_tokens": 16}

    _, plain = await run_with_summaries_to(monkeypatch, model_id, owned_by, loop_keys, None)
    _, empty = await run_with_summaries_to(monkeypatch, model_id, owned_by, loop_keys, {"custom_params": {}})

    assert [request["body"] for request in empty] == [request["body"] for request in plain]
