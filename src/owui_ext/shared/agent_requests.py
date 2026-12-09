"""Request assembly for nested agent loops in Open WebUI Core's order."""

from owui_ext.shared.inlet_filters import (
    apply_inlet_filters_if_enabled,
    finalize_model_request,
    isolate_request_state,
    isolate_tool_request,
)
from owui_ext.shared.prompt_utils import (
    _append_tool_server_prompts,
    apply_agent_tool_search,
    build_agent_tools_param,
)
from owui_ext.shared.skills import add_skills
from owui_ext.shared.tool_execution import (
    Any,
    ToolCallState,
    add_loop_tool_call_metadata,
    input_request_lock,
    model_reviews_approval,
    model_shows_tool_labels,
    set_approval_policy,
    tools_bound_to,
)

APPROVE_ONCE_PARAM = "__approve_agent_tool_calls_once__"
_INPUT_REQUESTS = frozenset({"confirmation", "input", "request:user_input", "request:elicitation"})


def strip_tool_search_manifest(messages: list) -> list:
    """Drop Core's Tool Search manifest from system messages, for requests sent without its tools."""
    try:
        from open_webui.utils.tool_search import strip_deferred_tools_manifest
    except ImportError:
        return messages

    def without_manifest(message):
        if not isinstance(message, dict) or message.get("role") != "system":
            return message
        content = message.get("content")
        if isinstance(content, str):
            return {**message, "content": strip_deferred_tools_manifest(content)}
        if isinstance(content, list):
            return {
                **message,
                "content": [
                    {**part, "text": strip_deferred_tools_manifest(part["text"])}
                    if isinstance(part, dict) and isinstance(part.get("text"), str)
                    else part
                    for part in content
                ],
            }
        return message

    return [without_manifest(message) for message in messages]


TOOL_REQUEST_KEYS = (
    "tools",
    "tool_choice",
    "functions",
    "function_call",
    "parallel_tool_calls",
)


def strip_tool_request_keys(body: dict) -> dict:
    """Copy *body* without its tools, tool selection or Tool Search manifest."""
    body = {key: value for key, value in body.items() if key not in TOOL_REQUEST_KEYS}
    if isinstance(body.get("messages"), list):
        body["messages"] = strip_tool_search_manifest(body["messages"])
    return body


def follow_core_session(event_call, core_metadata):
    """Return *event_call* sending with the browser session Core holds in *core_metadata*.

    Core 0.12.4+ points its chat metadata at the browser's new session when it
    reconnects during an input request; nested agents send from their own copies.
    Agents of a request send input requests in turn: Core 0.12.0+ times each from when it is sent, while the
    browser shows one at a time.
    """
    if (
        not callable(event_call)
        or not isinstance(core_metadata, dict)
        or isinstance(getattr(event_call, "core_metadata", None), dict)
    ):
        return event_call
    lock = input_request_lock(event_call)

    async def send(event_data):
        data = event_data.get("data") if isinstance(event_data, dict) else None
        # Core resumes an input request only when its data has no session_id.
        if isinstance(data, dict) and "session_id" in data:
            event_data = {**event_data, "data": {**data, "session_id": core_metadata.get("session_id")}}
        return await event_call(event_data)

    async def call(event_data):
        if isinstance(event_data, dict) and event_data.get("type") in _INPUT_REQUESTS:
            async with lock:
                return await send(event_data)
        return await send(event_data)

    call.core_metadata = core_metadata
    return call


def core_chat_completion(extra_params: dict):
    """Core's ``generate_chat_completion``, sent with the browser session Core holds now.

    Core calls a direct connection model through the session in the request's metadata.
    """
    from open_webui.utils.chat import generate_chat_completion

    core_metadata = getattr((extra_params or {}).get("__event_call__"), "core_metadata", None)
    if not isinstance(core_metadata, dict):
        return generate_chat_completion

    async def send(request, form_data, *args, **kwargs):
        state = getattr(request, "state", None)
        for metadata in (form_data.get("metadata"), getattr(state, "metadata", None)):
            if isinstance(metadata, dict) and "session_id" in metadata:
                metadata["session_id"] = core_metadata.get("session_id")
        return await generate_chat_completion(request, form_data, *args, **kwargs)

    return send


def core_final_answer_payload():
    """Core's ``final_answer_payload`` where it keeps the request's tools and turns their calls off (0.13.4+), or None."""
    try:
        from open_webui.utils.tool_calling import final_answer_payload
    except ImportError:
        return None
    probe = [{"type": "function", "function": {"name": "probe"}}]
    if final_answer_payload({"tools": probe, "messages": []}).get("tools") != probe:
        return None
    return final_answer_payload


def _is_forced_function_call(value) -> bool:
    if isinstance(value, dict):
        return bool(value.get("name"))
    if isinstance(value, str):
        return value not in {"auto", "none"}
    return False


def final_answer_form(final_answer_payload, form_data: dict, instruction: str) -> dict:
    """Shape *form_data* with Core's *final_answer_payload*, asking with *instruction* as the last user message."""
    if form_data.get("tools"):
        shaped = final_answer_payload(form_data)
        form_data = {key: value for key, value in form_data.items() if key not in ("tools", "tool_choice")}
        form_data.update({key: shaped[key] for key in ("tools", "tool_choice") if key in shaped})
        if not form_data.get("functions"):
            form_data.pop("function_call", None)
        elif _is_forced_function_call(form_data.get("function_call")):
            form_data["function_call"] = "none"
    else:
        form_data = strip_tool_request_keys(form_data)
        form_data["tool_choice"] = final_answer_payload(form_data)["tool_choice"]
    form_data["messages"] = [*form_data["messages"], {"role": "user", "content": instruction}]
    return form_data


def strip_empty_tool_request(form_data: dict, *, final_answer: bool) -> dict:
    if (
        not form_data.get("tools")
        and (final_answer or not form_data.get("functions"))
        and core_final_answer_payload() is not None
    ):
        return strip_tool_request_keys(form_data)
    return form_data


def own_metadata(metadata: dict) -> dict:
    """Copy inherited metadata so a nested request can change it without touching its parent."""
    import copy

    owned = {}
    for key, value in metadata.items():
        # Core keeps live objects (tool callables, MCP clients) in metadata.
        if key in ("tools", "mcp_clients"):
            owned[key] = dict(value) if isinstance(value, dict) else value
            continue
        if key == "citation_source_ids":
            owned[key] = value
            continue
        try:
            owned[key] = copy.deepcopy(value)
        except Exception:
            owned[key] = value
    return owned


class AgentRequests:
    """One agent loop's requests, assembled the way Core assembles a chat request.

    The loop's tools run on its own request and metadata: ``prepare`` binds them to
    both once, as Core binds a chat's tools when it loads them, so a direct call, a
    program and Parallel Tools all find the same bindings.

    ``prepare`` runs the inlet filters once with only the model's custom tools and no
    skills in the request, then adds the skills, Tool Search with the tools the filters
    left, and the tool prompts. Every
    request of the loop starts from that form and runs the request filters. Body,
    ``__metadata__`` and request state share one dict, and ``chat_request`` carries
    that state through the filters and every send.
    """

    def __init__(
        self,
        tools_dict: dict,
        extra_params: dict,
        custom_tools: list,
        always_loaded=(),
        *,
        display_labels: bool = False,
    ):
        metadata = extra_params.get("__metadata__")
        metadata = own_metadata(metadata) if isinstance(metadata, dict) else {}
        tool_request = isolate_tool_request(extra_params.get("__request__"))
        extra_params = {**extra_params, "__metadata__": metadata, "__request__": tool_request}
        self.tools_dict = tools_dict
        self.extra_params = extra_params
        self.metadata = metadata
        self.custom_tools = list(custom_tools)
        self.always_loaded = tuple(always_loaded)
        self.display_labels = display_labels
        self.base: dict = {}
        self.chat_request = None
        self.tool_state = ToolCallState(
            own_tools=frozenset(self.always_loaded),
            review_approval=not extra_params.get(APPROVE_ONCE_PARAM),
        )

    @property
    def tools_param(self) -> list | None:
        return self.base.get("tools")

    async def prepare(self, filter_pipeline, request, form_data: dict, skills: list[str]) -> list:
        """Run the loop's inlet filters once, add the parent's *skills*, and return the messages the loop starts from."""
        import copy

        self.chat_request = isolate_request_state(request, self.metadata)
        request = self.chat_request
        filter_params = self._filter_params()
        self.metadata.update(own_metadata(form_data.get("metadata") or {}))
        # Core's delegate_task accepts the sub-agent models of metadata["model"], the model the tools were loaded for.
        if (filter_pipeline or {}).get("model"):
            self.metadata.update(own_metadata({"model": filter_pipeline["model"]}))
        form_data["metadata"] = self.metadata
        if self.custom_tools:
            form_data["tools"] = self.custom_tools
        form_data = await apply_inlet_filters_if_enabled(
            filter_pipeline, request, form_data, filter_params
        )
        form_data["metadata"] = self.metadata
        form_data["messages"] = await add_skills(
            form_data["messages"], list(skills), self.tools_dict, request, self.extra_params
        )
        self.tools_dict = await tools_bound_to(
            self.tools_dict, self.extra_params, delegated=not self.tool_state.review_approval
        )
        self._sync_model_id(form_data)
        filter_tools = form_data.get("tools") or []
        (
            self.tools_dict,
            self.extra_params,
            deferred,
        ) = await apply_agent_tool_search(
            self.tools_dict, self.extra_params, self.always_loaded, filter_tools
        )
        review = self.tool_state.review_approval and await model_reviews_approval(self.metadata)
        labels = self.display_labels and await model_shows_tool_labels()
        if review or labels:
            self.tools_dict = add_loop_tool_call_metadata(
                self.tools_dict,
                self.always_loaded,
                self.metadata.get("tools") if deferred else None,
                approval=review,
                labels=labels,
                language=(self.metadata.get("variables") or {}).get("{{USER_LANGUAGE}}") or "English",
            )
        if not deferred:
            # As with Tool Search, leave out the tools the loop handles itself (a submission ends it).
            listed = {
                name: tool
                for name, tool in self.tools_dict.items()
                if name not in self.always_loaded
            }
            if listed:
                self.metadata["tools"] = listed
            else:
                self.metadata.pop("tools", None)
        tools = build_agent_tools_param(self.tools_dict, deferred, filter_tools)
        if tools:
            form_data["tools"] = tools
        else:
            form_data.pop("tools", None)
        form_data = _append_tool_server_prompts(form_data, self.extra_params)
        form_data["messages"] = await set_approval_policy(form_data["messages"], review)
        self.base = {
            key: value
            for key, value in form_data.items()
            if key not in ("messages", "metadata")
        }
        return copy.deepcopy(form_data["messages"])

    async def next_form(
        self,
        filter_pipeline,
        messages: list,
        tools: Any = ...,
        *,
        final_answer: bool = False,
    ) -> dict:
        """Return the loop's next request; ``tools`` replaces the loop's tools when given."""
        import copy

        form_data = {
            **copy.deepcopy(self.base),
            "messages": messages,
            "stream": False,
            "metadata": self.metadata,
        }
        if tools is not ...:
            choice = form_data.get("tool_choice")
            parallel = form_data.get("parallel_tool_calls")
            form_data = strip_tool_request_keys(form_data)
            if tools:
                form_data["tools"] = tools
                if parallel is not None:
                    form_data["parallel_tool_calls"] = parallel
                names = {(tool.get("function") or {}).get("name") for tool in tools}
                if isinstance(choice, str) or (
                    isinstance(choice, dict)
                    and ((choice.get("function") or {}).get("name") or choice.get("name"))
                    in names
                ):
                    form_data["tool_choice"] = choice
        form_data = await finalize_model_request(
            filter_pipeline,
            self.chat_request,
            form_data,
            self._filter_params(),
        )
        self._sync_model_id(form_data)
        return strip_empty_tool_request(form_data, final_answer=final_answer)

    async def final_form(self, filter_pipeline, messages: list, instruction: str) -> dict:
        """Return the loop's request for its final answer, without the loop's tools where Core's ``final_answer_payload`` drops them."""
        final_answer_payload = core_final_answer_payload()
        if final_answer_payload is None:
            return await self.next_form(
                filter_pipeline, [*messages, {"role": "user", "content": instruction}], tools=None
            )
        form_data = await self.next_form(
            filter_pipeline, messages, tools=... if self.tools_param else None, final_answer=True
        )
        return final_answer_form(final_answer_payload, form_data, instruction)

    def _filter_params(self) -> dict:
        return {
            **self.extra_params,
            "__metadata__": self.metadata,
        }

    def _sync_model_id(self, form_data: dict) -> None:
        if form_data.get("model"):
            self.metadata["model_id"] = form_data["model"]
