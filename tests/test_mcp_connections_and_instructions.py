import asyncio
import copy
from unittest.mock import AsyncMock

import pytest
from open_webui.utils import tools as core_tools
from open_webui.utils.mcp.client import MCPClient

import test_core_agent_loops as h

needs_core_connect = pytest.mark.skipif(
    not hasattr(core_tools, "connect_mcp_server"), reason="Core before 0.12.0 has no connect_mcp_server"
)
needs_concurrent_connect = pytest.mark.skipif(
    not hasattr(MCPClient, "run_session"), reason="Core before 0.12.5 connects MCP servers one at a time"
)


async def run_with_mcp(monkeypatch, *server_ids, **kwargs):
    connections = [
        {"type": "mcp", "info": {"id": name}, "url": name, "config": {"enable": True}}
        for name in dict.fromkeys(server_ids)
    ]
    monkeypatch.setattr(core_tools, "has_connection_access", AsyncMock(return_value=True))
    return await h.run_entry(
        monkeypatch,
        "sub_agent",
        h.answer,
        parent_metadata={**h.ENTRY_METADATA, "tool_ids": [f"server:mcp:{name}" for name in server_ids]},
        settings={"tool_server.connections": connections},
        **kwargs,
    )


class FakeMCPClient:
    instructions = None

    def __init__(self, *, server_name, **kwargs):
        self.server_name = server_name
        self.tool_definitions = {}

    async def list_tool_specs(self):
        return [{"name": "lookup", "description": "", "parameters": {"type": "object"}}]


@needs_core_connect
async def test_mcp_instructions_append_to_the_last_system_text_part(monkeypatch):
    parts = [
        {"type": "text", "text": "First fragment."},
        {"type": "text", "text": "Last fragment."},
        {"type": "image_url", "image_url": {"url": "https://example.invalid/diagram.png"}},
    ]
    later_system = {"role": "system", "content": "Separate system note."}

    def inlet(body):
        body["messages"][0]["content"] = parts
        body["messages"].append(later_system)
        return body

    class Client(FakeMCPClient):
        instructions = "Ask before writing."
        connect = AsyncMock()
        disconnect = AsyncMock()

    monkeypatch.setattr(core_tools, "MCPClient", Client)
    original = copy.deepcopy(parts)
    sent, _, _ = await run_with_mcp(monkeypatch, "docs", inlet=inlet)
    first, last = [message for message in sent[0]["messages"] if message["role"] == "system"]
    assert first["content"] == [
        original[0],
        {"type": "text", "text": 'Last fragment.\nMCP server "docs" instructions:\nAsk before writing.'},
        original[2],
    ]
    assert last == later_system
    assert parts == original


@needs_concurrent_connect
async def test_mcp_connections_overlap_and_offer_successful_tools_in_requested_order(monkeypatch):
    started = []
    finished = []
    closed = []
    all_started = asyncio.Event()
    fast_listed = asyncio.Event()
    emitter = AsyncMock()

    class Client(FakeMCPClient):
        async def connect(self, **kwargs):
            started.append(self.server_name)
            if len(started) == 3:
                all_started.set()
            await all_started.wait()

        async def list_tool_specs(self):
            if self.server_name == "slow":
                await fast_listed.wait()
            if self.server_name == "bad":
                raise RuntimeError("Listing failed")
            finished.append(self.server_name)
            if self.server_name == "fast":
                fast_listed.set()
            return await super().list_tool_specs()

        async def disconnect(self):
            closed.append(self.server_name)

    monkeypatch.setattr(core_tools, "MCPClient", Client)
    async with asyncio.timeout(5):
        sent, _, _ = await run_with_mcp(
            monkeypatch, "slow", "bad", "fast", "slow", event_emitter=emitter,
        )
    assert sorted(started) == ["bad", "fast", "slow"]
    assert finished == ["fast", "slow"]
    offered = [tool["function"]["name"] for tool in sent[0]["raw_tools"]]
    assert [name for name in offered if name.endswith("_lookup")] == ["slow_lookup", "fast_lookup"]
    assert sorted(closed) == ["bad", "fast", "slow"]
    emitter.assert_any_await({
        "type": "notification",
        "data": {"type": "warning", "content": "Could not load MCP tools from 'bad': Listing failed"},
    })


@needs_concurrent_connect
async def test_cancelling_mcp_load_closes_both_ready_and_pending_clients(monkeypatch):
    pending = asyncio.Event()
    connecting = []
    ready = asyncio.Event()
    closed = []

    class Client(FakeMCPClient):
        async def connect(self, **kwargs):
            if self.server_name != "ready":
                connecting.append(self.server_name)
                if len(connecting) == 2:
                    pending.set()
                await asyncio.Future()

        async def list_tool_specs(self):
            ready.set()
            return await super().list_tool_specs()

        async def disconnect(self):
            if self.server_name == "pending-slow":
                await asyncio.sleep(0.01)
            closed.append(self.server_name)

    monkeypatch.setattr(core_tools, "MCPClient", Client)
    load = asyncio.create_task(run_with_mcp(monkeypatch, "ready", "pending", "pending-slow"))
    try:
        async with asyncio.timeout(5):
            await ready.wait()
            await pending.wait()
    finally:
        load.cancel()
        [result] = await asyncio.gather(load, return_exceptions=True)
    assert isinstance(result, asyncio.CancelledError)
    assert sorted(closed) == ["pending", "pending-slow", "ready"]
