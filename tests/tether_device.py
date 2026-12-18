"""The user's Tether device in tests: a socket on Core's real ``hub``, whose relay services are aiohttp apps."""

import asyncio
import time
from contextlib import AsyncExitStack, asynccontextmanager
from uuid import uuid4

from aiohttp.test_utils import TestClient, TestServer

WINDOW = 256 * 1024


@asynccontextmanager
async def tether_device(user_id, services, connections=(), name="Loop device"):
    """Yield the Tether device of *user_id*, present on Core's local hub as a device socket that has said hello.

    *services* maps each relay service the device offers to the ``aiohttp.web.Application`` behind it, and *connections*
    is the device's list of its own connections, as in its hello. The device's ``requests`` holds every request Core
    relayed to it, answered or not, as ``dict(service, method, path, query, headers, body)``, and its ``connection_id``
    is the device id of its ``tether://`` URLs. Requests still open when the block ends fail; then the device leaves
    the hub, its apps stop and its session row is revoked.
    """
    from open_webui.models.auth_sessions import AuthSessions
    from open_webui.routers.openai import get_tether_models
    from open_webui.utils import tether

    offered, declared = tether.get_services(list(services)), tether.get_connections(list(connections))
    async with AsyncExitStack() as stack:
        session = await AuthSessions.create(
            user_id=user_id, data={"name": "Tether"}, expires_at=int(time.time()) + 3600, refresh_token_id=str(uuid4()),
        )
        stack.push_async_callback(AuthSessions.revoke, session.id, user_id)
        stack.push_async_callback(get_tether_models.cache.clear)
        device = TetherDevice({}, tether)
        for service, app in services.items():
            device.clients[service] = await stack.enter_async_context(TestClient(TestServer(app)))
        device.connection_id = str(uuid4())
        device.connection = tether.Connection(device, {
            "connection": str(uuid4()), "worker": tether.hub.worker, "session": session.id, "user": user_id,
            "connection_id": device.connection_id, "name": name, "notifications": False, "window": WINDOW,
            "max_concurrent_streams": tether.get_max_concurrent_streams({}, WINDOW),
            "services": offered, "connections": declared,
        })
        stack.push_async_callback(device.connection.close)
        tether.hub.connections[device.connection.presence["connection"]] = device.connection
        stack.callback(tether.hub.connections.pop, device.connection.presence["connection"], None)
        device.listener = asyncio.create_task(device.listen())
        stack.push_async_callback(device.stop)
        await get_tether_models.cache.clear()
        yield device
    if device.errors:
        raise device.errors[0]


class TetherDevice:
    """The Tether client at the other end of the ``Connection`` Core holds: it is that connection's socket."""

    def __init__(self, clients, relay):
        self.clients, self.relay = clients, relay
        self.requests, self.errors = [], []
        self.connection = self.connection_id = self.listener = None
        self.frames = asyncio.Queue()
        self.pending, self.answers, self.sequences = {}, set(), {}
        self.lock = asyncio.Lock()

    async def send_bytes(self, frame):
        header, _ = self.relay.decode(frame)
        if header["type"] == "http-open":
            self.pending[header["stream"]] = {
                "service": header["service"], "method": header["method"], "path": header["path"],
                "query": header["query"], "headers": dict(header["headers"]), "body": b"",
            }
            self.requests.append(self.pending[header["stream"]])
        self.frames.put_nowait(frame)

    async def close(self, **_):
        pass

    async def listen(self):
        while True:
            header, data = self.relay.decode(await self.frames.get())
            stream, kind = header["stream"], header["type"]
            request = self.pending.get(stream)
            if kind == "ws-open":
                await self.reply(stream, "error", message="No WebSocket service")
            elif kind == "data" and request is not None:
                request["body"] += data
                await self.reply(stream, "window", bytes=len(data))
            elif kind == "end" and request is not None:
                del self.pending[stream]
                task = asyncio.create_task(self.answer(stream, request))
                self.answers.add(task)
                task.add_done_callback(self.answered)

    async def stop(self):
        """Stop listening and answering, and fail what Core still waits for, so it does not wait to reconnect."""
        self.listener.cancel()
        for task in self.answers:
            task.cancel()
        await asyncio.gather(self.listener, *self.answers, return_exceptions=True)
        for stream_id in list(self.connection.routes):
            stream = self.relay.hub.streams.get(stream_id)
            if stream:
                stream.fail("Tether device closed")

    def answered(self, task):
        self.answers.discard(task)
        if not task.cancelled() and (error := task.exception()):
            self.errors.append(error)

    async def answer(self, stream, request):
        """Send one relayed request to the app behind its service, and the app's reply back as relay frames."""
        try:
            target = request["path"] + (f"?{request['query']}" if request["query"] else "")
            response = await self.clients[request["service"]].request(
                request["method"], target, data=request["body"] or None, headers=request["headers"],
            )
            async with response:
                await self.reply(stream, "http-response", status=response.status, headers=dict(response.headers))
                body = await response.read()
            # Core accepts one relay window (256 KiB) of unread reply data; this device does not wait for credit.
            for offset in range(0, len(body), self.relay.CHUNK):
                await self.reply(stream, "data", body[offset : offset + self.relay.CHUNK])
            await self.reply(stream, "end")
        except Exception as error:
            await self.reply(stream, "error", message=str(error)[:500])
            raise
        finally:
            self.sequences.pop(stream, None)

    async def reply(self, stream, kind, data=b"", **fields):
        async with self.lock:
            sequence = self.sequences[stream] = self.sequences.get(stream, -1) + 1
            frame = self.relay.encode(dict(fields, type=kind, stream=stream, sequence=sequence), data)
            await self.relay.hub.returned(self.connection, *self.relay.decode(frame))
