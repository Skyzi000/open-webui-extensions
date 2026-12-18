"""Open Terminal for tests: the HTTP API Core's machine helpers call, recording the commands that reach it."""

import posixpath
from contextlib import asynccontextmanager
from types import SimpleNamespace

from aiohttp import web
from aiohttp.test_utils import TestServer

OPENAPI = {
    "openapi": "3.1.0",
    "info": {"title": "Open Terminal", "version": "1"},
    "paths": {"/execute": {"post": {
        "operationId": "run_command",
        "summary": "Run a shell command.",
        "requestBody": {"required": True, "content": {"application/json": {"schema": {
            "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"],
        }}}},
        "responses": {"200": {"description": "The command's output."}},
    }}},
}


def open_terminal(machine, commands, agents_md=None):
    """The Open Terminal of *machine*: its OpenAPI spec (one ``run_command``), its working directory and home, and
    *agents_md* as its home AGENTS.md. Each command lands in *commands* as ``(machine, user_id, command)``."""
    home = f"/home/{machine}"

    async def openapi(_):
        return web.json_response(OPENAPI)

    async def cwd(_):
        return web.json_response({"cwd": home, "home": home})

    async def read(request):
        if agents_md and request.query.get("path") == posixpath.join(home, "AGENTS.md"):
            return web.json_response({"content": agents_md})
        raise web.HTTPNotFound()

    async def execute(request):
        command = (await request.json())["command"]
        commands.append((machine, request.headers.get("X-User-Id"), command))
        return web.json_response({"output": f"{machine}:{command}"})

    app = web.Application()
    app.router.add_get("/openapi.json", openapi)
    app.router.add_get("/files/cwd", cwd)
    app.router.add_get("/files/read", read)
    app.router.add_post("/execute", execute)
    return app


@asynccontextmanager
async def terminal_server(**agents_md):
    """Serve on localhost the Open Terminal of each keyword's machine under ``/<machine>``, with the keyword's value
    as its home AGENTS.md; ``url(machine)`` is its address and ``commands`` the commands all of them received."""
    commands = []
    app = web.Application()
    for machine, content in agents_md.items():
        app.add_subapp(f"/{machine}", open_terminal(machine, commands, content))
    async with TestServer(app) as server:
        yield SimpleNamespace(url=lambda machine: str(server.make_url(f"/{machine}")), commands=commands)
