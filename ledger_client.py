"""A small synchronous wrapper around an MCP client for the loan-ledger server.

The pipeline and the chat agent call tools THROUGH MCP (not by importing the functions), so they use the
server exactly as Claude Desktop or any other app would. In-memory transport: same process, no subprocess,
which also works on Streamlit Cloud.
"""

import json

import anyio
from mcp.client.client import Client

import ledger_server


class Ledger:
    def __init__(self, server=ledger_server.mcp, allowed: list[str] | None = None):
        self.server = server
        self.allowed = allowed            # None = every tool (the pipeline); a list = an allowlist (the chat agent)
        self.calls: list[str] = []        # every tool call, in order (tests and evals check data minimisation)

    def call(self, name: str, **args) -> dict:
        if self.allowed is not None and name not in self.allowed:
            return {"error": f"Tool {name} is not available to this app."}
        self.calls.append(name)

        async def go():
            async with Client(self.server) as client:
                result = await client.call_tool(name, args)
                return json.loads(result.content[0].text)
        return anyio.run(go)

    def resource(self, uri: str):
        async def go():
            async with Client(self.server) as client:
                return json.loads((await client.read_resource(uri)).contents[0].text)
        return anyio.run(go)
