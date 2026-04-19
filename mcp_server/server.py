"""
MCP (Model Context Protocol) server — exposes the AI agent's tools
so that any MCP-compatible client (Claude Desktop, Cursor, VS Code)
can call them directly.

MCP is a standardized protocol for connecting AI models to external tools.
Think of it like USB-C for AI integrations.

Run:
    python -m mcp_server.server

Then add to Claude Desktop config:
{
  "mcpServers": {
    "cmpy-assistant": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/path/to/azure-ai-assistant"
    }
  }
}
"""

import asyncio
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types
from rag.pipeline import RAGPipeline
from analytics.predict import predict_failure

app = Server("cmpy-equipment-assistant")
_rag = RAGPipeline()


@app.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="search_documentation",
            description=(
                "Search cmpy CVD equipment documentation. "
                "Use for error codes, maintenance procedures, safety rules, process recipes."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Technical question to answer"}
                },
                "required": ["question"],
            },
        ),
        types.Tool(
            name="predict_failure",
            description=(
                "Predict CVD reactor failure risk from current sensor readings. "
                "Returns LOW/MEDIUM/HIGH risk with recommended action."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "temperature_celsius": {"type": "number"},
                    "pressure_mtorr": {"type": "number"},
                    "gas_flow_sccm": {"type": "number"},
                    "hours_since_maintenance": {"type": "integer"},
                },
                "required": [
                    "temperature_celsius",
                    "pressure_mtorr",
                    "gas_flow_sccm",
                    "hours_since_maintenance",
                ],
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    if name == "search_documentation":
        result = _rag.ask(arguments["question"])
        text = f"{result.answer}\n\nSources: {', '.join(result.sources)}"

    elif name == "predict_failure":
        result = predict_failure(**arguments)
        text = (
            f"Risk: {result['risk']}\n"
            f"Probability: {result['probability']:.1%}\n"
            f"Action: {result['action']}"
        )
    else:
        text = f"Unknown tool: {name}"

    return [types.TextContent(type="text", text=text)]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
