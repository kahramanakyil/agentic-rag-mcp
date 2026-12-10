"""
MCP Server for the Agentic RAG system.
Exposes tools so Grok / Claude / Cursor can use this RAG.
"""

import asyncio
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent
from src.agents.orchestrator import AgenticOrchestrator

app = Server("agentic-rag-mcp")
orchestrator = AgenticOrchestrator()


@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="ask_rag",
            description="Ask a question to the Agentic RAG system. It retrieves relevant documents and answers using Grok.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The question to ask"
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="search_documents",
            description="Only search the knowledge base and return relevant documents (no generation).",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "default": 4}
                },
                "required": ["query"]
            }
        )
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name == "ask_rag":
        query = arguments.get("query", "")
        result = orchestrator.run(query)
        answer = result.get("answer", "No answer generated.")
        trace = "\n".join(result.get("agent_trace", []))
        text = f"Answer:\n{answer}\n\n--- Agent Trace ---\n{trace}"
        return [TextContent(type="text", text=text)]

    elif name == "search_documents":
        query = arguments.get("query", "")
        top_k = arguments.get("top_k", 4)
        results = orchestrator.rag.search(query, top_k=top_k)
        text = "\n\n".join([f"[{i+1}] {r['text']}" for i, r in enumerate(results)])
        return [TextContent(type="text", text=text or "No documents found.")]

    return [TextContent(type="text", text=f"Unknown tool: {name}")]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
