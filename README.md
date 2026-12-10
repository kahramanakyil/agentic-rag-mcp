# Agentic RAG + MCP (Grok Powered)

Modern, lightweight **Agentic RAG** system that uses **Grok** as the reasoning engine and exposes itself via **MCP** (Model Context Protocol).

Perfect for Grok for Builders portfolio.

## Architecture

```
User Query
    ↓
Researcher Agent  →  Retrieves relevant documents (local FAISS + embeddings)
    ↓
Analyst Agent     →  Uses Grok to generate grounded answer
    ↓
Final Answer + Agent Trace
```

Also available as an **MCP Server** so other agents (Grok, Claude, Cursor, etc.) can call it as a tool.

## Features

- Multi-agent pipeline (Researcher + Analyst)
- Local vector search (sentence-transformers + FAISS)
- Grok as the generation/reasoning model
- MCP server support
- Clean and extensible code

## Quick Start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Set your Grok API key
cp .env.example .env
# Edit .env and put your XAI_API_KEY

# 3. Run CLI demo
python main.py
```

## Run as MCP Server

```bash
python -m src.mcp_server.server
```

Then connect it from Cursor / Claude Desktop / Grok tools.

## Project Structure

```
agentic-rag-mcp/
├── src/
│   ├── agents/
│   │   ├── base.py
│   │   ├── researcher.py
│   │   ├── analyst.py
│   │   └── orchestrator.py
│   ├── mcp_server/
│   │   └── server.py
│   ├── rag.py
│   └── grok_client.py
├── data/                 # FAISS index (auto created)
├── main.py
├── requirements.txt
└── README.md
```

## Example

```
Soru: What is Grok for Builders?

CEVAP:
Grok for Builders is a program that gives selected developers free access to the Ultra plan...

--- Agent Trace ---
• Researcher: Retrieved 4 documents
• Analyst: Generated answer with Grok
```

---

Built for **Grok for Builders** application.
