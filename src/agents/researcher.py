from typing import Dict, Any
from .base import BaseAgent
from src.rag import SimpleRAG


class ResearcherAgent(BaseAgent):
    """Retrieves relevant context from the knowledge base."""

    def __init__(self, rag: SimpleRAG):
        super().__init__("Researcher")
        self.rag = rag

    def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        query = state.get("query", "")
        results = self.rag.search(query, top_k=4)

        context_parts = []
        for i, r in enumerate(results, 1):
            context_parts.append(f"[{i}] {r['text']}")

        state["context"] = "\n\n".join(context_parts)
        state["retrieved_docs"] = results
        state["agent_trace"] = state.get("agent_trace", []) + [f"{self.name}: Retrieved {len(results)} documents"]
        return state
