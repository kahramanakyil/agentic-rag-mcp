from typing import Dict, Any
from .base import BaseAgent
from src.grok_client import GrokClient


class AnalystAgent(BaseAgent):
    """Uses Grok to synthesize a final answer from retrieved context."""

    def __init__(self, grok: GrokClient):
        super().__init__("Analyst")
        self.grok = grok

    def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        query = state.get("query", "")
        context = state.get("context", "No relevant context found.")

        system_prompt = (
            "You are a helpful AI analyst. Answer the user's question using ONLY the provided context. "
            "If the context is insufficient, say so clearly. Be concise and accurate."
        )

        user_prompt = f"""Context:
{context}

Question: {query}

Answer:"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        answer = self.grok.chat(messages)
        state["answer"] = answer
        state["agent_trace"] = state.get("agent_trace", []) + [f"{self.name}: Generated answer with Grok"]
        return state
