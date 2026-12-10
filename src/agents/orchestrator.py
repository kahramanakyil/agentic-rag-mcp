from typing import Dict, Any
from .researcher import ResearcherAgent
from .analyst import AnalystAgent
from src.rag import SimpleRAG
from src.grok_client import GrokClient


class AgenticOrchestrator:
    """
    Simple multi-agent pipeline:
    1. Researcher → retrieves context
    2. Analyst → uses Grok to answer
    """

    def __init__(self):
        self.rag = SimpleRAG()
        self.grok = GrokClient()
        self.researcher = ResearcherAgent(self.rag)
        self.analyst = AnalystAgent(self.grok)

        # Load or create sample knowledge
        if not self.rag.load():
            self._load_sample_docs()

    def _load_sample_docs(self):
        docs = [
            "Grok is an AI developed by xAI. It aims to be maximally truth-seeking.",
            "Grok for Builders gives selected developers free Ultra access ($200/month value).",
            "RAG (Retrieval-Augmented Generation) reduces hallucinations by grounding answers in documents.",
            "MCP (Model Context Protocol) allows AI agents to use external tools and data sources.",
            "Agentic systems use multiple specialized agents that collaborate to solve complex tasks.",
            "FAISS is a high-performance library for vector similarity search.",
            "xAI was founded by Elon Musk with the mission to understand the universe.",
            "An agentic RAG system typically has a researcher agent and a synthesizer/analyst agent."
        ]
        self.rag.add_documents(docs)
        self.rag.save()

    def run(self, query: str) -> Dict[str, Any]:
        state = {
            "query": query,
            "agent_trace": []
        }

        # Step 1: Research
        state = self.researcher.run(state)

        # Step 2: Analyze with Grok
        state = self.analyst.run(state)

        return state
