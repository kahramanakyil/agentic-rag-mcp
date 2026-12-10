"""
Quick CLI demo of the Agentic RAG system.
"""

from src.agents.orchestrator import AgenticOrchestrator


def main():
    print("🚀 Agentic RAG + Grok\n")
    orchestrator = AgenticOrchestrator()

    while True:
        query = input("\nSoru (çıkmak için q): ").strip()
        if query.lower() in ["q", "quit", "exit"]:
            break
        if not query:
            continue

        print("\n⏳ Agents çalışıyor...")
        result = orchestrator.run(query)

        print("\n" + "="*60)
        print("CEVAP:")
        print(result.get("answer", "Cevap üretilemedi."))
        print("\n--- Agent Trace ---")
        for step in result.get("agent_trace", []):
            print(f"• {step}")
        print("="*60)


if __name__ == "__main__":
    main()
