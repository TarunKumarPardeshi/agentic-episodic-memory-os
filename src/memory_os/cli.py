"""Zero-cost local interactive simulation for Agentic Episodic Memory OS."""

from datetime import datetime, timedelta, timezone

from .config import MemoryOSConfig
from .manager import AgentMemoryOS


def run_demo() -> None:
    print("=" * 72)
    print("AGENTIC EPISODIC MEMORY OS - ZERO-COST LOCAL SIMULATION")
    print("=" * 72)

    os_mem = AgentMemoryOS(MemoryOSConfig(db_path=":memory:", max_core_tokens=64, eviction_threshold=0.75))

    print("\n[1] Writing Core Working Memory blocks (budget: 64 tokens)...")
    os_mem.write_core_memory("persona", "You are Tarun's AI Architecture Assistant.", priority=1.0)
    report = os_mem.write_core_memory(
        "scratchpad",
        "Temporary stack trace from yesterday debug session that occupies lots of context tokens.",
        priority=0.2,
    )
    report2 = os_mem.write_core_memory(
        "active_goal",
        "Design zero-cost local memory persistence with conflict lineage and Ebbinghaus curves.",
        priority=0.95,
    )
    print(f"    Compaction Triggered: {report2.triggered} | Evicted: {report2.evicted_keys}")

    print("\n[2] Recording Episodic Events & Resolving Contradictions...")
    old_ts = datetime.now(timezone.utc) - timedelta(days=10)
    os_mem.append_episodic_event("sess-01", "user", "Tarun lives in Calgary.", importance=0.8, created_at=old_ts)
    os_mem.append_episodic_event("sess-02", "user", "Tarun relocated to Toronto.", importance=0.95)
    os_mem.append_episodic_event("sess-02", "user", "Tarun uses FastAPI and Docker.", importance=0.75)

    consol = os_mem.consolidate_episodic_memory()
    print(f"    Processed: {consol.events_processed} | Created: {consol.facts_created} | Superseded: {consol.facts_superseded}")

    print("\n[3] Hybrid Semantic Recall for 'Where does Tarun live?'...")
    recalled = os_mem.recall("Where does Tarun live?", top_k=2)
    for item in recalled:
        print(f"    -> [{item.score:.3f}] {item.statement} (retention={item.retention:.2f})")

    print("\n[4] Final Tier Statistics:")
    print("   ", os_mem.stats())
    print("=" * 72)


if __name__ == "__main__":
    run_demo()
