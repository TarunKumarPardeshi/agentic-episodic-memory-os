"""Unit and integration tests for Agentic Episodic Memory OS."""

from datetime import datetime, timedelta, timezone
from fastapi.testclient import TestClient

from src.memory_os.api import app
from src.memory_os.config import MemoryOSConfig
from src.memory_os.decay import compute_retention
from src.memory_os.manager import AgentMemoryOS


def test_core_working_memory_compaction_eviction():
    """Core RAM automatically evicts low-priority blocks into Semantic tier when over budget."""
    mem = AgentMemoryOS(MemoryOSConfig(db_path=":memory:", max_core_tokens=64, eviction_threshold=0.8))

    mem.write_core_memory("persona", "Senior AI Architect.", priority=1.0)
    mem.write_core_memory(
        "temp_debug_log",
        "Very long temporary stack trace output consuming excessive core memory context tokens for debugging purposes only " * 3,
        priority=0.1,
    )

    stats = mem.stats()
    assert stats["active_semantic_facts"] >= 1
    assert any("temp_debug_log" in f.statement for f in mem.store.list_semantic_facts())


def test_contradiction_superseding_lineage():
    """Conflicting episodic facts automatically supersede outdated active facts while keeping lineage."""
    mem = AgentMemoryOS(MemoryOSConfig(db_path=":memory:"))
    t0 = datetime.now(timezone.utc) - timedelta(days=5)
    t1 = datetime.now(timezone.utc)

    mem.append_episodic_event("s1", "user", "Tarun lives in Calgary.", importance=0.8, created_at=t0)
    mem.append_episodic_event("s2", "user", "Tarun relocated to Toronto.", importance=0.95, created_at=t1)

    report = mem.consolidate_episodic_memory()
    assert report.events_processed == 2
    assert report.facts_created == 2
    assert report.facts_superseded == 1

    active_facts = mem.store.list_semantic_facts(include_superseded=False)
    assert len(active_facts) == 1
    assert "Toronto" in active_facts[0].statement

    all_facts = mem.store.list_semantic_facts(include_superseded=True)
    assert len(all_facts) == 2


def test_ebbinghaus_decay_and_reinforcement():
    """Recent/recalled facts retain higher Ebbinghaus retention than stale unreinforced facts."""
    now = datetime.now(timezone.utc)
    recent_r = compute_retention(now - timedelta(hours=2), strength_hours=72.0, now=now)
    stale_r = compute_retention(now - timedelta(days=14), strength_hours=72.0, now=now)

    assert recent_r > 0.95
    assert stale_r < 0.05

    mem = AgentMemoryOS(MemoryOSConfig(db_path=":memory:"))
    mem.append_episodic_event("s1", "user", "Tarun uses Python FastAPI for gateways.", importance=0.9)
    mem.consolidate_episodic_memory()

    recalled = mem.recall("What framework does Tarun use for gateways?", top_k=1)
    assert len(recalled) == 1
    assert recalled[0].recall_count == 1
    assert "FastAPI" in recalled[0].statement


def test_fastapi_memory_lifecycle():
    """Verify full REST API lifecycle using FastAPI TestClient at zero cost."""
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    core_resp = client.post(
        "/v1/memory/core",
        json={"key": "persona", "content": "Production GenAI Platform Engineer", "priority": 1.0},
    )
    assert core_resp.status_code == 200

    ep_resp = client.post(
        "/v1/memory/episodic",
        json={"session_id": "api-sess", "role": "user", "content": "Tarun works at Enterprise AI Labs.", "importance": 0.9},
    )
    assert ep_resp.status_code == 200

    cons_resp = client.post("/v1/memory/consolidate?session_id=api-sess")
    assert cons_resp.status_code == 200
    assert cons_resp.json()["facts_created"] == 1

    rec_resp = client.post("/v1/memory/recall", json={"query": "Where does Tarun work?", "top_k": 3})
    assert rec_resp.status_code == 200
    assert any("Enterprise AI Labs" in r["statement"] for r in rec_resp.json())
