# Agentic Episodic Memory OS 🧠⚡

> **MemGPT-Inspired Hierarchical Long-Term Agent Memory OS** — Tiered Working RAM, Episodic Consolidation, Ebbinghaus Temporal Decay & Contradiction Lineage with **Zero Paid API Dependencies**.

[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://sqlite.org/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

---

## 🎯 Why This Project Exists

Standard RAG agents suffer from **context bloat**, **stale conflicting facts** (e.g., retrieving both old and new user locations), and **no forgetting mechanism**.  
**Agentic Episodic Memory OS** treats LLM context like an operating system's memory hierarchy:

1. **Tier 1 — Core Working Memory (Pinned RAM):** Fixed token-budget system context with automated priority eviction when occupancy crosses `85%`.
2. **Tier 2 — Episodic Ring Buffer:** Chronological session-level interaction logs persisted locally in SQLite.
3. **Tier 3 — Semantic Fact Store & Contradiction Lineage:** Consolidates episodic logs into `(Subject, Predicate, Object)` facts, **automatically superseding stale contradictory truths** (`superseded_by` audit pointer) while boosting reinforced facts.
4. **Ebbinghaus Forgetting Curve:** Computes retention $R = e^{-t / S}$ where stability $S$ grows dynamically on recall.
5. **100% Zero-Cost Hybrid Retrieval:** Combines local feature-hashed dense cosine similarity with lexical Jaccard overlap, temporal retention, and importance scoring—no external embedding API required.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    Agent["🤖 Autonomous Agent Turn"] --> CoreCheck{"Core RAM > 85%?"}
    CoreCheck -- "Yes" --> Evict["♻️ Evict Lowest-Priority Block\nto Semantic Store"]
    CoreCheck -- "No" --> EpBuf["📝 Episodic Buffer (SQLite)"]
    EpBuf --> Consolidator["⚙️ Episodic-to-Semantic\nConsolidator"]
    Consolidator --> SPO["🔍 SPO Triple Extractor"]
    SPO --> Conflict{"Contradicts Active\nSubject+Predicate?"}
    Conflict -- "Yes" --> Supersede["🔗 Link superseded_by\nPreserve Lineage"]
    Conflict -- "No" --> Reinforce["📈 Insert or Boost\nStability S"]
    Query["❓ Hybrid Recall Query"] --> Scorer["⚖️ Rank = 0.55·Sim + 0.25·R(t) + 0.20·Imp"]
    Supersede --> Scorer
    Reinforce --> Scorer
```

---

## ⚡ Zero-Cost Quickstart

```bash
git clone https://github.com/TarunKumarPardeshi/agentic-episodic-memory-os.git
cd agentic-episodic-memory-os
pip install -r requirements.txt

# Run the local interactive simulation ($0 API cost)
python -m src.memory_os.cli

# Run the automated test suite
pytest -v
```

### Start FastAPI Control Plane
```bash
uvicorn src.memory_os.api:app --reload --port 8000
```

---

## 📂 Project Structure

```text
agentic-episodic-memory-os/
├── src/memory_os/
│   ├── api.py          # FastAPI REST endpoints for memory tiers
│   ├── cli.py          # Interactive zero-cost simulation
│   ├── config.py       # Token budgets, decay & retrieval weights
│   ├── decay.py        # Ebbinghaus retention & SPO conflict detection
│   ├── embeddings.py   # Deterministic local feature-hashing embedder
│   ├── manager.py      # Hierarchical MemoryOS orchestrator
│   ├── models.py       # Pydantic V2 schemas
│   └── storage.py      # SQLite 3-tier persistence & lineage tracking
├── tests/
│   └── test_memory_os.py
├── Dockerfile
├── docker-compose.yml
├── pytest.ini
└── requirements.txt
```
