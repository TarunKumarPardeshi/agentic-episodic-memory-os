"""FastAPI control-plane microservice for Agentic Episodic Memory OS."""

from typing import Dict, List, Optional
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .config import MemoryOSConfig
from .manager import AgentMemoryOS
from .models import CompactionReport, ConsolidationReport, RecalledMemory

app = FastAPI(
    title="Agentic Episodic Memory OS",
    description="MemGPT-inspired tiered memory OS with Ebbinghaus decay and contradiction lineage.",
    version="1.0.0",
)

memory_os = AgentMemoryOS(MemoryOSConfig(db_path=":memory:"))


class CoreWriteRequest(BaseModel):
    key: str
    content: str
    priority: float = Field(default=0.8, ge=0.0, le=1.0)


class EpisodicAppendRequest(BaseModel):
    session_id: str
    role: str = "user"
    content: str
    importance: float = Field(default=0.6, ge=0.0, le=1.0)


class RecallRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=20)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "healthy", "engine": "agentic-episodic-memory-os"}


@app.post("/v1/memory/core", response_model=CompactionReport)
def upsert_core_memory(req: CoreWriteRequest) -> CompactionReport:
    return memory_os.write_core_memory(
        key=req.key,
        content=req.content,
        priority=req.priority,
    )


@app.post("/v1/memory/episodic")
def add_episodic_turn(req: EpisodicAppendRequest) -> Dict[str, str]:
    event = memory_os.append_episodic_event(
        session_id=req.session_id,
        role=req.role,
        content=req.content,
        importance=req.importance,
    )
    return {"event_id": event.event_id, "session_id": event.session_id}


@app.post("/v1/memory/consolidate", response_model=ConsolidationReport)
def consolidate(session_id: Optional[str] = None) -> ConsolidationReport:
    return memory_os.consolidate_episodic_memory(session_id=session_id)


@app.post("/v1/memory/recall", response_model=List[RecalledMemory])
def recall_memories(req: RecallRequest) -> List[RecalledMemory]:
    return memory_os.recall(query=req.query, top_k=req.top_k)


@app.get("/v1/memory/stats")
def get_stats() -> Dict[str, int]:
    return memory_os.stats()
