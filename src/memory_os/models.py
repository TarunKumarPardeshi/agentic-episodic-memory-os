"""Pydantic v2 schemas for Core, Episodic, and Semantic memory tiers."""

from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class MemoryTier(str, Enum):
    CORE = "core"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"


class CoreMemoryBlock(BaseModel):
    """Pinned working-memory slot held in the active LLM context window."""

    key: str
    content: str
    token_estimate: int = 0
    priority: float = Field(default=1.0, ge=0.0, le=1.0)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class EpisodicEvent(BaseModel):
    """Chronological conversation or tool-execution turn."""

    event_id: str
    session_id: str
    role: str
    content: str
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    consolidated: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SemanticFact(BaseModel):
    """Durable extracted fact with Ebbinghaus stability and lineage tracking."""

    fact_id: str
    subject: str
    predicate: str
    object_value: str
    statement: str
    importance: float = Field(default=0.7, ge=0.0, le=1.0)
    strength_hours: float = Field(default=72.0, gt=0.0)
    recall_count: int = 0
    superseded_by: Optional[str] = None
    last_accessed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class RecalledMemory(BaseModel):
    """Ranked hybrid retrieval result returned to the agent runtime."""

    fact_id: str
    statement: str
    score: float
    similarity: float
    retention: float
    importance: float
    recall_count: int


class CompactionReport(BaseModel):
    """Summary of automatic Working-Memory compaction / flush operations."""

    triggered: bool
    tokens_before: int
    tokens_after: int
    evicted_keys: List[str] = Field(default_factory=list)


class ConsolidationReport(BaseModel):
    """Result of promoting episodic turns into deduplicated semantic facts."""

    events_processed: int
    facts_created: int
    facts_superseded: int
    lineage_links: List[Dict[str, str]] = Field(default_factory=list)
