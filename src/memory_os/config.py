"""Configuration settings for the Agentic Episodic Memory OS."""

from pydantic import BaseModel, Field


class MemoryOSConfig(BaseModel):
    """Runtime settings controlling context budgets, decay, and retrieval weights."""

    db_path: str = Field(default=":memory:", description="SQLite database path (:memory: for zero-cost ephemeral)")
    max_core_tokens: int = Field(default=512, ge=64, description="Token budget for pinned Core Working Memory")
    eviction_threshold: float = Field(default=0.85, ge=0.5, le=1.0, description="Core occupancy ratio triggering compaction")
    embedding_dim: int = Field(default=128, ge=32, description="Dimension of local zero-cost hash embeddings")
    default_memory_strength_hours: float = Field(default=72.0, gt=0.0, description="Base Ebbinghaus stability S in hours")
    reinforcement_multiplier: float = Field(default=1.45, ge=1.0, description="Stability multiplier on successful recall")
    similarity_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    retention_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    importance_weight: float = Field(default=0.20, ge=0.0, le=1.0)
