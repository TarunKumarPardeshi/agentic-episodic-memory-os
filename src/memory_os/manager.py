"""Hierarchical Agentic Memory OS orchestrator."""

import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

from .config import MemoryOSConfig
from .decay import compute_retention, extract_spo_triple
from .embeddings import LocalHashEmbedder, cosine_similarity, estimate_tokens, jaccard_overlap
from .models import (
    CompactionReport,
    ConsolidationReport,
    CoreMemoryBlock,
    EpisodicEvent,
    RecalledMemory,
    SemanticFact,
)
from .storage import SQLiteMemoryStore


class AgentMemoryOS:
    """Manages Working, Episodic, and Semantic tiers with automatic compaction and decay."""

    def __init__(self, config: Optional[MemoryOSConfig] = None) -> None:
        self.config = config or MemoryOSConfig()
        self.store = SQLiteMemoryStore(self.config.db_path)
        self.embedder = LocalHashEmbedder(dim=self.config.embedding_dim)

    def write_core_memory(
        self,
        key: str,
        content: str,
        priority: float = 0.8,
        auto_compact: bool = True,
    ) -> CompactionReport:
        """Pin or update a Working Memory block, compacting low-priority blocks if over budget."""
        block = CoreMemoryBlock(
            key=key,
            content=content,
            token_estimate=estimate_tokens(content),
            priority=priority,
        )
        self.store.upsert_core_block(block)
        if auto_compact:
            return self.compact_core_memory()

        total = sum(b.token_estimate for b in self.store.list_core_blocks())
        return CompactionReport(triggered=False, tokens_before=total, tokens_after=total)

    def compact_core_memory(self) -> CompactionReport:
        """Evict lowest-priority core blocks into semantic memory when occupancy exceeds threshold."""
        blocks = self.store.list_core_blocks()
        tokens_before = sum(b.token_estimate for b in blocks)
        trigger_tokens = int(self.config.max_core_tokens * self.config.eviction_threshold)

        if tokens_before <= trigger_tokens:
            return CompactionReport(
                triggered=False,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
            )

        # Sort lowest priority and oldest first for eviction while preserving at least one top block
        evict_candidates = sorted(blocks, key=lambda b: (b.priority, b.updated_at))
        evicted_keys: List[str] = []
        current_tokens = tokens_before

        for candidate in evict_candidates:
            if current_tokens <= trigger_tokens or len(evicted_keys) >= len(blocks) - 1:
                break
            self._promote_statement_to_semantic(
                statement=f"[{candidate.key}] {candidate.content}",
                importance=min(0.9, max(0.4, candidate.priority)),
            )
            self.store.delete_core_block(candidate.key)
            evicted_keys.append(candidate.key)
            current_tokens -= candidate.token_estimate

        return CompactionReport(
            triggered=bool(evicted_keys),
            tokens_before=tokens_before,
            tokens_after=current_tokens,
            evicted_keys=evicted_keys,
        )

    def append_episodic_event(
        self,
        session_id: str,
        role: str,
        content: str,
        importance: float = 0.6,
        created_at: Optional[datetime] = None,
    ) -> EpisodicEvent:
        """Record a chronological interaction turn in the Episodic buffer."""
        event = EpisodicEvent(
            event_id=f"ep-{uuid.uuid4().hex[:10]}",
            session_id=session_id,
            role=role,
            content=content,
            importance=importance,
            created_at=created_at or datetime.now(timezone.utc),
        )
        self.store.insert_episodic_event(event)
        return event

    def consolidate_episodic_memory(self, session_id: Optional[str] = None) -> ConsolidationReport:
        """Promote unconsolidated episodic events into deduplicated semantic facts."""
        events = self.store.list_unconsolidated_events(session_id=session_id)
        facts_created = 0
        facts_superseded = 0
        lineage_links: List[Dict[str, str]] = []

        for ev in events:
            created, superseded_id, new_id = self._promote_statement_to_semantic(
                statement=ev.content,
                importance=ev.importance,
                timestamp=ev.created_at,
            )
            if created:
                facts_created += 1
            if superseded_id and new_id:
                facts_superseded += 1
                lineage_links.append({"superseded_fact_id": superseded_id, "new_fact_id": new_id})

        self.store.mark_events_consolidated([e.event_id for e in events])
        return ConsolidationReport(
            events_processed=len(events),
            facts_created=facts_created,
            facts_superseded=facts_superseded,
            lineage_links=lineage_links,
        )

    def _promote_statement_to_semantic(
        self,
        statement: str,
        importance: float,
        timestamp: Optional[datetime] = None,
    ) -> tuple[bool, Optional[str], Optional[str]]:
        subj, pred, obj = extract_spo_triple(statement)
        now = timestamp or datetime.now(timezone.utc)

        superseded_id: Optional[str] = None
        if pred != "assertion":
            existing = self.store.find_active_facts_by_sp(subj, pred)
            for old in existing:
                if old.object_value.strip().lower() == obj.strip().lower():
                    # Reinforce identical fact instead of duplicating
                    new_strength = old.strength_hours * self.config.reinforcement_multiplier
                    self.store.reinforce_fact(old.fact_id, new_strength, now)
                    return False, None, None
                superseded_id = old.fact_id

        fact = SemanticFact(
            fact_id=f"fact-{uuid.uuid4().hex[:10]}",
            subject=subj,
            predicate=pred,
            object_value=obj,
            statement=statement.strip(),
            importance=importance,
            strength_hours=self.config.default_memory_strength_hours,
            last_accessed_at=now,
            created_at=now,
        )
        self.store.insert_semantic_fact(fact)

        if superseded_id:
            self.store.mark_fact_superseded(superseded_id, fact.fact_id)

        return True, superseded_id, fact.fact_id

    def recall(
        self,
        query: str,
        top_k: int = 5,
        now: Optional[datetime] = None,
        reinforce: bool = True,
    ) -> List[RecalledMemory]:
        """Retrieve ranked semantic memories combining hybrid similarity, decay, and importance."""
        current_time = now or datetime.now(timezone.utc)
        q_vec = self.embedder.embed(query)
        active_facts = self.store.list_semantic_facts(include_superseded=False)

        scored: List[RecalledMemory] = []
        for fact in active_facts:
            f_vec = self.embedder.embed(fact.statement)
            dense_sim = cosine_similarity(q_vec, f_vec)
            lex_sim = jaccard_overlap(query, fact.statement)
            hybrid_sim = 0.65 * dense_sim + 0.35 * lex_sim

            retention = compute_retention(
                last_accessed_at=fact.last_accessed_at,
                strength_hours=fact.strength_hours,
                now=current_time,
            )

            total_score = (
                self.config.similarity_weight * hybrid_sim
                + self.config.retention_weight * retention
                + self.config.importance_weight * fact.importance
            )

            scored.append(
                RecalledMemory(
                    fact_id=fact.fact_id,
                    statement=fact.statement,
                    score=round(total_score, 4),
                    similarity=round(hybrid_sim, 4),
                    retention=round(retention, 4),
                    importance=round(fact.importance, 4),
                    recall_count=fact.recall_count,
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)
        top_results = scored[:top_k]

        if reinforce:
            fact_map = {f.fact_id: f for f in active_facts}
            for item in top_results:
                if item.similarity > 0.05:
                    f = fact_map[item.fact_id]
                    boosted_strength = f.strength_hours * self.config.reinforcement_multiplier
                    self.store.reinforce_fact(f.fact_id, boosted_strength, current_time)
                    item.recall_count += 1

        return top_results

    def build_system_prompt(self, query: str, top_k: int = 3) -> str:
        """Assemble Core RAM + top recalled Semantic facts for the next LLM prompt."""
        core_blocks = self.store.list_core_blocks()
        recalled = self.recall(query=query, top_k=top_k)

        sections = ["=== CORE WORKING MEMORY ==="]
        for b in core_blocks:
            sections.append(f"[{b.key}] {b.content}")

        sections.append("\n=== RECALLED SEMANTIC MEMORY ===")
        for item in recalled:
            sections.append(
                f"- ({item.score:.3f} | R={item.retention:.2f}) {item.statement}"
            )
        return "\n".join(sections)

    def stats(self) -> Dict[str, int]:
        """Return current counts across Core, Episodic, and Semantic tiers."""
        core_blocks = self.store.list_core_blocks()
        active_facts = self.store.list_semantic_facts(include_superseded=False)
        all_facts = self.store.list_semantic_facts(include_superseded=True)
        return {
            "core_blocks": len(core_blocks),
            "core_tokens": sum(b.token_estimate for b in core_blocks),
            "episodic_events": self.store.count_episodic_events(),
            "active_semantic_facts": len(active_facts),
            "superseded_facts": len(all_facts) - len(active_facts),
        }
