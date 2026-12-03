"""Zero-cost SQLite persistence backend for all three memory tiers."""

import sqlite3
from datetime import datetime
from typing import List, Optional

from .models import CoreMemoryBlock, EpisodicEvent, SemanticFact


class SQLiteMemoryStore:
    """Thread-safe local SQLite store backing Core, Episodic, and Semantic tiers."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS core_memory (
                    key TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    token_estimate INTEGER NOT NULL,
                    priority REAL NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodic_events (
                    event_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    importance REAL NOT NULL,
                    consolidated INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_facts (
                    fact_id TEXT PRIMARY KEY,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    object_value TEXT NOT NULL,
                    statement TEXT NOT NULL,
                    importance REAL NOT NULL,
                    strength_hours REAL NOT NULL,
                    recall_count INTEGER NOT NULL DEFAULT 0,
                    superseded_by TEXT,
                    last_accessed_at TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def upsert_core_block(self, block: CoreMemoryBlock) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO core_memory (key, content, token_estimate, priority, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    content = excluded.content,
                    token_estimate = excluded.token_estimate,
                    priority = excluded.priority,
                    updated_at = excluded.updated_at
                """,
                (
                    block.key,
                    block.content,
                    block.token_estimate,
                    block.priority,
                    block.updated_at.isoformat(),
                ),
            )

    def list_core_blocks(self) -> List[CoreMemoryBlock]:
        rows = self.conn.execute(
            "SELECT * FROM core_memory ORDER BY priority DESC, updated_at DESC"
        ).fetchall()
        return [
            CoreMemoryBlock(
                key=r["key"],
                content=r["content"],
                token_estimate=r["token_estimate"],
                priority=r["priority"],
                updated_at=datetime.fromisoformat(r["updated_at"]),
            )
            for r in rows
        ]

    def delete_core_block(self, key: str) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM core_memory WHERE key = ?", (key,))

    def insert_episodic_event(self, event: EpisodicEvent) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO episodic_events
                    (event_id, session_id, role, content, importance, consolidated, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.session_id,
                    event.role,
                    event.content,
                    event.importance,
                    1 if event.consolidated else 0,
                    event.created_at.isoformat(),
                ),
            )

    def list_unconsolidated_events(self, session_id: Optional[str] = None) -> List[EpisodicEvent]:
        if session_id:
            rows = self.conn.execute(
                "SELECT * FROM episodic_events WHERE consolidated = 0 AND session_id = ? ORDER BY created_at ASC",
                (session_id,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM episodic_events WHERE consolidated = 0 ORDER BY created_at ASC"
            ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def count_episodic_events(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM episodic_events").fetchone()[0])

    def mark_events_consolidated(self, event_ids: List[str]) -> None:
        if not event_ids:
            return
        placeholders = ",".join("?" for _ in event_ids)
        with self.conn:
            self.conn.execute(
                f"UPDATE episodic_events SET consolidated = 1 WHERE event_id IN ({placeholders})",
                event_ids,
            )

    def insert_semantic_fact(self, fact: SemanticFact) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO semantic_facts
                    (fact_id, subject, predicate, object_value, statement, importance,
                     strength_hours, recall_count, superseded_by, last_accessed_at, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fact.fact_id,
                    fact.subject,
                    fact.predicate,
                    fact.object_value,
                    fact.statement,
                    fact.importance,
                    fact.strength_hours,
                    fact.recall_count,
                    fact.superseded_by,
                    fact.last_accessed_at.isoformat(),
                    fact.created_at.isoformat(),
                ),
            )

    def find_active_facts_by_sp(self, subject: str, predicate: str) -> List[SemanticFact]:
        rows = self.conn.execute(
            """
            SELECT * FROM semantic_facts
            WHERE subject = ? AND predicate = ? AND superseded_by IS NULL
            """,
            (subject, predicate),
        ).fetchall()
        return [self._row_to_fact(r) for r in rows]

    def mark_fact_superseded(self, old_fact_id: str, new_fact_id: str) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE semantic_facts SET superseded_by = ? WHERE fact_id = ?",
                (new_fact_id, old_fact_id),
            )

    def list_semantic_facts(self, include_superseded: bool = False) -> List[SemanticFact]:
        query = (
            "SELECT * FROM semantic_facts ORDER BY created_at DESC"
            if include_superseded
            else "SELECT * FROM semantic_facts WHERE superseded_by IS NULL ORDER BY created_at DESC"
        )
        return [self._row_to_fact(r) for r in self.conn.execute(query).fetchall()]

    def reinforce_fact(self, fact_id: str, new_strength: float, accessed_at: datetime) -> None:
        with self.conn:
            self.conn.execute(
                """
                UPDATE semantic_facts
                SET recall_count = recall_count + 1,
                    strength_hours = ?,
                    last_accessed_at = ?
                WHERE fact_id = ?
                """,
                (new_strength, accessed_at.isoformat(), fact_id),
            )

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> EpisodicEvent:
        return EpisodicEvent(
            event_id=row["event_id"],
            session_id=row["session_id"],
            role=row["role"],
            content=row["content"],
            importance=row["importance"],
            consolidated=bool(row["consolidated"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    @staticmethod
    def _row_to_fact(row: sqlite3.Row) -> SemanticFact:
        return SemanticFact(
            fact_id=row["fact_id"],
            subject=row["subject"],
            predicate=row["predicate"],
            object_value=row["object_value"],
            statement=row["statement"],
            importance=row["importance"],
            strength_hours=row["strength_hours"],
            recall_count=row["recall_count"],
            superseded_by=row["superseded_by"],
            last_accessed_at=datetime.fromisoformat(row["last_accessed_at"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )
