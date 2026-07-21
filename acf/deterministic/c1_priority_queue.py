"""C1 — Priority Queue Component (Definition 3.1).

Maintains the candidate priority queue Q_t ranked by S(d; theta_t), and the
Rebalancer that re-scores all queued candidates under the current theta every
T_R iterations (Section 3.2.1/3.2.5), including provenance-aware conflict
resolution (retraction removal detected via G6's rule score).

Schema and semantics follow the reference repo's
utils/persistent_priority_queue.py (SQLite table `queue` with status column,
push/pop/mark_* API) so an existing kb_queue.db remains readable, extended
with: (a) full PaperInfo JSON round-trip via the fixed 14-field schema,
(b) rebalance(theta, scorer) — the piece the repo lacked, and (c) statuses
{'pending','done','failed','ignored','survey','retracted'}.

Pure component: no LLM calls; rescoring uses only the cached deterministic
signals T1–T4 plus the *logged* S_agent (T5) value, so rebalancing never
issues LLM traffic (consistent with the CRN replay discipline of §3.6.3).
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from acf.core.paper_info import PaperInfo


class PriorityQueue:
    def __init__(self, db_path: str | Path, prov=None):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.prov = prov
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._conn() as c:
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS queue (
                    paper_id   TEXT PRIMARY KEY,
                    title      TEXT,
                    doi        TEXT,
                    priority   REAL,
                    status     TEXT DEFAULT 'pending',
                    paper_json TEXT,
                    created_at REAL,
                    updated_at REAL
                )
                """
            )
            c.execute("CREATE INDEX IF NOT EXISTS idx_status_prio ON queue(status, priority DESC)")

    # -- core API (repo-compatible) -----------------------------------------

    def push(self, paper: PaperInfo, priority: Optional[float] = None) -> bool:
        """Insert if unseen; returns False on duplicate identity (pre-G4 hint)."""
        pid = paper.identity()
        prio = priority if priority is not None else (paper.priority_score or 0.0)
        now = time.time()
        with self._conn() as c:
            cur = c.execute("SELECT 1 FROM queue WHERE paper_id = ?", (pid,))
            if cur.fetchone():
                return False
            c.execute(
                "INSERT INTO queue (paper_id, title, doi, priority, status, paper_json, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (pid, paper.title, paper.doi, prio, "pending",
                 json.dumps(paper.to_plain_dict(), ensure_ascii=False), now, now),
            )
        return True

    def pop(self) -> Optional[PaperInfo]:
        """Pop the highest-priority pending candidate (Algorithm 1, step 1).

        Deterministic tie-break on paper_id so runs are seed-reproducible.
        """
        with self._conn() as c:
            row = c.execute(
                "SELECT paper_id, paper_json FROM queue WHERE status='pending'"
                " ORDER BY priority DESC, paper_id ASC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            pid, pj = row
            c.execute("UPDATE queue SET status='popped', updated_at=? WHERE paper_id=?",
                      (time.time(), pid))
        return PaperInfo(**json.loads(pj))

    def _mark(self, paper_id: str, status: str) -> None:
        with self._conn() as c:
            c.execute("UPDATE queue SET status=?, updated_at=? WHERE paper_id=?",
                      (status, time.time(), paper_id))

    def mark_done(self, paper_id: str) -> None: self._mark(paper_id, "done")
    def mark_failed(self, paper_id: str) -> None: self._mark(paper_id, "failed")
    def mark_ignored(self, paper_id: str) -> None: self._mark(paper_id, "ignored")
    def mark_survey(self, paper_id: str) -> None: self._mark(paper_id, "survey")
    def mark_retracted(self, paper_id: str) -> None: self._mark(paper_id, "retracted")

    def size(self, status: Optional[str] = "pending") -> int:
        with self._conn() as c:
            if status:
                return c.execute("SELECT COUNT(*) FROM queue WHERE status=?", (status,)).fetchone()[0]
            return c.execute("SELECT COUNT(*) FROM queue").fetchone()[0]

    def pending(self) -> List[PaperInfo]:
        with self._conn() as c:
            rows = c.execute("SELECT paper_json FROM queue WHERE status='pending'").fetchall()
        return [PaperInfo(**json.loads(r[0])) for r in rows]

    # -- Rebalancer (Section 3.2.5) ------------------------------------------

    def rebalance(
        self,
        rescore: Callable[[PaperInfo], float],
        is_retracted: Optional[Callable[[PaperInfo], bool]] = None,
        iteration: Optional[int] = None,
    ) -> Dict[str, int]:
        """Re-score every pending candidate under the current theta_t.

        `rescore` must be a pure function using cached component scores only
        (S(d; theta_t) = sum_i w_i S_i(d)); `is_retracted` implements the
        provenance-aware conflict resolution hook (gate G6 detection).
        Returns counters for the provenance log.
        """
        rescored = removed = 0
        with self._conn() as c:
            rows = c.execute(
                "SELECT paper_id, paper_json FROM queue WHERE status='pending'"
            ).fetchall()
        for pid, pj in rows:
            paper = PaperInfo(**json.loads(pj))
            if is_retracted is not None and is_retracted(paper):
                self.mark_retracted(pid)
                removed += 1
                continue
            new_prio = float(rescore(paper))
            paper.priority_score = new_prio
            with self._conn() as c:
                c.execute(
                    "UPDATE queue SET priority=?, paper_json=?, updated_at=? WHERE paper_id=?",
                    (new_prio, json.dumps(paper.to_plain_dict(), ensure_ascii=False),
                     time.time(), pid),
                )
            rescored += 1
        stats = {"rescored": rescored, "retracted_removed": removed}
        if self.prov is not None:
            self.prov.log("c1_rebalance", {"iteration": iteration, **stats})
        return stats
