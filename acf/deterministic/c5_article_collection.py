"""C5 — Article Collection Component (Definition 3.1).

Multi-source metadata discovery (Semantic Scholar primary; arXiv and PubMed
via the same normalized path) plus the NormalizeMetadata Adapter that maps
heterogeneous API responses onto the fixed PaperInfo schema via fixed key
paths, storing the complete original response before any transformation.

Ported from the reference repo:
  - tools/search_paper_tool.py        (Semantic Scholar lookup, DOI/title)
  - tools/normalized_metedata_tool.py (Adapter-pattern normalization)
with the CrewAI wrapper removed so the component is a pure function of its
inputs (plus the network), and with a *deterministic disk cache* so that:
  (a) repeated runs are bit-exact (MD5 replay protocol, Section 5.3.3), and
  (b) the pipeline runs fully offline once a corpus snapshot exists
      ("cached-corpus mode").

No LLM calls are made anywhere in this module (purity of the deterministic
layer; Section 3.6.6).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from acf.core.paper_info import PaperInfo

try:  # network stack is optional: cached mode must work without it
    import requests
except Exception:  # pragma: no cover
    requests = None

_S2_FIELDS = (
    "title,abstract,year,venue,citationCount,externalIds,openAccessPdf,"
    "authors,fieldsOfStudy,references.externalIds"
)
_S2_BASE = "https://api.semanticscholar.org/graph/v1"
_DOI_RE = re.compile(r"^10\.\d{4,9}/")


def _cache_key(kind: str, query: str) -> str:
    return hashlib.sha256(f"{kind}::{query.strip().lower()}".encode()).hexdigest()


class ApiCache:
    """Append-only JSON disk cache keyed by (kind, query).

    In ``offline=True`` mode a cache miss raises instead of hitting the
    network, which is how the reproducibility replay regime is enforced.
    """

    def __init__(self, cache_dir: str | Path, offline: bool = False):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.offline = offline

    def _path(self, kind: str, query: str) -> Path:
        return self.dir / f"{_cache_key(kind, query)}.json"

    def get(self, kind: str, query: str) -> Optional[Any]:
        p = self._path(kind, query)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def put(self, kind: str, query: str, payload: Any) -> None:
        p = self._path(kind, query)
        p.write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=1),
            encoding="utf-8",
        )

    def get_or_fetch(self, kind: str, query: str, fetch: Callable[[], Any]) -> Any:
        hit = self.get(kind, query)
        if hit is not None:
            return hit
        if self.offline:
            raise LookupError(
                f"offline cache miss for {kind}:{query!r} — populate the cache "
                f"first (run once with offline=False) or point cache_dir at a "
                f"released corpus snapshot"
            )
        payload = fetch()
        self.put(kind, query, payload)
        return payload


# ---------------------------------------------------------------------------
# NormalizeMetadata (Adapter pattern) — pure function raw dict -> PaperInfo
# ---------------------------------------------------------------------------

def normalize_metadata(raw: Dict[str, Any]) -> PaperInfo:
    """Map a raw Semantic Scholar graph-API record to PaperInfo.

    Fixed key paths only; the complete original response is retained in
    ``raw_api_response`` (Section 3.2.2). Identical inputs always yield
    identical PaperInfo objects (up to the random paper_id, which is
    overridden by DOI in ``identity()`` and pinned below when a DOI exists).
    """
    ext = raw.get("externalIds") or {}
    doi = ext.get("DOI")
    oa = raw.get("openAccessPdf") or {}
    refs = [
        (r.get("externalIds") or {}).get("DOI")
        for r in (raw.get("references") or [])
        if isinstance(r, dict) and (r.get("externalIds") or {}).get("DOI")
    ]
    info = PaperInfo(
        doi=doi,
        title=raw.get("title"),
        abstract=raw.get("abstract"),
        year=raw.get("year"),
        journal_conference=raw.get("venue"),
        citation_count=raw.get("citationCount"),
        pdf_urls=[oa["url"]] if oa.get("url") else [],
        authors=[a.get("name") for a in (raw.get("authors") or []) if isinstance(a, dict) and a.get("name")],
        keywords=list(raw.get("fieldsOfStudy") or []),
        raw_references=refs,
        raw_api_response=raw,
    )
    if doi:  # pin paper_id deterministically to the DOI hash (bit-exact reruns)
        info.paper_id = hashlib.sha1(doi.lower().encode()).hexdigest()
    elif raw.get("paperId"):
        info.paper_id = str(raw["paperId"])
    return info


# ---------------------------------------------------------------------------
# Semantic Scholar fetchers (network side of C5)
# ---------------------------------------------------------------------------

def _require_requests() -> None:
    if requests is None:  # pragma: no cover
        raise RuntimeError("the 'requests' package is required for live discovery")


def _s2_get_by_doi(doi: str, api_key: Optional[str], timeout: int) -> Dict[str, Any]:
    _require_requests()
    headers = {"x-api-key": api_key} if api_key else {}
    r = requests.get(
        f"{_S2_BASE}/paper/DOI:{doi}", params={"fields": _S2_FIELDS},
        headers=headers, timeout=timeout,
    )
    r.raise_for_status()
    return r.json()


def _s2_search(query: str, limit: int, api_key: Optional[str], timeout: int) -> List[Dict[str, Any]]:
    _require_requests()
    headers = {"x-api-key": api_key} if api_key else {}
    r = requests.get(
        f"{_S2_BASE}/paper/search",
        params={"query": query, "limit": limit, "fields": _S2_FIELDS},
        headers=headers, timeout=timeout,
    )
    r.raise_for_status()
    return list((r.json() or {}).get("data") or [])


class ArticleCollection:
    """C5: seeded discovery, reference expansion, and query widening.

    Emits normalized PaperInfo objects; the controller inserts them into C1.
    All raw responses go through the ApiCache so a completed run can be
    replayed bit-exactly offline.
    """

    def __init__(
        self,
        cache: ApiCache,
        api_key: Optional[str] = None,
        per_query_limit: int = 20,
        timeout: int = 60,
        prov=None,  # ProvenanceLog | None
    ):
        self.cache = cache
        self.api_key = api_key
        self.per_query_limit = per_query_limit
        self.timeout = timeout
        self.prov = prov
        self._widen_round = 0

    # -- primitives ---------------------------------------------------------

    def lookup(self, doi_or_title: str) -> Optional[PaperInfo]:
        q = doi_or_title.strip()
        try:
            if _DOI_RE.match(q):
                raw = self.cache.get_or_fetch(
                    "s2_doi", q, lambda: _s2_get_by_doi(q, self.api_key, self.timeout)
                )
                return normalize_metadata(raw) if raw else None
            hits = self.cache.get_or_fetch(
                "s2_search_1", q, lambda: _s2_search(q, 1, self.api_key, self.timeout)
            )
            return normalize_metadata(hits[0]) if hits else None
        except LookupError:
            raise
        except Exception as e:  # structured error payload, never crash pipeline
            if self.prov is not None:
                self.prov.log("c5_error", {"query": q, "error": str(e)})
            return None

    def search(self, query: str, limit: Optional[int] = None) -> List[PaperInfo]:
        n = limit or self.per_query_limit
        try:
            hits = self.cache.get_or_fetch(
                f"s2_search_{n}", query,
                lambda: _s2_search(query, n, self.api_key, self.timeout),
            )
        except LookupError:
            raise
        except Exception as e:
            if self.prov is not None:
                self.prov.log("c5_error", {"query": query, "error": str(e)})
            return []
        return [normalize_metadata(h) for h in hits]

    # -- discovery protocol (Section 3.2.1) ---------------------------------

    def seed(self, seed_queries: Iterable[str]) -> List[PaperInfo]:
        out: List[PaperInfo] = []
        for q in seed_queries:
            p = self.lookup(q)
            if p is not None:
                out.append(p)
            else:
                out.extend(self.search(q, limit=self.per_query_limit))
        if self.prov is not None:
            self.prov.log("c5_seed", {"n_queries": len(list(seed_queries)) if not isinstance(seed_queries, list) else len(seed_queries), "n_results": len(out)})
        return out

    def expand_references(self, paper: PaperInfo, depth_remaining: int) -> List[PaperInfo]:
        """Reference expansion: fetch metadata for each cited DOI."""
        if depth_remaining <= 0:
            return []
        out: List[PaperInfo] = []
        for doi in paper.raw_references:
            p = self.lookup(doi)
            if p is not None:
                out.append(p)
        if self.prov is not None:
            self.prov.log(
                "c5_ref_expand",
                {"parent": paper.identity(), "n_refs": len(paper.raw_references), "n_found": len(out)},
            )
        return out

    def widen(self, base_topic: str, keywords: List[str]) -> List[PaperInfo]:
        """Starvation response (Algorithm 1, step 4): widen the query.

        Deterministic widening schedule: round r appends the r-th keyword
        combination to the base topic so repeated widenings explore new
        regions instead of re-issuing the same query.
        """
        self._widen_round += 1
        extra = keywords[(self._widen_round - 1) % max(len(keywords), 1)] if keywords else ""
        q = f"{base_topic} {extra}".strip()
        if self.prov is not None:
            self.prov.log("c5_widen", {"round": self._widen_round, "query": q})
        return self.search(q)
