"""C2 — Downloading Component (Definition 3.1).

Fixed priority fallback chain (Section 3.2.4): open-access link ->
institutional API (Unpaywall / DOI.org / PMC) -> human-operator download.
No LLM judgment is involved; the fallback sequence is fixed at design time.
Failures return a structured error payload logged to provenance, and the
PaperInfo record is retained with its reference list for candidate expansion.

Ported from the reference repo:
  - tools/find_pdf_urls_tool.py  (Unpaywall OA locations, DOI.org resolution,
                                  PMC E-utilities search, PDF sniffing)
  - tools/download_pdf_tool.py   (URL cleaning, filename sanitization,
                                  streaming download with content-type check)
with the CrewAI wrappers removed and a content-addressed PDF cache added so
completed runs replay offline and bit-exactly.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from acf.core.paper_info import PaperInfo

try:
    import requests
except Exception:  # pragma: no cover
    requests = None

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,*/*",
}


def _clean_pdf_url(url: str) -> str:
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    for junk in ("articleTools", "utm_source", "utm_medium", "utm_campaign"):
        query.pop(junk, None)
    return urlunparse(parsed._replace(query=urlencode(query, doseq=True)))


def _sanitize_filename(name: str) -> str:
    return re.sub(r"[^\w\-_. ]", "_", name.strip())[:150]


class LinkFinder:
    """Ported FindPdfLinksTool: collect candidate PDF URLs with provenance.

    Order (= the paper's fixed priority chain):
      1) Unpaywall OA locations (best_oa_location first)
      2) DOI.org resolution when it lands on a direct PDF
      3) PMC by DOI/title
      4) URLs already present on the PaperInfo (e.g., openAccessPdf from C5)
    """

    def __init__(self, email: str, timeout: int = 30, prov=None):
        self.email = email
        self.timeout = timeout
        self.prov = prov

    def _unpaywall(self, doi: str) -> List[Dict[str, Any]]:
        if requests is None or not doi or not self.email:
            return []
        out: List[Dict[str, Any]] = []
        try:
            r = requests.get(
                f"https://api.unpaywall.org/v2/{doi}",
                params={"email": self.email}, timeout=self.timeout,
            )
            r.raise_for_status()
            data = r.json() or {}
            locs = ([data["best_oa_location"]] if data.get("best_oa_location") else []) + list(
                data.get("oa_locations") or []
            )
            for loc in locs:
                url = loc.get("url_for_pdf") or loc.get("url")
                if url:
                    out.append({"source": "unpaywall", "pdf_url": url,
                                "host_type": loc.get("host_type"), "license": loc.get("license")})
        except Exception as e:
            if self.prov is not None:
                self.prov.log("c2_error", {"stage": "unpaywall", "doi": doi, "error": str(e)})
        return out

    def _doi_direct(self, doi: str) -> Optional[str]:
        if requests is None or not doi:
            return None
        try:
            r = requests.get(f"https://doi.org/{doi}", timeout=15, allow_redirects=True)
            ct = r.headers.get("Content-Type", "").lower()
            if r.url and (r.url.lower().endswith(".pdf") or "pdf" in ct):
                return r.url
        except Exception:
            pass
        return None

    def _pmc(self, doi: Optional[str], title: Optional[str]) -> List[Dict[str, Any]]:
        if requests is None or (not doi and not title):
            return []
        term = f"{doi}[DOI]" if doi else f'"{re.sub(r"[^\\w\\s]", " ", title)}"[Title]'
        try:
            r = requests.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                params={"db": "pmc", "term": term, "retmode": "json"},
                timeout=self.timeout,
            )
            r.raise_for_status()
            ids = (r.json().get("esearchresult") or {}).get("idlist") or []
            return [
                {"source": "pmc", "pmc_id": i,
                 "pdf_url": f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{i}/pdf"}
                for i in ids
            ]
        except Exception:
            return []

    def find(self, paper: PaperInfo) -> List[Dict[str, Any]]:
        links: List[Dict[str, Any]] = []
        if paper.doi:
            links += self._unpaywall(paper.doi)
            direct = self._doi_direct(paper.doi)
            if direct:
                links.append({"source": "doi.org", "pdf_url": direct})
        links += self._pmc(paper.doi, paper.title)
        for u in paper.pdf_urls:  # URLs discovered by C5 (openAccessPdf)
            links.append({"source": "c5_metadata", "pdf_url": u})
        # de-dup preserving priority order
        seen, ordered = set(), []
        for l in links:
            u = _clean_pdf_url(l["pdf_url"])
            if u not in seen:
                seen.add(u)
                l["pdf_url"] = u
                ordered.append(l)
        if self.prov is not None:
            self.prov.log("c2_links", {"paper": paper.identity(), "n_links": len(ordered),
                                       "sources": [l["source"] for l in ordered]})
        return ordered


class Downloader:
    """Ported DownloadPdfTool: try each URL in chain order until success.

    Content-addressed cache: the PDF for a paper is stored under
    ``<pdf_dir>/<sha1(identity)>.pdf``; in ``offline=True`` mode only the
    cache is consulted (replay regime). ``manual_dir`` implements the final
    human-operator fallback of the chain: if a file named
    ``<sha1(identity)>.pdf`` (or ``<sanitized title>.pdf``) exists there, it
    is used and the event is logged as ``human_download``.
    """

    def __init__(self, pdf_dir: str | Path, link_finder: LinkFinder,
                 manual_dir: Optional[str | Path] = None,
                 offline: bool = False, timeout: int = 60, prov=None):
        self.pdf_dir = Path(pdf_dir)
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        self.manual_dir = Path(manual_dir) if manual_dir else None
        self.links = link_finder
        self.offline = offline
        self.timeout = timeout
        self.prov = prov

    def _target(self, paper: PaperInfo) -> Path:
        h = hashlib.sha1(paper.identity().encode()).hexdigest()
        return self.pdf_dir / f"{h}.pdf"

    def _manual_candidates(self, paper: PaperInfo) -> List[Path]:
        if self.manual_dir is None:
            return []
        h = hashlib.sha1(paper.identity().encode()).hexdigest()
        cands = [self.manual_dir / f"{h}.pdf"]
        if paper.title:
            cands.append(self.manual_dir / f"{_sanitize_filename(paper.title)}.pdf")
        return cands

    def _download_one(self, url: str, target: Path) -> Dict[str, Any]:
        if requests is None:
            return {"status": "failed", "reason": "requests unavailable", "url": url}
        try:
            resp = requests.get(url, headers=_HEADERS, stream=True, timeout=self.timeout)
            resp.raise_for_status()
            if "pdf" not in resp.headers.get("Content-Type", "").lower():
                return {"status": "failed", "reason": "not a PDF content-type", "url": url}
            tmp = target.with_suffix(".part")
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            tmp.rename(target)
            return {"status": "success", "pdf_path": str(target), "url": url}
        except Exception as e:
            return {"status": "failed", "reason": str(e), "url": url}

    def fetch(self, paper: PaperInfo) -> Dict[str, Any]:
        """Run the full fallback chain; returns a structured result payload."""
        target = self._target(paper)
        if target.exists():  # cache hit — the replay path
            return {"status": "success", "pdf_path": str(target), "source": "cache"}
        for m in self._manual_candidates(paper):
            if m.exists():
                target.write_bytes(m.read_bytes())
                if self.prov is not None:
                    self.prov.log("c2_download", {"paper": paper.identity(),
                                                  "source": "human_download"})
                return {"status": "success", "pdf_path": str(target), "source": "human_download"}
        if self.offline:
            payload = {"status": "failed", "reason": "offline cache miss",
                       "paper": paper.identity()}
            if self.prov is not None:
                self.prov.log("c2_download", payload)
            return payload
        for link in self.links.find(paper):
            res = self._download_one(link["pdf_url"], target)
            if res["status"] == "success":
                res["source"] = link["source"]
                if self.prov is not None:
                    self.prov.log("c2_download", {"paper": paper.identity(), **{k: res[k] for k in ("source", "url")}})
                return res
        payload = {"status": "failed", "reason": "all sources exhausted",
                   "paper": paper.identity()}
        if self.prov is not None:
            self.prov.log("c2_download", payload)
        return payload
