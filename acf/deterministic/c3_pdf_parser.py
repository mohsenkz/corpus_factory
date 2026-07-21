"""C3 — PDF Parsing Component (Definition 3.1).

Pure function of the byte stream produced by C2: extracts and normalizes
full text, preserving long-form scientific structure (section headers,
detected tables/figure captions/equations heuristically) and the reference
section for the citation graph. Populates designated PaperInfo text fields
immutably (the parsed text itself is stored on disk and referenced from the
provenance log; PaperInfo's schema stays fixed).

Ported from the reference repo's tools/pdf_to_text_tool.py (PyMuPDF), with
the CrewAI wrapper removed and structure extraction added.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

_SECTION_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\s+)?"
    r"(abstract|introduction|related work|background|methods?|methodology|"
    r"materials and methods|results?|discussion|conclusions?|references|"
    r"acknowledg?ments?|appendix)\b",
    re.IGNORECASE,
)
_CAPTION_RE = re.compile(r"^(fig(?:ure)?\.?|table)\s*\d+", re.IGNORECASE)


def parse_pdf(pdf_path: str | Path, text_dir: Optional[str | Path] = None,
              prov=None, paper_identity: Optional[str] = None) -> Dict[str, Any]:
    """Extract text + light structure; returns the repo tool's payload shape.

    Keys: status, text, char_count, total_pages, extracted_pages, empty_pages,
    avg_chars_per_page, extraction_quality, sections, captions,
    reference_text, text_path (when text_dir given).
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        return {"status": "error", "reason": "file_not_found", "pdf_path": str(pdf_path)}
    try:
        import fitz  # PyMuPDF
    except Exception as e:  # pragma: no cover
        return {"status": "error", "reason": "pymupdf_unavailable", "message": str(e)}
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        return {"status": "error", "reason": "cannot_open_pdf", "message": str(e),
                "pdf_path": str(pdf_path)}

    pages: List[str] = []
    empty = 0
    for page in doc:
        t = page.get_text().strip()
        if t:
            pages.append(t)
        else:
            empty += 1
    doc.close()

    full = "\n\n".join(pages)
    # normalization: de-hyphenate line breaks, collapse whitespace runs
    full = re.sub(r"-\n(\w)", r"\1", full)
    full = re.sub(r"[ \t]+", " ", full)

    extracted = len(pages)
    total = extracted + empty
    chars = len(full)
    avg = chars / extracted if extracted else 0.0
    quality = "good" if extracted and avg >= 200 else ("poor" if extracted else "failed")

    # light structure extraction
    sections: List[str] = []
    captions: List[str] = []
    ref_start = None
    for i, line in enumerate(full.splitlines()):
        s = line.strip()
        m = _SECTION_RE.match(s)
        if m:
            sections.append(s[:120])
            if m.group(1).lower() == "references" and ref_start is None:
                ref_start = i
        elif _CAPTION_RE.match(s):
            captions.append(s[:200])
    reference_text = None
    if ref_start is not None:
        reference_text = "\n".join(full.splitlines()[ref_start + 1:])[:200_000]

    payload: Dict[str, Any] = {
        "status": "success" if quality != "failed" else "failed",
        "extraction_quality": quality,
        "extracted_pages": extracted,
        "empty_pages": empty,
        "total_pages": total,
        "char_count": chars,
        "avg_chars_per_page": round(avg, 2),
        "sections": sections,
        "captions": captions[:100],
        "reference_text": reference_text,
        "pdf_path": str(pdf_path),
        "text": full,
    }

    if text_dir is not None:
        td = Path(text_dir)
        td.mkdir(parents=True, exist_ok=True)
        key = paper_identity or pdf_path.stem
        out = td / f"{hashlib.sha1(key.encode()).hexdigest()}.txt"
        out.write_text(full, encoding="utf-8")
        payload["text_path"] = str(out)

    if prov is not None:
        prov.log("c3_parse", {k: payload[k] for k in
                              ("status", "extraction_quality", "extracted_pages",
                               "char_count", "pdf_path")} |
                 ({"paper": paper_identity} if paper_identity else {}))
    return payload
