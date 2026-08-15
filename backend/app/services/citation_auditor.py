import re
import sys
import logging
from pathlib import Path
from typing import List, Dict, Any

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

logger = logging.getLogger(__name__)

class CitationAuditResult:
    def __init__(
        self,
        is_valid: bool,
        valid_citations: List[Dict[str, Any]],
        unsupported_citations: List[Dict[str, Any]],
        citation_accuracy_score: float,
        total_citations: int
    ):
        self.is_valid = is_valid
        self.valid_citations = valid_citations
        self.unsupported_citations = unsupported_citations
        self.citation_accuracy_score = citation_accuracy_score
        self.total_citations = total_citations

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "citation_accuracy_score": self.citation_accuracy_score,
            "total_citations": self.total_citations,
            "valid_count": len(self.valid_citations),
            "unsupported_count": len(self.unsupported_citations),
            "valid_citations": self.valid_citations,
            "unsupported_citations": self.unsupported_citations
        }

class CitationAuditor:
    """
    Service responsible for auditing inline citations within LLM-generated reports
    against the actual retrieved vector store guidelines chunks.
    """
    def __init__(self):
        # Regex patterns matching formats like: [WHO_CNS5_2021.pdf, p. 12] or [NCCN_Oncology_2023.pdf, page 28]
        self.citation_pattern = re.compile(
            r'\[([a-zA-Z0-9_\-\.\s]+?)(?:,\s*(?:p\.|page)\s*(\d+))?\]',
            re.IGNORECASE
        )

    def audit_report(
        self,
        report_text_or_dict: Any,
        retrieved_chunks: List[Dict[str, Any]]
    ) -> CitationAuditResult:
        """
        Audits text or structured JSON content against retrieved vector store chunks.
        """
        # Convert dict/JSON to string representation for scanning if needed
        if isinstance(report_text_or_dict, (dict, list)):
            text_to_scan = json_dump_clean(report_text_or_dict)
        else:
            text_to_scan = str(report_text_or_dict)

        extracted_citations = self._extract_citations(text_to_scan)
        
        # Build lookup set from retrieved chunks: (source_filename_lower, page_int_or_none)
        retrieved_context_set = set()
        for chunk in retrieved_chunks:
            src = str(chunk.get("source", "")).strip().lower()
            page = chunk.get("page")
            if src:
                retrieved_context_set.add((src, page))
                # Also allow matching without file extension if source includes .pdf
                base_src = src.replace(".pdf", "").strip()
                retrieved_context_set.add((base_src, page))
                # Allow source match ignoring page number if page is None
                retrieved_context_set.add((src, None))
                retrieved_context_set.add((base_src, None))

        valid_citations = []
        unsupported_citations = []

        for cite in extracted_citations:
            src_match = cite["source"].strip().lower()
            page_match = cite["page"]

            # Check if source & page match retrieved context
            is_supported = (
                (src_match, page_match) in retrieved_context_set or
                (src_match.replace(".pdf", ""), page_match) in retrieved_context_set or
                (src_match, None) in retrieved_context_set or
                (src_match.replace(".pdf", ""), None) in retrieved_context_set or
                any(src_match in r[0] for r in retrieved_context_set)
            )

            if is_supported:
                valid_citations.append(cite)
            else:
                unsupported_citations.append(cite)

        total = len(extracted_citations)
        if total == 0:
            score = 1.0
            is_valid = True
        else:
            score = round(len(valid_citations) / total, 4)
            is_valid = len(unsupported_citations) == 0

        return CitationAuditResult(
            is_valid=is_valid,
            valid_citations=valid_citations,
            unsupported_citations=unsupported_citations,
            citation_accuracy_score=score,
            total_citations=total
        )

    def _extract_citations(self, text: str) -> List[Dict[str, Any]]:
        """Extracts inline citation references from text"""
        citations = []
        matches = self.citation_pattern.findall(text)
        for match in matches:
            src, pg = match
            src = src.strip()
            # Ignore false matches like [WHO Grade 4] or [JSON]
            if not src or "grade" in src.lower() or "json" in src.lower() or "idh" in src.lower() or "mgmt" in src.lower():
                continue
            pg_num = int(pg) if pg and pg.isdigit() else None
            citations.append({
                "raw_citation": f"[{src}{', p. ' + str(pg_num) if pg_num else ''}]",
                "source": src,
                "page": pg_num
            })
        return citations

def json_dump_clean(obj: Any) -> str:
    """Helper to convert dict/list to clean json string"""
    import json
    return json.dumps(obj)
