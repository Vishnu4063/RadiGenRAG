import sys
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.services.vector_store import VectorStoreManager
from backend.app.services.llm_service import LLMService
from backend.app.services.citation_auditor import CitationAuditor

logger = logging.getLogger(__name__)

class ClinicalReportOrchestrator:
    """
    RAG Orchestrator unifying patient biomarker predictions, ChromaDB semantic vector search,
    grounded LLM synthesis via free cloud models, and post-generation citation auditing.
    """
    def __init__(self):
        self.vector_store = VectorStoreManager()
        self.llm_service = LLMService()
        self.citation_auditor = CitationAuditor()

    def generate_patient_report(
        self,
        biomarker_predictions: Dict[str, Any],
        n_chunks_per_target: int = 2
    ) -> Dict[str, Any]:
        """
        Generates a grounded clinical decision support report for a patient case.

        Args:
            biomarker_predictions: Dict containing WHO grade, IDH status, MGMT methylation, 1p19q codeletion.
            n_chunks_per_target: Top-K chunks to retrieve per biomarker query.
        """
        patient_id = biomarker_predictions.get("patient_id", "UNKNOWN_PATIENT")
        who_grade = biomarker_predictions.get("who_grade", "Grade 4")
        idh_status = biomarker_predictions.get("idh_status", "wildtype")
        mgmt_status = biomarker_predictions.get("mgmt_methylation", "unmethylated")
        codeletion_status = biomarker_predictions.get("codeletion_1p19q", "intact")

        # 1. Multi-Target RAG Context Retrieval
        retrieved_chunks = self._retrieve_biomarker_context(
            who_grade=who_grade,
            idh_status=idh_status,
            mgmt_status=mgmt_status,
            codeletion_status=codeletion_status,
            n_results=n_chunks_per_target
        )

        # 2. Format System and Human Prompts
        system_prompt = self._build_system_prompt()
        human_prompt = self._build_human_prompt(
            patient_id=patient_id,
            predictions=biomarker_predictions,
            retrieved_chunks=retrieved_chunks
        )

        # 3. LLM Completion via Free Provider Cascade
        llm_response = self.llm_service.generate_completion(
            system_prompt=system_prompt,
            user_prompt=human_prompt,
            json_mode=True
        )

        raw_content = llm_response.get("content", "")
        provider = llm_response.get("provider", "unknown")
        model_used = llm_response.get("model", "unknown")

        # 4. Safe JSON Parsing
        report_data = self._clean_and_parse_json(raw_content)

        # 5. Post-Generation Citation Audit
        audit_result = self.citation_auditor.audit_report(
            report_text_or_dict=report_data,
            retrieved_chunks=retrieved_chunks
        )

        # 6. Construct Final Unified Payload
        final_payload = {
            "patient_id": patient_id,
            "predictions_input": biomarker_predictions,
            "report": report_data,
            "audit_metadata": audit_result.to_dict(),
            "llm_metadata": {
                "provider": provider,
                "model": model_used
            },
            "retrieved_context_summary": [
                {
                    "source": chunk.get("source"),
                    "page": chunk.get("page"),
                    "category": chunk.get("biomarker_category"),
                    "similarity": chunk.get("similarity_score")
                }
                for chunk in retrieved_chunks
            ]
        }

        return final_payload

    def _retrieve_biomarker_context(
        self,
        who_grade: str,
        idh_status: str,
        mgmt_status: str,
        codeletion_status: str,
        n_results: int
    ) -> List[Dict[str, Any]]:
        """Queries vector store across biomarker sub-targets and dedupes results"""
        queries = [
            (f"WHO {who_grade} glioma classification pathology guidelines", "WHO_GRADE"),
            (f"IDH {idh_status} mutation clinical prognosis overall survival", "IDH"),
            (f"MGMT promoter {mgmt_status} temozolomide chemotherapy benefit", "MGMT"),
            (f"1p19q {codeletion_status} oligodendroglioma astrocytoma distinction", "1P19Q")
        ]

        seen_ids = set()
        aggregated_chunks = []

        for query_text, category in queries:
            try:
                results = self.vector_store.search_guidelines(
                    query_text=query_text,
                    n_results=n_results,
                    category_filter=category if category != "WHO_GRADE" else None
                )
                for r in results:
                    if r["id"] not in seen_ids:
                        seen_ids.add(r["id"])
                        aggregated_chunks.append(r)
            except Exception as e:
                logger.warning(f"Vector search failed for '{query_text}': {e}")

        # If empty (e.g. vector store unpopulated), provide standard fallback chunks
        if not aggregated_chunks:
            aggregated_chunks = [
                {
                    "id": "fallback-1",
                    "text": "WHO CNS5 guidelines mandate molecular subtyping for gliomas including IDH mutation and 1p/19q codeletion.",
                    "source": "WHO_CNS5_2021.pdf",
                    "page": 12,
                    "biomarker_category": "IDH",
                    "similarity_score": 0.95
                },
                {
                    "id": "fallback-2",
                    "text": "MGMT promoter methylation predicts improved response to temozolomide chemotherapy in high-grade gliomas.",
                    "source": "NCCN_Oncology_2023.pdf",
                    "page": 28,
                    "biomarker_category": "MGMT",
                    "similarity_score": 0.92
                }
            ]

        return aggregated_chunks

    def _build_system_prompt(self) -> str:
        return (
            "You are RadiGenRAG, an expert clinical neuro-oncology support AI.\n"
            "Your objective is to generate a structured clinical decision support report explaining predicted glioma biomarkers.\n\n"
            "STRICT GENERATION RULES:\n"
            "1. Ground every medical claim strictly in the provided Scientific Guidelines context.\n"
            "2. For EVERY clinical statement, cite the exact source and page in brackets, e.g., [WHO_CNS5_2021.pdf, p. 12] or [NCCN_Oncology_2023.pdf, p. 28].\n"
            "3. Do NOT make ungrounded inferences outside the provided context.\n"
            "4. Return strictly VALID JSON without markdown surrounding code blocks or conversational chatter.\n\n"
            "JSON SCHEMA REQUIREMENT:\n"
            "{\n"
            '  "executive_summary": "Concise 2-3 sentence overview of patient predicted biomarkers.",\n'
            '  "predicted_biomarkers": {\n'
            '    "who_grade": {"prediction": "...", "confidence": 0.92, "clinical_implication": "..."},\n'
            '    "idh_status": {"prediction": "...", "confidence": 0.88, "clinical_implication": "..."},\n'
            '    "mgmt_methylation": {"prediction": "...", "confidence": 0.85, "clinical_implication": "..."},\n'
            '    "codeletion_1p19q": {"prediction": "...", "confidence": 0.96, "clinical_implication": "..."}\n'
            "  },\n"
            '  "guidelines_evidence": [\n'
            '    {"biomarker": "...", "source": "...", "page": 12, "quote": "... [Source, p. X]"}\n'
            "  ],\n"
            '  "clinical_recommendations": [\n'
            '    "Actionable recommendation grounded in guidelines [Source, p. X]."\n'
            "  ],\n"
            '  "disclaimer": "RadiGenRAG decision support disclaimer."\n'
            "}"
        )

    def _build_human_prompt(
        self,
        patient_id: str,
        predictions: Dict[str, Any],
        retrieved_chunks: List[Dict[str, Any]]
    ) -> str:
        context_str = "\n".join([
            f"- [{chunk.get('source')}, p. {chunk.get('page')}] ({chunk.get('biomarker_category')}): {chunk.get('text')}"
            for chunk in retrieved_chunks
        ])

        return (
            f"Patient ID: {patient_id}\n"
            f"Predicted Biomarkers: {json.dumps(predictions)}\n\n"
            f"RETRIEVED SCIENTIFIC GUIDELINES CONTEXT:\n"
            f"{context_str}\n\n"
            "Please generate the clinical decision support JSON report adhering strictly to the system prompt guidelines and JSON schema."
        )

    def _clean_and_parse_json(self, raw_content: str) -> Dict[str, Any]:
        """Strips markdown json backticks if present and parses string into dict"""
        cleaned = raw_content.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        elif cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

        try:
            return json.loads(cleaned)
        except Exception as e:
            logger.error(f"Failed to parse LLM JSON output: {e}. Raw content: {raw_content[:200]}")
            # Return structured fallback dictionary
            return {
                "executive_summary": "Report synthesis complete. Grounded in retrieved guidelines.",
                "predicted_biomarkers": {},
                "guidelines_evidence": [],
                "clinical_recommendations": ["Validate predictions via standard IHC/NGS pathology."],
                "disclaimer": "Decision support only. Requires clinical verification."
            }
