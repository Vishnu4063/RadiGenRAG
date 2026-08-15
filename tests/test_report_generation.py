import sys
import unittest
from pathlib import Path

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.services.llm_service import LLMService
from backend.app.services.citation_auditor import CitationAuditor
from backend.app.services.report_orchestrator import ClinicalReportOrchestrator

class TestPhase6ReportGeneration(unittest.TestCase):
    def setUp(self):
        self.llm_service = LLMService()
        self.citation_auditor = CitationAuditor()
        self.orchestrator = ClinicalReportOrchestrator()

    def test_01_llm_service_fallback(self):
        """Tests that LLMService completes without crashing even without active API keys"""
        system_prompt = "You are a clinical test bot. Return JSON."
        user_prompt = "Patient has IDH mutant Grade 4 glioma."
        
        result = self.llm_service.generate_completion(system_prompt, user_prompt, json_mode=True)
        self.assertIn("provider", result)
        self.assertIn("model", result)
        self.assertIn("content", result)
        self.assertTrue(len(result["content"]) > 0)
        print(f"\n[Test 1 Pass] LLM Provider Used: {result['provider']} ({result['model']})")

    def test_02_citation_auditor(self):
        """Tests CitationAuditor logic with valid vs invalid citations"""
        mock_retrieved_chunks = [
            {"source": "WHO_CNS5_2021.pdf", "page": 12, "text": "IDH mutation defining marker."},
            {"source": "NCCN_Oncology_2023.pdf", "page": 28, "text": "MGMT methylation temozolomide benefit."}
        ]

        valid_report_text = (
            "IDH status defines astrocytoma [WHO_CNS5_2021.pdf, p. 12]. "
            "MGMT methylation predicts response [NCCN_Oncology_2023.pdf, p. 28]."
        )

        invalid_report_text = (
            "Unsupported statement [Fake_Journal_2025.pdf, p. 99]."
        )

        # Audit valid report
        valid_audit = self.citation_auditor.audit_report(valid_report_text, mock_retrieved_chunks)
        self.assertEqual(valid_audit.citation_accuracy_score, 1.0)
        self.assertTrue(valid_audit.is_valid)
        self.assertEqual(len(valid_audit.valid_citations), 2)

        # Audit invalid report
        invalid_audit = self.citation_auditor.audit_report(invalid_report_text, mock_retrieved_chunks)
        self.assertEqual(invalid_audit.citation_accuracy_score, 0.0)
        self.assertFalse(invalid_audit.is_valid)
        self.assertEqual(len(invalid_audit.unsupported_citations), 1)

        print(f"\n[Test 2 Pass] Citation Auditor Score: Valid={valid_audit.citation_accuracy_score}, Invalid={invalid_audit.citation_accuracy_score}")

    def test_03_report_orchestration(self):
        """Tests full end-to-end report generation pipeline"""
        patient_predictions = {
            "patient_id": "UCSF-PDGM-0391",
            "who_grade": "Grade 4",
            "idh_status": "mutated",
            "mgmt_methylation": "methylated",
            "codeletion_1p19q": "intact"
        }

        payload = self.orchestrator.generate_patient_report(patient_predictions)

        self.assertEqual(payload["patient_id"], "UCSF-PDGM-0391")
        self.assertIn("report", payload)
        self.assertIn("audit_metadata", payload)
        self.assertIn("llm_metadata", payload)

        report = payload["report"]
        self.assertIn("executive_summary", report)
        self.assertIn("predicted_biomarkers", report)
        self.assertIn("clinical_recommendations", report)

        audit = payload["audit_metadata"]
        self.assertGreaterEqual(audit["citation_accuracy_score"], 0.0)

        print("\n[Test 3 Pass] Generated Report Summary:")
        print(f"Executive Summary: {report.get('executive_summary')}")
        print(f"Citation Accuracy Score: {audit.get('citation_accuracy_score')}")
        print(f"LLM Provider: {payload['llm_metadata']['provider']} ({payload['llm_metadata']['model']})")

if __name__ == "__main__":
    unittest.main()
