import os
import sys
import json
import logging
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.core.db import SessionLocal, PatientCase, save_patient_case_results
from backend.app.services.ml_inference import ml_inference_service, extract_patient_number
from backend.app.services.report_orchestrator import ClinicalReportOrchestrator
from backend.app.services.pipeline_runner import pipeline_runner

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("sync_db_cases")

def sync_cases():
    db = SessionLocal()
    orchestrator = ClinicalReportOrchestrator()

    # Priority cohort of patients to sync in DB for rich UI browsing
    target_cases = [
        "UCSF-PDGM-0124",
        "UCSF-PDGM-0101",
        "UCSF-PDGM-0391",
        "UCSF-PDGM-0023",
        "UCSF-PDGM-0025",
        "UCSF-PDGM-0031",
        "UCSF-PDGM-0040",
        "UCSF-PDGM-0045",
        "UCSF-PDGM-0058",
        "UCSF-PDGM-0061"
    ]

    for case_id in target_cases:
        pnum = extract_patient_number(case_id)
        logger.info(f"Scoring and syncing case {case_id} with retrained models...")
        
        # 1. Model inference
        preds = ml_inference_service.predict_patient(case_id)
        
        # 2. Grad-CAM
        gradcam_rel = pipeline_runner._generate_gradcam_overlay(case_id)
        
        # 3. RAG report
        rep = orchestrator.generate_patient_report({
            "patient_id": case_id,
            "who_grade": preds["who_grade"]["prediction"],
            "idh_status": preds["idh_status"]["prediction"],
            "mgmt_methylation": preds["mgmt_methylation"]["prediction"],
            "codeletion_1p19q": preds["codeletion_1p19q"]["prediction"]
        })
        rag_dict = rep.get("report", {})
        rag_dict["audit_metadata"] = rep.get("audit_metadata")
        rag_dict["llm_metadata"] = rep.get("llm_metadata")
        rag_dict["retrieved_context_summary"] = rep.get("retrieved_context_summary")

        # 4. Save/update case in DB
        existing = db.query(PatientCase).filter(PatientCase.case_id == case_id).first()
        if not existing:
            c = PatientCase(
                case_id=case_id,
                patient_number=pnum,
                status="completed",
                progress_percent=100,
                current_stage_message="Analysis completed with retrained models"
            )
            db.add(c)
            db.commit()

        save_patient_case_results(
            db=db,
            case_id=case_id,
            who_grade_pred=preds["who_grade"],
            idh_pred=preds["idh_status"],
            mgmt_pred=preds["mgmt_methylation"],
            codeletion_pred=preds["codeletion_1p19q"],
            gradcam_path=gradcam_rel,
            rag_report=rag_dict
        )
        logger.info(f"Case {case_id} synced successfully.")

    db.close()
    logger.info("All target cases synced in SQLite database.")

if __name__ == "__main__":
    sync_cases()
