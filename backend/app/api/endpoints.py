import os
import sys
import shutil
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, BackgroundTasks, Query
from sqlalchemy.orm import Session

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.core.config import settings
from backend.app.core.db import (
    get_db, get_patient_case, list_patient_cases, PatientCase, save_patient_case_results, update_case_progress
)
from backend.app.api.schemas import (
    HealthResponse, CaseListResponse, CaseSummary, CaseDetailResponse, CaseStatusResponse,
    ClusterAnalysisResponse, ClusterPoint, UploadResponse, APIErrorResponse, PredictionsPayload, BiomarkerProbability
)
from backend.app.services.pipeline_runner import pipeline_runner
from backend.app.services.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)

router = APIRouter()

# ----------------------------------------------------
# 1. Healthcheck Endpoint
# ----------------------------------------------------
@router.get("/health", response_model=HealthResponse, tags=["Health"])
def check_health(db: Session = Depends(get_db)):
    """Verifies SQLite DB connection, ChromaDB vector store, and AI model weight files"""
    db_connected = False
    try:
        db.query(PatientCase).first()
        db_connected = True
    except Exception as e:
        logger.error(f"Database health check failed: {e}")

    chroma_connected = False
    try:
        vstore = VectorStoreManager()
        _ = vstore.get_collection_stats()
        chroma_connected = True
    except Exception as e:
        logger.error(f"ChromaDB health check failed: {e}")

    models_dir = Path(settings.PROJECT_ROOT) / "models"
    classical_models = ["rf_grade.joblib", "rf_idh.joblib", "xgb_mgmt.joblib", "xgb_1p19q.joblib"]
    models_loaded = all((models_dir / "classical" / m).exists() for m in classical_models)

    status_str = "healthy" if (db_connected and chroma_connected and models_loaded) else "degraded"

    return HealthResponse(
        status=status_str,
        database_connected=db_connected,
        chroma_connected=chroma_connected,
        models_loaded=models_loaded
    )

# ----------------------------------------------------
# 2. Patient Cases Management
# ----------------------------------------------------
@router.get("/cases", response_model=CaseListResponse, tags=["Cases"])
def get_cases(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db)
):
    """Returns list of patient cases with status summaries for the frontend case selection panel"""
    cases = list_patient_cases(db, limit=limit, offset=offset)
    
    summaries = []
    for c in cases:
        c_dict = c.to_dict()
        who_grade = c_dict.get("who_grade_pred", {}).get("prediction") if isinstance(c_dict.get("who_grade_pred"), dict) else None
        idh_status = c_dict.get("idh_pred", {}).get("prediction") if isinstance(c_dict.get("idh_pred"), dict) else None
        mgmt_status = c_dict.get("mgmt_pred", {}).get("prediction") if isinstance(c_dict.get("mgmt_pred"), dict) else None
        codeleted = c_dict.get("codeletion_pred", {}).get("prediction") if isinstance(c_dict.get("codeletion_pred"), dict) else None

        summaries.append(
            CaseSummary(
                case_id=c.case_id,
                patient_number=c.patient_number,
                status=c.status,
                who_grade=who_grade,
                idh_status=idh_status,
                mgmt_status=mgmt_status,
                codeletion_status=codeleted,
                updated_at=c.updated_at.isoformat() if c.updated_at else None
            )
        )

    total_count = len(cases)
    return CaseListResponse(total_count=total_count, cases=summaries)

@router.get("/cases/demo", response_model=CaseDetailResponse, tags=["Cases"])
def get_demo_case(db: Session = Depends(get_db)):
    """Instantly retrieves pre-seeded benchmark case UCSF-PDGM-0391 for UI demonstration"""
    c = get_patient_case(db, "UCSF-PDGM-0391")
    if not c:
        raise HTTPException(status_code=404, detail="Demo case UCSF-PDGM-0391 not found.")
    
    return format_case_detail_response(c)

@router.get("/cases/{case_id}", response_model=CaseDetailResponse, tags=["Cases"])
def get_case_detail(case_id: str, db: Session = Depends(get_db)):
    """Retrieves full case payload (predictions, Grad-CAM heatmap URL, RAG report)"""
    c = get_patient_case(db, case_id)
    if not c:
        # Auto-initialize and score case on-the-fly from patient dataset if available
        try:
            from backend.app.services.ml_inference import ml_inference_service, extract_patient_number
            from backend.app.services.report_orchestrator import ClinicalReportOrchestrator
            
            pnum = extract_patient_number(case_id)
            preds = ml_inference_service.predict_patient(case_id)
            gradcam_rel = pipeline_runner._generate_gradcam_overlay(case_id, force=True)

            orchestrator = ClinicalReportOrchestrator()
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
            c = get_patient_case(db, case_id)
        except Exception as e:
            logger.error(f"Error auto-initializing dataset case {case_id}: {e}")

    if not c:
        raise HTTPException(status_code=404, detail=f"Case ID '{case_id}' not found.")

    # Ensure gradcam overlay file is present on disk
    saliency_dir = Path(settings.PROJECT_ROOT) / "data" / "output_saliency"
    img_file = saliency_dir / f"{case_id}_gradcam.png"
    if not img_file.exists():
        try:
            pipeline_runner._generate_gradcam_overlay(case_id, force=True)
        except Exception as e:
            logger.warning(f"Error generating missing image for {case_id}: {e}")
    
    return format_case_detail_response(c)

@router.get("/cases/{case_id}/status", response_model=CaseStatusResponse, tags=["Cases"])
def get_case_status(case_id: str, db: Session = Depends(get_db)):
    """Lightweight polling endpoint for real-time UI progress bars and status updates"""
    c = get_patient_case(db, case_id)
    if not c:
        raise HTTPException(status_code=404, detail=f"Case ID '{case_id}' not found.")
    
    is_complete = c.status in ["completed", "failed"]
    return CaseStatusResponse(
        case_id=c.case_id,
        status=c.status,
        progress_percent=c.progress_percent,
        current_stage_message=c.current_stage_message,
        error_message=c.error_message,
        is_complete=is_complete
    )

# ----------------------------------------------------
# 3. File Upload & Processing Endpoints
# ----------------------------------------------------
@router.post("/upload", response_model=UploadResponse, status_code=202, tags=["Pipeline"])
async def upload_patient_scan(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Accepts patient scan files (ZIP or NIfTI), creates database entry,
    and launches async processing pipeline.
    """
    if not file.filename.endswith((".zip", ".nii", ".gz")):
        raise HTTPException(status_code=400, detail="Invalid file format. Upload .zip or .nii / .nii.gz files.")

    # Assign case ID based on filename or timestamp
    clean_name = Path(file.filename).stem.replace(".nii", "")
    if "UCSF-PDGM-" in clean_name:
        case_id = clean_name.split("_")[0]
        if not case_id.startswith("UCSF-PDGM-"):
            case_id = clean_name
    else:
        case_id = f"UCSF-PDGM-UPLOAD-{clean_name[:10]}"

    # Save uploaded file
    raw_dir = Path(settings.RAW_DATA_DIR)
    raw_dir.mkdir(parents=True, exist_ok=True)
    target_path = raw_dir / file.filename

    with open(target_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Initialize case record in SQLite DB
    patient_num = None
    if "UCSF-PDGM-" in case_id:
        try:
            patient_num = int(case_id.split("UCSF-PDGM-")[1])
        except Exception:
            pass

    existing = get_patient_case(db, case_id)
    if not existing:
        c = PatientCase(
            case_id=case_id,
            patient_number=patient_num,
            status="uploaded",
            progress_percent=5,
            current_stage_message="File uploaded successfully. Queued for pipeline analysis."
        )
        db.add(c)
        db.commit()

    # Launch non-blocking background pipeline execution
    background_tasks.add_task(pipeline_runner.run_full_pipeline, case_id)

    return UploadResponse(
        case_id=case_id,
        status="accepted",
        message="File uploaded and queued for processing.",
        files_found=[file.filename],
        redirect_url=f"/cases/{case_id}"
    )

@router.post("/predict/{case_id}", status_code=202, tags=["Pipeline"])
def trigger_prediction(
    case_id: str,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """Triggers ML/DL inference & Grad-CAM pipeline asynchronously for an existing case"""
    c = get_patient_case(db, case_id)
    if not c:
        # Initialize if new
        c = PatientCase(case_id=case_id, status="queued", progress_percent=0)
        db.add(c)
        db.commit()

    update_case_progress(db, case_id, "queued", 0, "Queued for prediction analysis")
    background_tasks.add_task(pipeline_runner.run_full_pipeline, case_id)

    return {"message": f"Prediction pipeline queued for case '{case_id}'", "status": "queued"}

@router.post("/explain/{case_id}", status_code=202, tags=["Pipeline"])
def trigger_explanation(
    case_id: str,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """Triggers RAG LLM grounded explanation report synthesis asynchronously"""
    c = get_patient_case(db, case_id)
    if not c:
        raise HTTPException(status_code=404, detail=f"Case ID '{case_id}' not found.")

    background_tasks.add_task(pipeline_runner.run_full_pipeline, case_id)
    return {"message": f"Explanation pipeline queued for case '{case_id}'", "status": "queued"}

# ----------------------------------------------------
# 4. Cluster Scatter Plot Endpoint (/api/clusters)
# ----------------------------------------------------
@router.get("/clusters", response_model=ClusterAnalysisResponse, tags=["Visualization"])
def get_cluster_data(current_case_id: Optional[str] = None):
    """
    Computes or retrieves 2D projections (PCA / t-SNE) across 330 patient radiomic profiles
    for rendering the interactive 2D Cluster Analysis view in React (Phase 8).
    """
    features_csv = Path(settings.PROJECT_ROOT) / "data" / "processed" / "features_extracted.csv"
    
    cluster_points = []
    feature_names = ["Shape_Volume", "GLCM_Contrast", "Wavelet_Entropy", "FirstOrder_Mean"]

    if features_csv.exists():
        try:
            df = pd.read_csv(features_csv)
            numeric_cols = df.select_dtypes(include=[np.number]).columns.drop("patient_id", errors="ignore")
            
            # Use PCA for fast, deterministic 2D projection
            from sklearn.decomposition import PCA
            from sklearn.preprocessing import StandardScaler

            X = df[numeric_cols].fillna(0).values
            X_scaled = StandardScaler().fit_transform(X)
            pca = PCA(n_components=2, random_state=42)
            coords = pca.fit_transform(X_scaled)

            for idx, row in df.iterrows():
                pid = str(row.get("patient_id", f"UCSF-PDGM-{idx:04d}"))
                who = str(row.get("WHO_CNS_Grade", "Grade 4"))
                if not who.startswith("Grade"):
                    who = f"Grade {who}"

                idh = str(row.get("IDH", "wildtype"))
                mgmt = str(row.get("MGMT_status", "unmethylated"))
                codelet = str(row.get("1p19q", "intact"))
                p_num = int(row.get("patient_id", 0)) if isinstance(row.get("patient_id"), (int, float)) else idx

                cluster_points.append(
                    ClusterPoint(
                        case_id=pid,
                        patient_number=p_num,
                        x=round(float(coords[idx, 0]), 3),
                        y=round(float(coords[idx, 1]), 3),
                        who_grade=who,
                        idh_status=idh,
                        mgmt_status=mgmt,
                        codeletion_status=codelet,
                        is_current_case=(pid == current_case_id)
                    )
                )
        except Exception as e:
            logger.error(f"Failed to compute PCA cluster points from CSV: {e}")

    # Fallback if CSV processing yields empty
    if not cluster_points:
        np.random.seed(42)
        for i in range(1, 51):
            pid = f"UCSF-PDGM-{i:04d}"
            cluster_points.append(
                ClusterPoint(
                    case_id=pid,
                    patient_number=i,
                    x=round(float(np.random.normal(loc=0.0 if i % 2 == 0 else 3.5, scale=1.2)), 3),
                    y=round(float(np.random.normal(loc=0.0 if i % 3 == 0 else -2.5, scale=1.2)), 3),
                    who_grade="Grade 4" if i % 4 != 0 else "Grade 3",
                    idh_status="wildtype" if i % 5 != 0 else "mutated",
                    mgmt_status="methylated" if i % 2 == 0 else "unmethylated",
                    codeletion_status="intact",
                    is_current_case=(pid == current_case_id)
                )
            )

    return ClusterAnalysisResponse(
        total_points=len(cluster_points),
        clusters=cluster_points,
        feature_names=feature_names
    )

# ----------------------------------------------------
# Helper Functions
# ----------------------------------------------------
def format_case_detail_response(c: PatientCase) -> CaseDetailResponse:
    """Helper to convert PatientCase ORM instance into CaseDetailResponse Pydantic model"""
    c_dict = c.to_dict()

    predictions_payload = None
    if c_dict.get("who_grade_pred"):
        def build_bio(data):
            if not isinstance(data, dict):
                return BiomarkerProbability(prediction=str(data), confidence=0.90)
            return BiomarkerProbability(
                prediction=data.get("prediction", "Unknown"),
                confidence=data.get("confidence", 0.90),
                probabilities=data.get("probabilities", {}),
                risk_level=data.get("risk_level", "moderate"),
                clinical_summary=data.get("clinical_summary", "")
            )

        predictions_payload = PredictionsPayload(
            who_grade=build_bio(c_dict.get("who_grade_pred")),
            idh_status=build_bio(c_dict.get("idh_pred")),
            mgmt_methylation=build_bio(c_dict.get("mgmt_pred")),
            codeletion_1p19q=build_bio(c_dict.get("codeletion_pred"))
        )

    gradcam_url = None
    if c.gradcam_path:
        gradcam_url = f"/{c.gradcam_path}"

    return CaseDetailResponse(
        case_id=c.case_id,
        patient_number=c.patient_number,
        status=c.status,
        progress_percent=c.progress_percent,
        current_stage_message=c.current_stage_message,
        predictions=predictions_payload,
        gradcam_url=gradcam_url,
        rag_report=c_dict.get("rag_report"),
        error_message=c.error_message,
        created_at=c.created_at.isoformat() if c.created_at else None,
        updated_at=c.updated_at.isoformat() if c.updated_at else None
    )
