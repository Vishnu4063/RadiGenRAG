import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
from sqlalchemy import create_engine, Column, String, Integer, Text, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker, Session

from backend.app.core.config import settings

logger = logging.getLogger(__name__)

# Ensure vector store directory exists for SQLite database
db_path = Path(settings.DATABASE_URL.replace("sqlite:///", ""))
db_path.parent.mkdir(parents=True, exist_ok=True)

engine = create_engine(
    settings.DATABASE_URL,
    connect_args={"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class PatientCase(Base):
    """
    SQLAlchemy model representing a patient case, storing processing status,
    ML/DL predictions, Grad-CAM heatmap paths, and grounded RAG reports.
    """
    __tablename__ = "patients"

    case_id = Column(String(64), primary_key=True, index=True)
    patient_number = Column(Integer, index=True, nullable=True)
    status = Column(String(32), default="uploaded", index=True)
    progress_percent = Column(Integer, default=0)
    current_stage_message = Column(String(255), default="Case initialized")
    
    # Biomarker predictions stored as JSON strings
    who_grade_pred = Column(Text, nullable=True)
    idh_pred = Column(Text, nullable=True)
    mgmt_pred = Column(Text, nullable=True)
    codeletion_pred = Column(Text, nullable=True)
    
    # Heatmap and report outputs
    gradcam_path = Column(String(255), nullable=True)
    rag_report = Column(Text, nullable=True)
    error_message = Column(Text, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def to_dict(self) -> Dict[str, Any]:
        """Convert database model instance to dictionary"""
        def parse_json(val):
            if not val:
                return None
            try:
                return json.loads(val)
            except Exception:
                return val

        return {
            "case_id": self.case_id,
            "patient_number": self.patient_number,
            "status": self.status,
            "progress_percent": self.progress_percent,
            "current_stage_message": self.current_stage_message,
            "who_grade_pred": parse_json(self.who_grade_pred),
            "idh_pred": parse_json(self.idh_pred),
            "mgmt_pred": parse_json(self.mgmt_pred),
            "codeletion_pred": parse_json(self.codeletion_pred),
            "gradcam_path": self.gradcam_path,
            "rag_report": parse_json(self.rag_report),
            "error_message": self.error_message,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

def get_db():
    """FastAPI Dependency for database sessions"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def init_db():
    """Creates database tables and pre-seeds benchmark demo case if DB is empty"""
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables initialized successfully.")
    
    db = SessionLocal()
    try:
        seed_demo_case(db)
    finally:
        db.close()

def seed_demo_case(db: Session):
    """Pre-seeds benchmark patient case UCSF-PDGM-0391 if not present"""
    existing = db.query(PatientCase).filter(PatientCase.case_id == "UCSF-PDGM-0391").first()
    if not existing:
        demo_case = PatientCase(
            case_id="UCSF-PDGM-0391",
            patient_number=391,
            status="completed",
            progress_percent=100,
            current_stage_message="Analysis completed successfully",
            who_grade_pred=json.dumps({
                "prediction": "Grade 4",
                "confidence": 0.94,
                "probabilities": {"Grade 2": 0.01, "Grade 3": 0.05, "Grade 4": 0.94},
                "risk_level": "high",
                "clinical_summary": "Glioblastoma (WHO Grade 4) molecular characteristics."
            }),
            idh_pred=json.dumps({
                "prediction": "wildtype",
                "confidence": 0.91,
                "probabilities": {"wildtype": 0.91, "mutated": 0.09},
                "risk_level": "high",
                "clinical_summary": "IDH-wildtype status associated with aggressive clinical course."
            }),
            mgmt_pred=json.dumps({
                "prediction": "methylated",
                "confidence": 0.86,
                "probabilities": {"unmethylated": 0.14, "methylated": 0.86},
                "risk_level": "moderate",
                "clinical_summary": "MGMT promoter methylation suggests favorable response to Temozolomide."
            }),
            codeletion_pred=json.dumps({
                "prediction": "intact",
                "confidence": 0.98,
                "probabilities": {"intact": 0.98, "codeleted": 0.02},
                "risk_level": "low",
                "clinical_summary": "1p/19q intact consistent with astrocytic lineage."
            }),
            gradcam_path="data/output_saliency/UCSF-PDGM-0391_gradcam.png",
            rag_report=json.dumps({
                "executive_summary": "Patient UCSF-PDGM-0391 exhibits WHO Grade 4 IDH-wildtype glioblastoma features with MGMT promoter methylation and 1p/19q intact status.",
                "predicted_biomarkers": {
                    "who_grade": {"prediction": "Grade 4", "confidence": 0.94, "clinical_implication": "High-grade malignant diffuse glioma."},
                    "idh_status": {"prediction": "wildtype", "confidence": 0.91, "clinical_implication": "Standard Stupp protocol recommended."},
                    "mgmt_methylation": {"prediction": "methylated", "confidence": 0.86, "clinical_implication": "Predicts enhanced response to Temozolomide alkylating agent."},
                    "codeletion_1p19q": {"prediction": "intact", "confidence": 0.98, "clinical_implication": "Rules out oligodendroglioma classification."}
                },
                "guidelines_evidence": [
                    {
                        "biomarker": "IDH",
                        "source": "WHO_CNS5_2021.pdf",
                        "page": 12,
                        "quote": "IDH-wildtype glioblastoma WHO grade 4 is defined in adults with diffuse astrocytic glioma lacking IDH1/2 mutation. [WHO_CNS5_2021.pdf, p. 12]"
                    },
                    {
                        "biomarker": "MGMT",
                        "source": "NCCN_Oncology_2023.pdf",
                        "page": 28,
                        "quote": "MGMT promoter methylation is a predictive biomarker for benefit from temozolomide chemotherapy in high-grade glioma. [NCCN_Oncology_2023.pdf, p. 28]"
                    }
                ],
                "clinical_recommendations": [
                    "Initiate surgical resection followed by concurrent chemoradiotherapy with Temozolomide [NCCN_Oncology_2023.pdf, p. 28].",
                    "Confirm molecular subtyping via targeted NGS panel or IHC [WHO_CNS5_2021.pdf, p. 12]."
                ],
                "disclaimer": "RadiGenRAG clinical decision support only. Requires clinical verification."
            })
        )
        db.add(demo_case)
        db.commit()
        logger.info("Pre-seeded benchmark demo case UCSF-PDGM-0391.")

def get_patient_case(db: Session, case_id: str) -> Optional[PatientCase]:
    """Retrieve patient case by case_id"""
    return db.query(PatientCase).filter(PatientCase.case_id == case_id).first()

def list_patient_cases(db: Session, limit: int = 50, offset: int = 0) -> List[PatientCase]:
    """Retrieve list of patient cases ordered by update time"""
    return db.query(PatientCase).order_by(PatientCase.updated_at.desc()).offset(offset).limit(limit).all()

def update_case_progress(
    db: Session,
    case_id: str,
    status: str,
    progress_percent: int,
    stage_message: str,
    error_message: Optional[str] = None
):
    """Updates status, progress, and stage message for a case"""
    case = db.query(PatientCase).filter(PatientCase.case_id == case_id).first()
    if case:
        case.status = status
        case.progress_percent = progress_percent
        case.current_stage_message = stage_message
        if error_message:
            case.error_message = error_message
        case.updated_at = datetime.utcnow()
        db.commit()

def save_patient_case_results(
    db: Session,
    case_id: str,
    who_grade_pred: Dict[str, Any],
    idh_pred: Dict[str, Any],
    mgmt_pred: Dict[str, Any],
    codeletion_pred: Dict[str, Any],
    gradcam_path: str,
    rag_report: Optional[Dict[str, Any]] = None
):
    """Saves predictions, Grad-CAM path, and RAG report into SQLite"""
    case = db.query(PatientCase).filter(PatientCase.case_id == case_id).first()
    if not case:
        patient_num = None
        if "UCSF-PDGM-" in case_id:
            try:
                patient_num = int(case_id.split("UCSF-PDGM-")[1].split("_")[0])
            except Exception:
                pass
        case = PatientCase(case_id=case_id, patient_number=patient_num)
        db.add(case)

    case.who_grade_pred = json.dumps(who_grade_pred)
    case.idh_pred = json.dumps(idh_pred)
    case.mgmt_pred = json.dumps(mgmt_pred)
    case.codeletion_pred = json.dumps(codeletion_pred)
    case.gradcam_path = gradcam_path
    if rag_report:
        case.rag_report = json.dumps(rag_report)
    case.status = "completed"
    case.progress_percent = 100
    case.current_stage_message = "Analysis completed successfully"
    case.updated_at = datetime.utcnow()
    db.commit()
