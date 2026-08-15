from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

class BiomarkerProbability(BaseModel):
    prediction: str = Field(..., description="Predicted class or status")
    confidence: float = Field(..., description="Confidence score between 0.0 and 1.0")
    probabilities: Dict[str, float] = Field(default_factory=dict, description="Class probability distribution")
    risk_level: Optional[str] = Field("moderate", description="Clinical risk level: low, moderate, high")
    clinical_summary: Optional[str] = Field(None, description="Concise clinical implication summary")

class PredictionsPayload(BaseModel):
    who_grade: BiomarkerProbability
    idh_status: BiomarkerProbability
    mgmt_methylation: BiomarkerProbability
    codeletion_1p19q: BiomarkerProbability

class CaseStatusResponse(BaseModel):
    case_id: str
    status: str
    progress_percent: int
    current_stage_message: str
    error_message: Optional[str] = None
    is_complete: bool

class CaseSummary(BaseModel):
    case_id: str
    patient_number: Optional[int] = None
    status: str
    who_grade: Optional[str] = None
    idh_status: Optional[str] = None
    mgmt_status: Optional[str] = None
    codeletion_status: Optional[str] = None
    updated_at: Optional[str] = None

class CaseListResponse(BaseModel):
    total_count: int
    cases: List[CaseSummary]

class CaseDetailResponse(BaseModel):
    case_id: str
    patient_number: Optional[int] = None
    status: str
    progress_percent: int
    current_stage_message: str
    predictions: Optional[PredictionsPayload] = None
    gradcam_url: Optional[str] = None
    rag_report: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None

class ClusterPoint(BaseModel):
    case_id: str
    patient_number: Optional[int] = None
    x: float = Field(..., description="t-SNE Component 1 coordinate")
    y: float = Field(..., description="t-SNE Component 2 coordinate")
    who_grade: Optional[str] = "Grade 4"
    idh_status: Optional[str] = "wildtype"
    mgmt_status: Optional[str] = "unmethylated"
    codeletion_status: Optional[str] = "intact"
    is_current_case: bool = False

class ClusterAnalysisResponse(BaseModel):
    total_points: int
    clusters: List[ClusterPoint]
    feature_names: List[str] = Field(default_factory=list)

class UploadResponse(BaseModel):
    case_id: str
    status: str
    message: str
    files_found: List[str] = Field(default_factory=list)
    redirect_url: str

class HealthResponse(BaseModel):
    status: str
    database_connected: bool
    chroma_connected: bool
    models_loaded: bool

class APIErrorResponse(BaseModel):
    error: bool = True
    code: str
    message: str
    case_id: Optional[str] = None
