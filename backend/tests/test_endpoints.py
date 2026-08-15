import sys
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.core.db import init_db
from backend.app.main import app

# Ensure database tables and pre-seeded demo patient case exist before running tests
init_db()

client = TestClient(app)

def test_health_endpoint():
    """Test healthcheck endpoint returns 200 OK and valid status object"""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "database_connected" in data
    assert "chroma_connected" in data
    assert "models_loaded" in data
    assert data["database_connected"] is True

def test_cors_preflight_headers():
    """Test CORS headers are returned correctly for React frontend origin"""
    response = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") in ["http://localhost:5173", "*"]

def test_cases_list_endpoint():
    """Test fetching cases list endpoint returns valid structure"""
    response = client.get("/api/cases")
    assert response.status_code == 200
    data = response.json()
    assert "total_count" in data
    assert "cases" in data
    assert isinstance(data["cases"], list)
    assert data["total_count"] >= 1

def test_demo_case_endpoint():
    """Test fetching pre-seeded demo case UCSF-PDGM-0391"""
    response = client.get("/api/cases/demo")
    assert response.status_code == 200
    data = response.json()
    assert data["case_id"] == "UCSF-PDGM-0391"
    assert data["status"] == "completed"
    assert data["progress_percent"] == 100
    assert data["predictions"] is not None
    assert data["predictions"]["who_grade"]["prediction"] == "Grade 4"
    assert data["predictions"]["idh_status"]["prediction"] == "wildtype"
    assert data["rag_report"] is not None

def test_case_detail_endpoint():
    """Test fetching single case detail by case_id"""
    response = client.get("/api/cases/UCSF-PDGM-0391")
    assert response.status_code == 200
    data = response.json()
    assert data["case_id"] == "UCSF-PDGM-0391"
    assert "gradcam_url" in data

def test_case_status_polling_endpoint():
    """Test lightweight progress status polling endpoint"""
    response = client.get("/api/cases/UCSF-PDGM-0391/status")
    assert response.status_code == 200
    data = response.json()
    assert data["case_id"] == "UCSF-PDGM-0391"
    assert data["is_complete"] is True
    assert data["progress_percent"] == 100

def test_clusters_endpoint():
    """Test 2D cluster analysis scatter plot data endpoint"""
    response = client.get("/api/clusters?current_case_id=UCSF-PDGM-0391")
    assert response.status_code == 200
    data = response.json()
    assert "total_points" in data
    assert "clusters" in data
    assert data["total_points"] > 0
    
    first_point = data["clusters"][0]
    assert "x" in first_point
    assert "y" in first_point
    assert "case_id" in first_point
    assert "who_grade" in first_point

def test_upload_invalid_format_returns_400():
    """Test uploading an invalid file format returns HTTP 400 error boundary"""
    files = {"file": ("test.txt", b"invalid content", "text/plain")}
    response = client.post("/api/upload", files=files)
    assert response.status_code == 400
    data = response.json()
    assert data["error"] is True
    assert "Invalid file format" in data["message"]

def test_non_existent_case_returns_404():
    """Test querying non-existent case returns HTTP 404"""
    response = client.get("/api/cases/NON_EXISTENT_9999")
    assert response.status_code == 404
    data = response.json()
    assert data["error"] is True
    assert "not found" in data["message"].lower()

if __name__ == "__main__":
    pytest.main(["-v", __file__])
