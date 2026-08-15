import sys
import logging
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.core.config import settings
from backend.app.core.db import init_db
from backend.app.api import endpoints

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("radigenrag")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan context manager handling startup and shutdown events"""
    logger.info("Initializing RadiGenRAG Backend API Services...")
    init_db()
    logger.info("RadiGenRAG Backend API initialized and ready.")
    yield
    logger.info("Shutting down RadiGenRAG Backend API Services...")

# Initialize FastAPI Application
app = FastAPI(
    title="RadiGenRAG-Oncology Backend API",
    description="REST API serving multiparametric MRI radiomics, 3D ResNet biomarker predictions, Grad-CAM saliency, and grounded RAG clinical reports.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# ----------------------------------------------------
# 1. CORS Configuration for React Frontend Integration
# ----------------------------------------------------
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "*"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------------------------------
# 2. Static File Serving for Grad-CAM Heatmaps
# ----------------------------------------------------
saliency_dir = Path(settings.PROJECT_ROOT) / "data" / "output_saliency"
saliency_dir.mkdir(parents=True, exist_ok=True)

app.mount("/saliency", StaticFiles(directory=str(saliency_dir)), name="saliency")
app.mount("/data/output_saliency", StaticFiles(directory=str(saliency_dir)), name="data_saliency")

# ----------------------------------------------------
# 3. Global Error Handling Boundaries
# ----------------------------------------------------
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Formats HTTP exceptions into clean UI-compatible JSON error payloads"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": True,
            "code": f"HTTP_{exc.status_code}",
            "message": exc.detail,
            "path": request.url.path
        }
    )

@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Intercepts unhandled server exceptions, logs stack trace, and returns clean error JSON"""
    logger.error(f"Unhandled exception at {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": True,
            "code": "INTERNAL_SERVER_ERROR",
            "message": "An internal error occurred during backend execution.",
            "details": str(exc),
            "path": request.url.path
        }
    )

# ----------------------------------------------------
# 4. Route Registration
# ----------------------------------------------------
app.include_router(endpoints.router, prefix="/api")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8000, reload=True)
