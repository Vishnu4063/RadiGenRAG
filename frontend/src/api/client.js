/**
 * RadiGenRAG-Oncology API Client
 * Connects React frontend directly to the FastAPI backend endpoints
 */

const BASE_URL = '/api';

/**
 * Checks system health: SQLite DB, ChromaDB vector store, and AI model weights
 */
export async function fetchHealth() {
  try {
    const res = await fetch(`${BASE_URL}/health`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    console.error('Failed to fetch health status:', err);
    return {
      status: 'degraded',
      database_connected: false,
      chroma_connected: false,
      models_loaded: false,
    };
  }
}

/**
 * Retrieves list of available patient cases
 */
export async function fetchCases(limit = 50, offset = 0) {
  try {
    const res = await fetch(`${BASE_URL}/cases?limit=${limit}&offset=${offset}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    console.error('Failed to fetch cases list:', err);
    return { total_count: 0, cases: [] };
  }
}

/**
 * Retrieves pre-seeded benchmark demo case (UCSF-PDGM-0391)
 */
export async function fetchDemoCase() {
  const res = await fetch(`${BASE_URL}/cases/demo`);
  if (!res.ok) throw new Error(`HTTP ${res.status}: Failed to fetch demo case`);
  return await res.json();
}

/**
 * Retrieves full details for a case by ID
 */
export async function fetchCaseDetail(caseId) {
  const res = await fetch(`${BASE_URL}/cases/${encodeURIComponent(caseId)}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}: Case '${caseId}' not found`);
  return await res.json();
}

/**
 * Lightweight polling endpoint for tracking async pipeline progress
 */
export async function pollCaseStatus(caseId) {
  const res = await fetch(`${BASE_URL}/cases/${encodeURIComponent(caseId)}/status`);
  if (!res.ok) throw new Error(`HTTP ${res.status}: Failed to fetch status for '${caseId}'`);
  return await res.json();
}

/**
 * Triggers ML inference and Grad-CAM generation pipeline
 */
export async function triggerPredict(caseId) {
  const res = await fetch(`${BASE_URL}/predict/${encodeURIComponent(caseId)}`, {
    method: 'POST',
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}: Failed to trigger prediction`);
  return await res.json();
}

/**
 * Triggers RAG LLM grounded explanation synthesis
 */
export async function triggerExplain(caseId) {
  const res = await fetch(`${BASE_URL}/explain/${encodeURIComponent(caseId)}`, {
    method: 'POST',
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}: Failed to trigger explanation`);
  return await res.json();
}

/**
 * Uploads patient scan file (ZIP or NIfTI) and launches async processing
 */
export async function uploadScan(file) {
  const formData = new FormData();
  formData.append('file', file);

  const res = await fetch(`${BASE_URL}/upload`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    const errData = await res.json().catch(() => ({}));
    throw new Error(errData.message || `Upload failed with HTTP ${res.status}`);
  }
  return await res.json();
}

/**
 * Retrieves 2D PCA cluster coordinates for cohort exploration
 */
export async function fetchClusters(currentCaseId = '') {
  try {
    const url = currentCaseId
      ? `${BASE_URL}/clusters?current_case_id=${encodeURIComponent(currentCaseId)}`
      : `${BASE_URL}/clusters`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    console.error('Failed to fetch cluster coordinates:', err);
    return { total_points: 0, clusters: [], feature_names: [] };
  }
}
