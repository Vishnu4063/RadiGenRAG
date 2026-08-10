# RadiGenRAG-Oncology: Project Development Plan

This document outlines the end-to-end development roadmap, architectural guidelines, and data verification steps for **RadiGenRAG-Oncology**, a final-year MSc Software Systems dissertation project. The system non-invasively predicts glioma molecular subtyping from multiparametric MRI and generates natural-language clinical reports backed by retrieved scientific literature.

---

## 1. Executive Summary & Scope

### Core Objective
Can routine, non-invasive multiparametric MRI (mpMRI) features approximate expensive molecular subtyping in glioma? The system addresses this via two decoupled layers:
1. **The Machine Learning (ML/DL) Layer**: Analyzes structural MRI sequences to predict WHO Grade, IDH status, MGMT methylation status, and 1p/19q co-deletion.
2. **The RAG & LLM Layer**: Extracts predictions from the ML layer, queries a clinical guidelines database, retrieves peer-reviewed clinical context, and synthesizes a citation-grounded clinical support report.

> [!IMPORTANT]
> **Separation of Concerns**: The LLM must never make clinical inferences directly from imaging. The ML models predict the biomarkers, and the RAG/LLM layer explains them using only retrieved evidence.

---

## 2. Prerequisites & Technical Setup

Before starting implementation, ensure the following keys, dependencies, and packages are available:

### 2.1 API Keys
*   `OPENAI_API_KEY`: Required for indexing embeddings (`text-embedding-3-small`) and query generation / synthesis (`gpt-4o`).
*   `ANTHROPIC_API_KEY` (Optional fallback): Used for Claude 3.5 Sonnet validation runs.

### 2.2 Pre-trained Models
*   **Volumetric Feature Encoder**: 3D ResNet-50 or Custom 3D CNN (initialized with MedicalNet weights or trained from scratch on UCSF-PDGM).
*   **Vector Embeddings**: `all-MiniLM-L6-v2` (offline vectorizer for offline development) or `text-embedding-3-small` (online OpenAI vectorizer).
*   **Generative Model**: `gpt-4o` (primary) or `claude-3-5-sonnet` (high-fidelity reasoning).

### 2.3 Libraries & Core Dependencies
```text
# Neuroimaging & Math
nibabel>=5.2.0
SimpleITK>=2.3.1
numpy>=1.24.0
opencv-python>=4.9.0

# Feature Extraction & Machine Learning
pyradiomics>=3.1.0
scikit-learn>=1.4.0
xgboost>=2.0.3
pandas>=2.2.0
openpyxl>=3.1.5

# Deep Learning & Saliency
torch>=2.2.0
torchvision>=0.17.0
pytorch-gradcam>=1.0.0

# Vector Database, RAG & Backend
chromadb>=0.4.24
langchain>=0.1.12
langchain-openai>=0.0.8
langchain-community>=0.0.28
fastapi>=0.110.0
uvicorn>=0.28.0
pydantic>=2.6.4
sqlite3

# Frontend
React.js (via Vite)
Tailwind CSS
Recharts
lucide-react
```

---

## 3. Workspace Data Audit & Validation Findings

A comprehensive audit of the workspace folders and metadata has revealed key structure and data distribution details that must be handled programmatically:

### 3.1 Patient ID Padding Mismatch
*   **Metadata Spreadsheet (`UCSF-PDGM-metadata_v5-processed.xlsx`)**: Patient IDs are padded to 3 digits (e.g., `UCSF-PDGM-004`, `UCSF-PDGM-023`, `UCSF-PDGM-351`).
*   **Patient Folders (`d:\RadiGenRAG\ValidPatients`)**: Folders are padded to 4 digits (e.g., `UCSF-PDGM-0023_nifti`).
*   **Normalization Logic**: To link folders to spreadsheet rows, extract the integer portion using regex `UCSF-PDGM-(\d+)` and convert to the target format (e.g. padding to 3 digits for Excel lookups and 4 digits for NIfTI file lookups).

### 3.2 Longitudinal / Follow-Up Scan Handling
Six patients have longitudinal scans (denoted by the `_FU` suffix in the folder name). They share the same parent patient ID in the spreadsheet and thus share the same molecular ground truth:
1.  `UCSF-PDGM-0391_FU016d_nifti` and `UCSF-PDGM-0391_nifti`
2.  `UCSF-PDGM-0396_FU175d_nifti` and `UCSF-PDGM-0396_nifti`
3.  `UCSF-PDGM-0409_FU001d_nifti` and `UCSF-PDGM-0409_nifti`
4.  `UCSF-PDGM-0429_FU003d_nifti` and `UCSF-PDGM-0429_nifti`
5.  `UCSF-PDGM-0431_FU001d_nifti` and `UCSF-PDGM-0431_nifti`
6.  `UCSF-PDGM-0433_FU007d_nifti` and `UCSF-PDGM-0433_nifti`

*   **File Naming Rule**: Inside follow-up folders, files are prefixed with the full folder name (e.g. `UCSF-PDGM-0391_FU016d_FLAIR.nii`). The reader must load paths as `[Folder_Name]_[Sequence].nii`.
*   **Leakage Prevention**: During dataset partitioning, splitting **must be done at the patient level** (by patient integer ID, e.g., 391) rather than scan/folder level. Both baseline and follow-up folders for a patient must remain in the same split (either Train, Val, or Test).

### 3.3 Cohort Biomarker Distribution & Class Imbalances
The 330 valid patient scans are distributed as follows:

*   **WHO CNS Grade (Highly Imbalanced)**:
    *   Grade 4 (GBM): 299 patients (90.6%)
    *   Grade 3: 23 patients (7.0%)
    *   Grade 2: 8 patients (2.4%)
*   **MGMT status**:
    *   Positive (Methylated): 240 patients (72.7%)
    *   Negative (Unmethylated): 90 patients (27.3%)
*   **1p/19q co-deletion (Severely Imbalanced)**:
    *   Intact (Non-codeleted): 327 patients (99.1%)
    *   Relative co-deletion: 2 patients (0.6%)
    *   Co-deletion: 1 patient (0.3%)
*   **IDH status**:
    *   Wildtype: 293 patients (88.8%)
    *   Mutated: 37 patients (11.2%), consisting of:
        *   `IDH1 p.R132H`: 22
        *   `IDH1 p.R132C`: 5
        *   `mutated (NOS)`: 4
        *   `IDH1 p.R132G`: 3
        *   `IDH1 p.R132S`: 2
        *   `IDH2 p.Arg172Trp`: 1

*   **Mitigation Requirement**: Implement class-weighted loss and balanced batch sampling in PyTorch, and stratified cross-validation for classical ML models. Report recall, specificity, and F1-score for each class rather than simple accuracy.

---

## 4. Chronological Execution Roadmap & Verification Steps

The implementation is structured as an ordering of steps. Each phase has its own task breakdown and specific, run-ready verification scripts or procedures.

```
                  CHRONOLOGICAL RELATIONSHIPS:
                  
  [Phase 1: Project Setup] ──> [Phase 2: Data Preprocessing & Radiomics]
                                                │
                                                ├──> [Phase 3: Classical ML Classifiers]
                                                │
                                                └──> [Phase 4: Deep Learning & Grad-CAM]
                                                                  │
  [Phase 5: RAG Corpus Indexing] ──> [Phase 6: LLM & LangChain] <─┘
                                                │
                                                └──> [Phase 7: Backend FastAPI Service]
                                                                  │
                                                     [Phase 8: React Dashboard UI]
                                                                  │
                                                     [Phase 9: Integration & Audit]
```

---

### Phase 1: Project Initialization & Directory Structure Setup

Set up the underlying directory patterns, execution environment, and config parameters to establish a clean framework for the API and model modules.

#### 1.1 Chronological Tasks
1.  Initialize a virtual environment with Python 3.10 and activate it:
    ```bash
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    ```
2.  Install dependencies listed in `requirements.txt` (see §2.3).
3.  Create the standard directory structure:
    ```text
    RadiGenRAG/
    ├── backend/
    │   ├── app/
    │   │   ├── api/          # FastAPI routes
    │   │   ├── core/         # Config and database setups
    │   │   ├── models/       # ML/DL scoring functions
    │   │   └── services/     # RAG and text generation
    │   └── tests/            # Test suite
    ├── frontend/
    │   ├── src/
    │   │   ├── components/   # Visual panels, sliders, charts
    │   │   └── views/        # Dashboard page, clusters page
    │   └── package.json
    ├── data/
    │   ├── raw/              # Link or copy to ValidPatients folder
    │   ├── processed/        # Extracted features CSV files
    │   └── output_saliency/  # Output Grad-CAM PNG heatmaps
    ├── models/
    │   ├── classical/        # Saved Scikit-learn/XGBoost weights
    │   └── deep/             # PyTorch ResNet checkpoints
    └── vector_store/         # SQLite DB and ChromaDB local vector storage
    ```
4.  Configure `.env` file containing configuration keys:
    ```ini
    OPENAI_API_KEY=your-openai-api-key
    RAW_DATA_DIR=d:/RadiGenRAG/ValidPatients
    METADATA_FILE=d:/RadiGenRAG/UCSF-PDGM-metadata_v5-processed.xlsx
    DATABASE_URL=sqlite:///./vector_store/radigenrag.db
    CHROMA_DB_DIR=./vector_store/chroma
    ```

#### 1.2 Verification Steps
1.  Create and run a verification script `tests/verify_env.py` to assert that all libraries and configurations are loaded successfully:
    ```python
    # tests/verify_env.py
    import os
    import sys
    import torch
    
    required = ["nibabel", "SimpleITK", "radiomics", "sklearn", "xgboost", "pandas", "chromadb", "fastapi"]
    missing = []
    for lib in required:
        try:
            __import__(lib)
        except ImportError:
            missing.append(lib)
            
    print("=== Environment Verification ===")
    print(f"Python version: {sys.version}")
    print(f"PyTorch CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    print(f"Missing libraries: {missing if missing else 'None'}")
    
    assert not missing, f"Missing required libraries: {missing}"
    print("Verification Successful!")
    ```
2.  Run the command:
    ```bash
    python tests/verify_env.py
    ```
3.  *Success Metric*: Script returns zero errors and confirms that PyTorch CUDA and all required libraries load successfully.

---

### Phase 2: Data Preprocessing & Radiomic Feature Extraction

Construct the pipeline to ingest, align, and clean the multi-modal MRI scans, then compute texture and shape metrics from the segmented tumor regions.

#### 2.1 Chronological Tasks
1.  Write a script `backend/app/core/loader.py` containing:
    *   An ID Normalizer translating 3-digit Excel IDs (e.g. `UCSF-PDGM-023`) to 4-digit folder lookups (e.g. `UCSF-PDGM-0023_nifti`).
    *   A file resolver loading sequence files using their full folder prefix (e.g., `UCSF-PDGM-0391_FU016d_FLAIR.nii`).
2.  Write the preprocessor class using SimpleITK:
    *   Reorient to standard physical orientation (LPS or RAS).
    *   Resample voxel sizes to isotropic $1\text{mm} \times 1\text{mm} \times 1\text{mm}$ resolution using `sitk.sitkLinear` for images and `sitk.sitkNearestNeighbor` for segmentations.
    *   Align T1, T2, and FLAIR volumes to the spatial grid of the T1c volume.
    *   Apply Z-score intensity normalization: $I_{norm} = \frac{I - \mu}{\sigma}$ calculated strictly inside the non-zero brain mask region.
3.  Write the feature extractor `backend/app/models/extract_radiomics.py` which instantiates PyRadiomics:
    *   Specify feature extraction configuration file (`pyradiomics_config.yaml`):
        ```yaml
        setting:
          binWidth: 25
          resampledPixelSpacing: [1, 1, 1]
          interpolator: 'sitkLinear'
        imageType:
          Original: {}
          Wavelet: {}
          LoG: {sigma: [1.0, 2.0, 3.0]}
        featureClass:
          shape:
          firstorder:
          glcm:
          glrlm:
          glszm:
        ```
    *   Run extraction on all 330 patients and output the structured dataset to `data/processed/features_extracted.csv`.

#### 2.2 Verification Steps
1.  Create a verification script `tests/test_preprocessor.py` that processes a test case (`UCSF-PDGM-0391_FU016d_nifti`):
    *   Assert loaded NIfTI files match coordinate orientation.
    *   Assert shape of aligned outputs is identical (e.g. `240, 240, 155` for all modalities).
    *   Verify PyRadiomics returns non-null metrics (GLCM contrast, first-order mean, volume).
2.  Execute the verification test:
    ```bash
    python -m unittest tests/test_preprocessor.py
    ```
3.  *Success Metric*: The test passes and `data/processed/features_extracted.csv` contains 330 rows, with no empty cells.

---

### Phase 3: Classical ML Classifier Pipeline & Baseline Evaluation

Develop the classical ML models using scikit-learn and xgboost to create the baseline biomarker classifiers.

#### 3.1 Chronological Tasks
1.  Implement split-handling in `backend/app/models/split_data.py`:
    *   Perform a patient-level split (80% train, 20% test).
    *   Group longitudinal cases together by their integer ID (e.g., patient `391` baseline and follow-up must be assigned to the same split).
2.  Create training script `backend/app/models/train_classical.py`:
    *   Train Random Forest and XGBoost classifiers on `features_extracted.csv`.
    *   Use Stratified K-Fold cross-validation ($K=5$) on the training split to optimize hyperparameters.
    *   Use parameter `class_weight='balanced'` in RandomForest and `scale_pos_weight` in XGBoost to manage the heavy class imbalances (e.g., Grade 4 / 1p/19q intact).
3.  Save the best-performing models to `models/classical/` (e.g. `rf_idh.joblib`, `xgb_mgmt.joblib`, `xgb_1p19q.joblib`, `rf_grade.joblib`).
4.  Generate an evaluation report logging Accuracy, Precision, Recall/Sensitivity, Specificity, F1-score, and ROC-AUC per model.

#### 3.2 Verification Steps
1.  Run the split validation script:
    ```bash
    python backend/app/models/split_data.py --verify-leakage
    ```
    *Success Criteria*: The script confirms zero patient ID overlaps between training and test sets.
2.  Run the model performance tests:
    ```bash
    python tests/test_model_performance.py
    ```
3.  *Success Metric*: The evaluation prints validation statistics for all 4 targets, demonstrating F1-scores above baseline and displaying ROC-AUC plots stored in `data/processed/classical_eval_plots/`.

---

### Phase 4: Deep Learning 3D ResNet-50 & Saliency Slicing (Grad-CAM)

Implement the deep learning volumetric classifier to capture spatial patterns and output regional saliency overlays.

#### 4.1 Chronological Tasks
1.  Define dataset class `backend/app/models/dataset3d.py` to yield PyTorch tensors of size `[4, 128, 128, 128]` representing stacked modalities (T1, T1c, T2, FLAIR) cropped around the center of mass of the tumor mask.
2.  Build the architecture in `backend/app/models/resnet3d.py`:
    *   Shared 3D ResNet-50 convolutional trunk.
    *   Three independent output heads mapping to IDH classification (2 classes), MGMT classification (2 classes), and 1p/19q classification (2 classes).
3.  Train model:
    *   Implement class-weighted focal loss to combat data skews.
    *   Train for 50 epochs, logging checkpoints to `models/deep/checkpoint_best.pth`.
4.  Implement Grad-CAM using `pytorch-gradcam`:
    *   Hook the output layer: `model.layer4[-1]` (the final block).
    *   Calculate gradients relative to target class scores.
    *   Generate 3D heatmap volume. Extract the 2D slice matching the maximum tumor width, overlay using a Jet colormap on the grayscale T1c slice, and save the result as a PNG in `data/output_saliency/[patient_id]_gradcam.png`.

#### 4.2 Verification Steps
1.  Write a script `tests/verify_gradcam.py` to run inference and calculate Grad-CAM on a validation case:
    *   Assert output file `data/output_saliency/UCSF-PDGM-0391_gradcam.png` is generated.
    *   Verify the Grad-CAM tensor has the expected dimensions and that values are normalized in range $[0, 1]$.
2.  Execute verification:
    ```bash
    python tests/verify_gradcam.py
    ```
3.  *Success Metric*: Grad-CAM overlays are saved and confirm high intensity values localize within the boundaries of the tumor mask.

---

### Phase 5: RAG Corpus Sourcing, Chunking & Vector Indexing (ChromaDB)

Process raw clinical literature and index its text into a vector database for semantic search.

#### 5.1 Chronological Tasks
1.  Collate raw guidelines text (WHO CNS5 2021 classifications and NCCN oncology guidelines) and place PDFs in `data/guidelines_pdf/`.
2.  Write extraction script `backend/app/services/index_guidelines.py`:
    *   Extract text using `pdfplumber`.
    *   Implement chunking via LangChain's `RecursiveCharacterTextSplitter`:
        ```python
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", " ", ""]
        )
        ```
3.  Instantiate local ChromaDB client in `vector_store/chroma`.
4.  Embed text chunks using OpenAI `text-embedding-3-small` (or `all-MiniLM-L6-v2` if offline) and store vectors alongside metadata:
    ```json
    {
      "source": "WHO_CNS5_2021.pdf",
      "page": 45,
      "biomarker_category": "IDH"
    }
    ```

#### 5.2 Verification Steps
1.  Write a test script `tests/test_vector_queries.py` to assert index reliability:
    *   Run semantic lookup for `"IDH mutant clinical significance"`.
    *   Assert that cosine similarity values of top results are returned.
    *   Confirm metadata properties are retrieved.
2.  Execute validation:
    ```bash
    python tests/test_vector_queries.py
    ```
3.  *Success Metric*: The query yields relevant snippets from the guidelines, and similarity scores are non-zero.

---

### Phase 6: Grounded LLM Orchestration & Prompt Engineering (LangChain)

Build the LangChain orchestrator that parses predictions, queries ChromaDB, and passes the context to the LLM to generate the report.

#### 6.1 Chronological Tasks
1.  Write LangChain chain class `backend/app/services/report_orchestrator.py`:
    *   Accepts model output predictions (e.g. `IDH: mutant (0.89 confidence)`).
    *   Builds search string: `"clinical significance and prognosis of IDH mutant MGMT methylated glioma"`.
    *   Retrieves top 3 relevant chunks from ChromaDB.
2.  Write prompt template enforcing grounded generation:
    ```text
    You are an expert neuro-oncology system. Explain the following patient predictions:
    Predictions: {predictions}
    
    Retrieved Scientific Guidelines:
    {context}
    
    Generate a clinical support explanation. Rules:
    1. Ground every medical claim strictly in the Guidelines provided above.
    2. Cite the source and page for every statement (e.g., [WHO CNS5, p. 12]).
    3. If the context does not contain evidence for a prediction, state "No guidelines retrieved for this combination."
    4. Return your output in structured JSON.
    ```
3.  Implement a post-generation checker `backend/app/services/citation_auditor.py` that verifies that all cited sources in the LLM text map to actual document filenames in the retrieved chunks.

#### 6.2 Verification Steps
1.  Run the orchestration test script:
    ```bash
    python tests/test_report_generation.py
    ```
2.  *Success Metric*: The output report returns in valid JSON, includes citations, and passes the citation auditor.

---

### Phase 7: Backend API Development

Implement the FastAPI application and SQLite database to coordinate the processing steps behind REST endpoints.

#### 7.1 Chronological Tasks
1.  Initialize FastAPI app in `backend/app/main.py`. Set up SQL database models in `backend/app/core/db.py`:
    ```sql
    CREATE TABLE patients (
        case_id TEXT PRIMARY KEY,
        grade_pred TEXT,
        idh_pred TEXT,
        mgmt_pred TEXT,
        codeletion_pred TEXT,
        gradcam_path TEXT,
        rag_report TEXT,
        status TEXT
    );
    ```
2.  Implement endpoint routes in `backend/app/api/endpoints.py`:
    *   `POST /api/upload`: Handles uploaded files, verifies structure, runs formatting normalization, and triggers background preprocessing.
    *   `POST /api/predict/{case_id}`: Runs PyRadiomics feature extraction and Deep Learning Grad-CAM inference.
    *   `GET /api/explain/{case_id}`: Performs ChromaDB vector lookups, runs the LangChain pipeline, and saves results to SQLite.
    *   `GET /api/cases`: Returns lists of all cases and prediction statuses.
3.  Document API schema using Pydantic classes (`schemas.py`).

#### 7.2 Verification Steps
1.  Launch the FastAPI server:
    ```bash
    uvicorn backend.app.main:app --port 8000 --reload
    ```
2.  Run integration tests:
    ```bash
    pytest backend/tests/test_endpoints.py
    ```
3.  *Success Metric*: All API endpoints return status `200 OK` and match the Pydantic schemas.

---

### Phase 8: React Dashboard & Cluster-Comparison UI

Build the user interface to display prediction probabilities, Grad-CAM overlays, RAG reports, and patient clustering.

#### 8.1 Chronological Tasks
1.  Create React layout in `frontend/src/views/Dashboard.js`:
    *   Include file-upload panel.
    *   Build radial probability gauges using Recharts.
    *   Add an interactive slider overlay comparing T1c scans to Grad-CAM heatmaps.
    *   Implement a markdown view rendering the RAG report. Clicking on a citation (e.g. `[WHO CNS5, p. 12]`) opens a side-drawer showing the exact retrieved guideline text.
2.  Implement the Cluster Analysis View in `frontend/src/views/Clusters.js`:
    *   Render a 2D scatter plot (using t-SNE metrics computed on pyradiomics features).
    *   Color nodes by WHO Grade or molecular labels, and highlight the current patient node.
3.  Add explicit `[SIMULATED DATA]` warning labels to components that are using placeholders.

#### 8.2 Verification Steps
1.  Start development server:
    ```bash
    npm run dev
    ```
2.  Launch browser and verify rendering.
3.  *Success Metric*: The dashboard displays all charts, overlays Grad-CAM onto the MRI scan, updates values on case selection, and has zero console errors.

---

### Phase 9: End-to-End System Integration, Verification & Dissertation Audit

Conduct the final validation checks on the fully integrated application.

#### 9.1 Chronological Tasks
1.  Execute full pipeline runs on 5 held-out patient cases (containing both baseline and longitudinal pairs).
2.  Verify SQLite database fields populate correctly and that files are saved with `simulated: false`.
3.  Set fixed random seed `42` in all ML training scripts to guarantee reproducibility:
    ```python
    import numpy as np
    import torch
    import random
    
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    ```
4.  Generate final dissertation-ready charts, evaluation tables, and confusion matrices.

#### 9.2 Verification Steps
1.  Run the end-to-end integration suite:
    ```bash
    python tests/test_e2e_pipeline.py
    ```
2.  *Success Metric*: The integration test successfully executes the preprocessing, prediction, vector retrieval, and report generation for all 5 cases. The SQLite database entries match the final generated dashboard payload.
