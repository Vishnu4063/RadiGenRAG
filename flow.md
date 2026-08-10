# RadiGenRAG-Oncology: Project Flow & Architecture

This document maps out the system architecture, control flow, data transformations, and the multimodal RAG pipelines for **RadiGenRAG-Oncology**.

---

## 1. High-Level System Architecture

The system is structured as a decoupled 6-layer architecture, ensuring distinct boundaries between image feature extraction, machine learning classification, vector retrieval, and text generation.

```mermaid
flowchart TD
    subgraph L1 [Layer 1: Data Sources]
        NIfTI[Raw MRI NIfTI Files: T1, T1c, T2, FLAIR, Tumor Mask]
        Excel[UCSF-PDGM-metadata_v5-processed.xlsx]
    end

    subgraph L2 [Layer 2: Preprocessing & Linkage]
        Loader[Data Loader & ID Normalization]
        Prep[Resampling, Registration, Intensity Normalization]
        Pyr[PyRadiomics Feature Extractor]
    end

    subgraph L3 [Layer 3: AI & Prediction Layers]
        subgraph L3a [Layer 3a: Classical ML Layer]
            RF[Random Forest Classifier]
            XG[XGBoost Classifier]
        end
        subgraph L3b [Layer 3b: Deep Learning & Saliency]
            CNN[3D ResNet-50 Encoder]
            GCAM[Grad-CAM Saliency Maps]
        end
    end

    subgraph L4 [Layer 4: RAG & LLM Explanation]
        DB[(ChromaDB: Text Corpus)]
        LC[LangChain Orchestrator]
        LLM[Generative LLM: GPT-4o / Claude 3.5]
    end

    subgraph L5 [Layer 5: Backend API]
        Fast[FastAPI Service]
        SQL[(SQLite Persistence Layer)]
    end

    subgraph L6 [Layer 6: Frontend View]
        React[React / Vite Dashboard]
    end

    %% Data Flow Connections
    NIfTI --> Loader
    Excel --> Loader
    Loader --> Prep
    Prep --> Pyr
    Pyr --> L3a
    Prep --> L3b
    
    L3a -->|Predicted Biomarkers| Fast
    L3b -->|Grad-CAM Slices| Fast
    
    Fast -->|Construct Query| LC
    DB -->|Retrieved Evidence| LC
    LC -->|Grounded Context| LLM
    LLM -->|Grounded Clinical Report| Fast
    
    Fast -->|Save State| SQL
    Fast -->|REST JSON Contract| React
```

---

## 2. Detailed Data Flow

Below is the step-by-step mapping of how inputs are processed and transformed across the system pipeline:

### 2.1 Preprocessing & Normalization Flow
1.  **ID Extraction**:
    *   *Input*: Folder name (e.g. `UCSF-PDGM-0391_FU016d_nifti`).
    *   *Operation*: Matches regex `UCSF-PDGM-(\d+)` to extract patient ID `391`. Matches spreadsheet ID `UCSF-PDGM-391` using 3-digit zero-padding.
2.  **File Loading**:
    *   *Operation*: Checks baseline folder vs follow-up suffix. Loads files using full folder prefix:
        `[Folder_Name]_T1.nii`, `[Folder_Name]_T1c.nii`, `[Folder_Name]_T2.nii`, `[Folder_Name]_FLAIR.nii`, and `[Folder_Name]_tumor_segmentation.nii`.
3.  **Volume Alignment**:
    *   *Input*: Raw 3D arrays with varying spatial spacing.
    *   *Operation*: Resamples all volumes to isotropic $1\text{mm}^3$ spacing. Registers FLAIR, T2, and T1 to T1c physical coordinate spaces using rigid transformation.
4.  **Region Isolation**:
    *   *Operation*: Applies the binary mask from `tumor_segmentation.nii` to mask out non-tumor brain tissue.

### 2.2 Feature & Prediction Flow
1.  **Radiomics Extractor**:
    *   *Input*: Registered sequences + tumor mask.
    *   *Operation*: Computes 3D shapes, intensities, and gray-level texture features (GLCM, GLSZM, GLRLM).
    *   *Output*: Structured vector $X_{radiomics} \in \mathbb{R}^{120}$.
2.  **Classifier Execution**:
    *   *Operation*: Feeds $X_{radiomics}$ to Random Forest/XGBoost classifiers.
    *   *Output*: Categorical predictions and probability confidence percentages:
        *   `WHO CNS Grade` (Grade 2, 3, or 4) — Confidence: $P(\text{Grade})$
        *   `IDH status` (Mutant vs. Wildtype) — Confidence: $P(\text{IDH})$
        *   `MGMT status` (Methylated vs. Unmethylated) — Confidence: $P(\text{MGMT})$
        *   `1p/19q status` (Codeleted vs. Non-codeleted) — Confidence: $P(\text{1p19q})$
3.  **Saliency Mapping**:
    *   *Input*: Registered structural volumes.
    *   *Operation*: Feeds volumes to PyTorch 3D ResNet-50. Runs a backward pass for the target predicted class to calculate gradients relative to activation maps of the final convolutional layer.
    *   *Output*: 3D heat map showing voxel contributions. The system slices this heat map at the tumor's center of mass and saves it as a 2D PNG overlay.

---

## 3. Control Flow & Pipeline Orchestration

The sequential workflow of the system, triggered when a user requests analysis on a patient case:

```mermaid
sequenceDiagram
    autonumber
    actor User as Clinician/Researcher
    participant UI as React Dashboard
    participant API as FastAPI Backend
    participant ML as ML/DL Layer (PyTorch/Scikit-learn)
    participant DB as SQLite Database
    participant RAG as RAG Pipeline (ChromaDB + LangChain)
    participant LLM as OpenAI GPT-4o / Claude 3.5

    User->>UI: Select Case ID (e.g. UCSF-PDGM-0391_FU016d)
    UI->>API: POST /api/predict/{case_id}
    
    API->>API: Normalize ID & Verify NIfTI Paths
    API->>ML: Run Preprocessing & Register Volumes
    API->>ML: Extract Radiomic Features (PyRadiomics)
    API->>ML: Run Classifier Predictions (Grade, IDH, MGMT, 1p19q)
    API->>ML: Compute 3D Grad-CAM Saliency Maps & Generate Slices
    ML-->>API: Return predictions, probabilities, and Grad-CAM PNG paths
    
    API->>DB: Persist predictions & file paths (simulated: false)
    API->>RAG: Trigger RAG retrieval query based on predicted biomarkers
    RAG->>RAG: Embed query & perform cosine similarity search in ChromaDB
    RAG-->>API: Return relevant guidelines & literature context chunks
    
    API->>LLM: Pass predictions + retrieved context + strict citation prompt
    LLM->>LLM: Synthesize text matching citations to context chunks
    LLM-->>API: Return citation-grounded clinical report
    
    API->>DB: Save generated RAG report to database
    API-->>UI: Return JSON Payload (predictions, probabilities, slice paths, report text)
    UI->>User: Render side-by-side scans, charts, and highlighted report
```

---

## 4. MRI Scans and the RAG Corpus

The integration of imaging data and textual guidelines is implemented in two progressive phases:

### Phase 1: Indirect Query-Driven Integration (Current Scope)
In this phase, raw image files are processed strictly inside the local GPU/CPU prediction pipeline, while the retrieval database is strictly text-based.
1.  **Image Analysis**: The deep learning/ML models compute the biomarker predictions.
2.  **State Mapping**: Predictions are serialized to text labels.
3.  **Search Translation**: The system builds a retrieval query by formatting the predictions:
    `"What is the prognosis and treatment guidelines for an IDH [mutant/wildtype] glioma with MGMT [methylated/unmethylated] promoter status according to WHO CNS5?"`
4.  **Vector Retrieval**: The text query retrieves matching chunks from the text-only ChromaDB vector index.

### Phase 2: Direct Multimodal Ingestion (Enhanced Vision-Language RAG)
In this optimized phase, we implement a **Multimodal RAG (MM-RAG)** architecture that ingests and indexes the physical MRI scans using localized visual embeddings:

#### 1. Localized Visual Indexing
To prevent normal brain structures from dominating the vector representations, we segment the tumor and extract localized region-of-interest (ROI) patches representing the three tumor sub-regions:
*   **Enhancing Tumor (ET)**
*   **Necrotic Core (NCR)**
*   **Edema/Infiltration (ED)**

Each 3D patch is converted to a 2D/3D representation and passed through the **BiomedCLIP Vision Encoder** to generate local visual embedding vectors:
$$\vec{v}_{ET}, \vec{v}_{NCR}, \vec{v}_{ED} \in \mathbb{R}^d$$

#### 2. Vector DB Schema
Every patient record in the vector database consists of:
*   **Dense Vectors**:
    *   `et_vector`: `float[512]` (BiomedCLIP Enhancing Tumor embedding)
    *   `ncr_vector`: `float[512]` (BiomedCLIP Necrotic Core embedding)
    *   `ed_vector`: `float[512]` (BiomedCLIP Edema embedding)
    *   `report_vector`: `float[1536]` (Ada/text-embedding-3-small embedding of pathology report)
*   **Sparse Metadata**:
    *   `patient_id` (e.g. `UCSF-PDGM-0391`)
    *   `grade` (2, 3, 4)
    *   `idh` (mutant, wildtype)
    *   `mgmt` (methylated, unmethylated)
    *   `1p19q` (codeleted, intact)

#### 3. Optimized Hybrid Retrieval Pipeline
When a new patient scan is uploaded, the system executes an optimized retrieval sequence:
1.  **Metadata Pre-Filtering**: Restricts search space dynamically (e.g., matching only Grade 4 cases or patients within similar age brackets).
2.  **Weighted Multi-Vector Search**: Compares the query's sub-region vectors against the database. The total visual similarity is computed as:
    $$S_{visual} = w_1 \cdot \text{sim}(\vec{v}_{ET}^{query}, \vec{v}_{ET}^{db}) + w_2 \cdot \text{sim}(\vec{v}_{NCR}^{query}, \vec{v}_{NCR}^{db}) + w_3 \cdot \text{sim}(\vec{v}_{ED}^{query}, \vec{v}_{ED}^{db})$$
3.  **Reciprocal Rank Fusion (RRF)**: Merges visual similarity rankings with textual literature retrieval rankings.
4.  **Generative Grounding**: The LLM synthesizes the clinical report, citing both the retrieved medical guidelines and the diagnostic metadata of the top-ranking "similar cases" retrieved from the database.
