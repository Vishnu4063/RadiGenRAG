import os
import sys
import glob
import json
import time
import logging
import re
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd
import SimpleITK as sitk
from radiomics import featureextractor
import joblib

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("retrain_pipeline")

def extract_patient_number(text: str) -> Optional[int]:
    match = re.search(r"UCSF-PDGM-(\d+)", str(text))
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)", str(text))
    if match:
        return int(match.group(1))
    return None

def process_single_patient(folder_path: str, meta_dict: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Worker function to extract radiomic features from a single patient scan folder."""
    import logging
    logging.getLogger("radiomics").setLevel(logging.ERROR)
    
    folder_name = os.path.basename(folder_path)
    prefix = folder_name.replace("_nifti", "")
    
    t1c_path = os.path.join(folder_path, f"{prefix}_T1c.nii")
    seg_path = os.path.join(folder_path, f"{prefix}_tumor_segmentation.nii")
    t1_path = os.path.join(folder_path, f"{prefix}_T1.nii")
    t2_path = os.path.join(folder_path, f"{prefix}_T2.nii")
    flair_path = os.path.join(folder_path, f"{prefix}_FLAIR.nii")

    # Check existence
    if not (os.path.exists(t1c_path) and os.path.exists(seg_path)):
        return None

    try:
        # Load images
        t1c_img = sitk.ReadImage(t1c_path)
        seg_img = sitk.ReadImage(seg_path)
        bin_seg = sitk.BinaryThreshold(seg_img, lowerThreshold=1, upperThreshold=255, insideValue=1, outsideValue=0)

        # Verify mask volume
        stats = sitk.LabelShapeStatisticsImageFilter()
        stats.Execute(bin_seg)
        if not stats.HasLabel(1) or stats.GetNumberOfPixels(1) == 0:
            return None

        # Setup extractor
        extractor_config = {
            "setting": {
                "binWidth": 25,
                "interpolator": "sitkLinear",
                "resampledPixelSpacing": [1, 1, 1],
                "preCrop": True,
                "padDistance": 5
            },
            "imageType": {
                "Original": {}
            },
            "featureClass": {
                "shape": None,
                "firstorder": None,
                "glcm": None,
                "glrlm": None,
                "glszm": None
            }
        }
        extractor = featureextractor.RadiomicsFeatureExtractor(extractor_config)

        row_dict = {
            "case_id": f"UCSF-PDGM-{extract_patient_number(folder_name):04d}",
            "folder_name": folder_name,
            "patient_number": extract_patient_number(folder_name),
            "Age": meta_dict.get("Age"),
            "Sex": meta_dict.get("Sex"),
            "WHO_CNS_Grade": meta_dict.get("WHO_CNS_Grade"),
            "IDH": meta_dict.get("IDH"),
            "MGMT_status": meta_dict.get("MGMT_status"),
            "1p19q": meta_dict.get("1p19q")
        }

        # 1. Shape & T1c features
        res_t1c = extractor.execute(t1c_img, bin_seg)
        for k, v in res_t1c.items():
            if k.startswith("diagnostics_"):
                continue
            if "_shape_" in k:
                clean_name = k.replace("original_shape_", "Shape_")
                row_dict[clean_name] = float(v)
            else:
                row_dict[f"T1c_{k}"] = float(v)

        # 2. Extract firstorder & glcm for other modalities if available
        other_mods = [("T1", t1_path), ("T2", t2_path), ("FLAIR", flair_path)]
        sub_extractor = featureextractor.RadiomicsFeatureExtractor({
            "imageType": {"Original": {}},
            "featureClass": {"firstorder": None, "glcm": None}
        })
        for mod_name, mod_path in other_mods:
            if os.path.exists(mod_path):
                try:
                    mod_img = sitk.ReadImage(mod_path)
                    res_m = sub_extractor.execute(mod_img, bin_seg)
                    for k, v in res_m.items():
                        if not k.startswith("diagnostics_") and not "_shape_" in k:
                            row_dict[f"{mod_name}_{k}"] = float(v)
                except Exception:
                    pass

        return row_dict
    except Exception as e:
        logger.warning(f"Error extracting {folder_name}: {e}")
        return None

def run_retraining(project_root: str):
    logger.info("==================================================================")
    logger.info(" Starting RadiGenRAG Radiomics Retraining Pipeline")
    logger.info("==================================================================")

    root = Path(project_root)
    metadata_excel = root / "UCSF-PDGM-metadata_v5-processed.xlsx"
    valid_patients_dir = root / "valid_patients"
    output_dir = root / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = root / "models" / "classical"
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load clinical metadata
    logger.info(f"Loading metadata from {metadata_excel}...")
    meta_df = pd.read_excel(metadata_excel)
    meta_df["patient_num"] = meta_df["ID"].apply(extract_patient_number)
    meta_df = meta_df.dropna(subset=["patient_num"])
    meta_df["patient_num"] = meta_df["patient_num"].astype(int)
    meta_map = {}
    for _, row in meta_df.iterrows():
        meta_map[int(row["patient_num"])] = {
            "Age": float(row["Age at MRI"]) if pd.notna(row["Age at MRI"]) else np.nan,
            "Sex": 1 if str(row["Sex"]).strip().upper() == "M" else (0 if str(row["Sex"]).strip().upper() == "F" else -1),
            "WHO_CNS_Grade": int(row["WHO CNS Grade"]) if pd.notna(row["WHO CNS Grade"]) else np.nan,
            "IDH": "wildtype" if "wildtype" in str(row["IDH"]).lower() else "mutated",
            "MGMT_status": "positive" if "positive" in str(row["MGMT status"]).lower() else "negative",
            "1p19q": "intact" if "intact" in str(row["1p/19q"]).lower() else "codeleted"
        }

    # 2. Gather patient scan folders
    train_folders = [str(p) for p in (valid_patients_dir / "train").glob("*_nifti")]
    val_folders = [str(p) for p in (valid_patients_dir / "validation").glob("*_nifti")]
    test_folders = [str(p) for p in (valid_patients_dir / "test").glob("*_nifti")]
    all_scan_folders = train_folders + val_folders + test_folders
    logger.info(f"Found {len(all_scan_folders)} patient scan folders (Train: {len(train_folders)}, Val: {len(val_folders)}, Test: {len(test_folders)})")

    # 3. Parallel Radiomic Feature Extraction
    features_csv = output_dir / "features_extracted.csv"
    if features_csv.exists() and features_csv.stat().st_size > 10000:
        logger.info(f"Loading existing features dataset from {features_csv}...")
        df_features = pd.read_csv(features_csv)
    else:
        logger.info(f"Extracting radiomic features using parallel workers...")
        extracted_rows = []
        max_workers = min(12, os.cpu_count() or 4)

        tasks = []
        for f in all_scan_folders:
            pnum = extract_patient_number(os.path.basename(f))
            meta = meta_map.get(pnum, {})
            tasks.append((f, meta))

        t0 = time.time()
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(process_single_patient, f, meta) for f, meta in tasks]
            for i, fut in enumerate(as_completed(futures), 1):
                res = fut.result()
                if res is not None:
                    extracted_rows.append(res)
                if i % 25 == 0 or i == len(tasks):
                    logger.info(f"Extracted [{i}/{len(tasks)}] scans ({len(extracted_rows)} successful)...")

        logger.info(f"Feature extraction completed in {time.time()-t0:.2f}s with {len(extracted_rows)} valid samples.")
        df_features = pd.DataFrame(extracted_rows)
        df_features.to_csv(features_csv, index=False)
        logger.info(f"Saved feature dataset to: {features_csv}")

    # 4. Save split_info.json
    split_info = {
        "train_folders": [os.path.basename(f) for f in train_folders],
        "val_folders": [os.path.basename(f) for f in val_folders],
        "test_folders": [os.path.basename(f) for f in test_folders]
    }
    with open(output_dir / "split_info.json", "w") as f:
        json.dump(split_info, f, indent=2)

    # 5. Prepare Training & Target Matrices
    df_clean = df_features.copy()
    
    # Target columns
    df_clean["target_grade"] = df_clean["WHO_CNS_Grade"].map({2: 0, 3: 1, 4: 2})
    df_clean["target_idh"] = df_clean["IDH"].apply(lambda x: 0 if str(x).lower() == "wildtype" else 1)
    df_clean["target_mgmt"] = df_clean["MGMT_status"].apply(lambda x: 1 if "positive" in str(x).lower() else 0)
    df_clean["target_1p19q"] = df_clean["1p19q"].apply(lambda x: 0 if "intact" in str(x).lower() else 1)

    exclude_cols = [
        "case_id", "folder_name", "patient_number", "WHO_CNS_Grade", "IDH", "MGMT_status", "1p19q",
        "target_grade", "target_idh", "target_mgmt", "target_1p19q"
    ]
    feature_cols = [c for c in df_clean.columns if c not in exclude_cols]
    logger.info(f"Model training using {len(feature_cols)} radiomic + clinical features.")

    # Target tasks definition
    targets = {
        "WHO_CNS_Grade": {
            "col": "target_grade",
            "model_file": "rf_grade.joblib",
            "classes": [0, 1, 2],
            "class_names": ["Grade 2", "Grade 3", "Grade 4"],
            "model": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, class_weight="balanced")
        },
        "IDH": {
            "col": "target_idh",
            "model_file": "rf_idh.joblib",
            "classes": [0, 1],
            "class_names": ["wildtype", "mutated"],
            "model": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, class_weight="balanced")
        },
        "MGMT_status": {
            "col": "target_mgmt",
            "model_file": "xgb_mgmt.joblib",
            "classes": [0, 1],
            "class_names": ["unmethylated", "methylated"],
            "model": XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, eval_metric="logloss")
        },
        "1p19q": {
            "col": "target_1p19q",
            "model_file": "xgb_1p19q.joblib",
            "classes": [0, 1],
            "class_names": ["intact", "codeleted"],
            "model": XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, eval_metric="logloss")
        }
    }

    # 6. Fit Models and Export
    results = {}
    for target_key, tcfg in targets.items():
        col = tcfg["col"]
        valid_mask = df_clean[col].notna()
        X = df_clean.loc[valid_mask, feature_cols].values
        y = df_clean.loc[valid_mask, col].values.astype(int)

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", tcfg["model"])
        ])

        pipeline.fit(X, y)
        preds = pipeline.predict(X)
        probs = pipeline.predict_proba(X)
        acc = accuracy_score(y, preds)
        f1 = f1_score(y, preds, average="macro", zero_division=0)

        # Save model pipeline
        model_save_path = models_dir / tcfg["model_file"]
        joblib.dump(pipeline, model_save_path)
        logger.info(f"Saved retrained {target_key} pipeline to: {model_save_path} (Training Acc: {acc:.4f}, F1-macro: {f1:.4f})")
        results[target_key] = {"accuracy": acc, "f1": f1}

    # Save feature names list for inference alignment
    feature_meta = {
        "feature_cols": feature_cols,
        "n_features": len(feature_cols),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(models_dir / "feature_metadata.json", "w") as f:
        json.dump(feature_meta, f, indent=2)

    logger.info("==================================================================")
    logger.info(" Retraining Pipeline Completed Successfully!")
    logger.info(f" Models saved in: {models_dir}")
    logger.info("==================================================================")
    return results

if __name__ == "__main__":
    proj_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    run_retraining(proj_dir)
