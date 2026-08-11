import os
import sys
import json
import argparse
import logging
import pandas as pd
from sklearn.model_selection import train_test_split

# Ensure backend directory is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from app.core.loader import extract_patient_number

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("split_data")

def get_split_stats(df, folders, name):
    split_df = df[df["folder_name"].isin(folders)]
    stats = {
        "count": len(split_df),
        "IDH": split_df["IDH"].apply(lambda x: "wildtype" if str(x).strip().lower() == "wildtype" else "mutated").value_counts().to_dict(),
        "MGMT_status": split_df["MGMT_status"].value_counts().to_dict(),
        "WHO_CNS_Grade": split_df["WHO_CNS_Grade"].value_counts().to_dict(),
        "1p19q": split_df["1p19q"].value_counts().to_dict()
    }
    return stats

def split_dataset(features_csv_path, output_json_path, random_state=42):
    if not os.path.exists(features_csv_path):
        raise FileNotFoundError(f"Extracted features not found at: {features_csv_path}. Run feature extraction first.")

    logger.info(f"Loading features from {features_csv_path}...")
    df = pd.read_csv(features_csv_path)
    
    # 1. Map each row to integer patient ID
    df["patient_id_int"] = df["folder_name"].apply(extract_patient_number)
    
    # 2. Extract unique patient integer IDs and their IDH status
    # We aggregate IDH status per patient to do stratified splitting
    patient_df = df.groupby("patient_id_int").first().reset_index()
    patient_df["idh_binary"] = patient_df["IDH"].apply(
        lambda x: "wildtype" if str(x).strip().lower() == "wildtype" else "mutated"
    )
    
    patient_ids = patient_df["patient_id_int"].values
    patient_idh = patient_df["idh_binary"].values
    
    logger.info(f"Splitting {len(patient_ids)} unique patients...")
    
    # 3. Stratified Split: 70% Train, 30% Temp (Val + Test)
    train_ids, temp_ids, train_idh, temp_idh = train_test_split(
        patient_ids, patient_idh,
        test_size=0.30,
        random_state=random_state,
        stratify=patient_idh
    )
    
    # 4. Split Temp into 50% Val and 50% Test (each gets 15% of total)
    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=0.50,
        random_state=random_state,
        stratify=temp_idh
    )
    
    # 5. Map patient IDs back to all scan folders (including follow-ups)
    train_folders = df[df["patient_id_int"].isin(train_ids)]["folder_name"].tolist()
    val_folders = df[df["patient_id_int"].isin(val_ids)]["folder_name"].tolist()
    test_folders = df[df["patient_id_int"].isin(test_ids)]["folder_name"].tolist()
    
    split_info = {
        "train_folders": train_folders,
        "val_folders": val_folders,
        "test_folders": test_folders
    }
    
    # Save split info
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, "w") as f:
        json.dump(split_info, f, indent=4)
        
    logger.info(f"Split completed and saved to {output_json_path}")
    logger.info(f"  Train: {len(train_folders)} scans (from {len(train_ids)} patients)")
    logger.info(f"  Validation: {len(val_folders)} scans (from {len(val_ids)} patients)")
    logger.info(f"  Test: {len(test_folders)} scans (from {len(test_ids)} patients)")
    
    # Print distributions
    for name, folders in [("Train", train_folders), ("Validation", val_folders), ("Test", test_folders)]:
        stats = get_split_stats(df, folders, name)
        logger.info(f"=== {name} Split Distributions ===")
        logger.info(f"  Scans count: {stats['count']}")
        logger.info(f"  IDH: {stats['IDH']}")
        logger.info(f"  MGMT: {stats['MGMT_status']}")
        logger.info(f"  Grade: {stats['WHO_CNS_Grade']}")
        logger.info(f"  1p19q: {stats['1p19q']}")

def verify_leakage(features_csv_path, split_json_path):
    if not os.path.exists(split_json_path):
        logger.error(f"Split info not found at: {split_json_path}")
        sys.exit(1)
        
    with open(split_json_path, "r") as f:
        splits = json.load(f)
        
    train_folders = splits.get("train_folders", [])
    val_folders = splits.get("val_folders", [])
    test_folders = splits.get("test_folders", [])
    
    # Extract patient numbers
    train_pids = set(extract_patient_number(f) for f in train_folders)
    val_pids = set(extract_patient_number(f) for f in val_folders)
    test_pids = set(extract_patient_number(f) for f in test_folders)
    
    logger.info("=== Leakage Verification ===")
    logger.info(f"Train patients: {len(train_pids)}")
    logger.info(f"Validation patients: {len(val_pids)}")
    logger.info(f"Test patients: {len(test_pids)}")
    
    overlap_train_val = train_pids.intersection(val_pids)
    overlap_train_test = train_pids.intersection(test_pids)
    overlap_val_test = val_pids.intersection(test_pids)
    
    has_leakage = False
    if overlap_train_val:
        logger.error(f"Leakage found between Train and Validation: {overlap_train_val}")
        has_leakage = True
    if overlap_train_test:
        logger.error(f"Leakage found between Train and Test: {overlap_train_test}")
        has_leakage = True
    if overlap_val_test:
        logger.error(f"Leakage found between Validation and Test: {overlap_val_test}")
        has_leakage = True
        
    if not has_leakage:
        logger.info("SUCCESS: Zero patient leakage detected between Train, Validation, and Test sets.")
        sys.exit(0)
    else:
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Split extracted features into Train/Val/Test splits.")
    parser.add_argument("--features", type=str, default=r"d:\RadiGenRAG\data\processed\features_extracted.csv", help="Path to extracted features CSV.")
    parser.add_argument("--output", type=str, default=r"d:\RadiGenRAG\data\processed\split_info.json", help="Path to save split info JSON.")
    parser.add_argument("--verify-leakage", action="store_true", help="Run leakage verification on existing split.")
    args = parser.parse_args()
    
    if args.verify_leakage:
        verify_leakage(args.features, args.output)
    else:
        split_dataset(args.features, args.output)

if __name__ == "__main__":
    main()
