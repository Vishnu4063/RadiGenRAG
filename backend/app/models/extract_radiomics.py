import os
import sys
import logging
import re
import pandas as pd
import SimpleITK as sitk
from dotenv import load_dotenv
from radiomics import featureextractor
from typing import Dict, Any

# Ensure backend directory is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from backend.app.core.loader import DataLoader, extract_patient_number, to_excel_id
from backend.app.core.preprocessor import preprocess_patient_case

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("extract_radiomics")

# Disable pyradiomics logging clutter
logging.getLogger("radiomics").setLevel(logging.WARNING)

def main():
    load_dotenv()
    
    raw_data_dir = os.getenv("RAW_DATA_DIR", r"d:\RadiGenRAG\ValidPatients")
    metadata_excel_path = os.getenv("METADATA_FILE", r"d:\RadiGenRAG\UCSF-PDGM-metadata_v5-processed.xlsx")
    output_dir = r"d:\RadiGenRAG\data\processed"
    output_csv_path = os.path.join(output_dir, "features_extracted.csv")
    
    logger.info("Initializing Data Loader...")
    loader = DataLoader(raw_data_dir, metadata_excel_path)
    
    valid_ids = loader.get_valid_patient_ids()
    logger.info(f"Found {len(valid_ids)} unique patient IDs in raw data directory.")
    
    # Collate all folders (baseline & follow-ups)
    all_folders = []
    for pid in valid_ids:
        all_folders.extend(loader.get_patient_folders(pid))
    total_folders = len(all_folders)
    logger.info(f"Total scan folders to process (including follow-ups): {total_folders}")
    
    # Initialize PyRadiomics extractor
    config_path = os.path.join(os.path.dirname(__file__), "pyradiomics_config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"PyRadiomics configuration not found at: {config_path}")
    logger.info(f"Initializing PyRadiomics extractor with config: {config_path}")
    extractor = featureextractor.RadiomicsFeatureExtractor(config_path)
    
    features_rows = []
    
    for idx, folder_name in enumerate(all_folders):
        logger.info(f"[{idx+1}/{total_folders}] Processing scan folder: {folder_name}...")
        try:
            # 1. Resolve paths & load metadata
            paths = loader.resolve_paths_for_folder(folder_name)
            meta = loader.get_patient_metadata(folder_name)
            
            # 2. Run SimpleITK preprocessing pipeline in-memory
            preprocessed = preprocess_patient_case(paths)
            
            # 3. Binarize the segmentation mask to 0 and 1
            seg = preprocessed["tumor_segmentation"]
            bin_seg = sitk.BinaryThreshold(seg, lowerThreshold=1, upperThreshold=255, insideValue=1, outsideValue=0)
            
            # Verify mask has foreground voxels to avoid extraction crash
            statistics = sitk.LabelShapeStatisticsImageFilter()
            statistics.Execute(bin_seg)
            if not statistics.HasLabel(1) or statistics.GetNumberOfPixels(1) == 0:
                logger.warning(f"Skipping folder {folder_name} - Binarized tumor mask is empty.")
                continue
                
            # 4. Construct base row with metadata
            row_dict = {
                "patient_id": to_excel_id(folder_name),
                "folder_name": folder_name,
                "Sex": meta["Sex"],
                "Age": meta["Age"],
                "WHO_CNS_Grade": meta["Grade"],
                "MGMT_status": meta["MGMT_status"],
                "1p19q": meta["1p19q"],
                "IDH": meta["IDH"]
            }
            
            # 5. Extract features modality by modality
            modalities = ["T1c", "T1", "T2", "FLAIR"]
            for mod in modalities:
                mod_img = preprocessed[mod]
                # Execute feature extraction
                features = extractor.execute(mod_img, bin_seg)
                
                # Filter and prefix feature names
                for feat_name, feat_val in features.items():
                    # Skip diagnostic/metadata keys
                    if feat_name.startswith("diagnostics_"):
                        continue
                        
                    # Handle shape features (save only once, from reference T1c)
                    if "_shape_" in feat_name:
                        if mod == "T1c":
                            # Rename to shape prefix
                            clean_name = feat_name.replace("original_shape_", "Shape_")
                            row_dict[clean_name] = feat_val
                        # Skip shape features for other modalities
                        continue
                        
                    # Prepend modality name to firstorder and texture features
                    # Feature name looks like: original_firstorder_Mean, wavelet_HLL_glcm_Contrast, etc.
                    row_dict[f"{mod}_{feat_name}"] = feat_val
                    
            features_rows.append(row_dict)
            
        except Exception as e:
            logger.error(f"Error processing folder {folder_name}: {str(e)}", exc_info=True)
            continue
            
    # 6. Save results
    if features_rows:
        logger.info("Collating features into DataFrame...")
        df = pd.DataFrame(features_rows)
        
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)
        
        logger.info(f"Saving {len(df)} rows to: {output_csv_path}")
        df.to_csv(output_csv_path, index=False)
        logger.info("Radiomic feature extraction completed successfully!")
    else:
        logger.error("No features extracted. Output CSV was not generated.")

if __name__ == "__main__":
    main()
