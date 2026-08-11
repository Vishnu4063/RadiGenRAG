import os
import sys
import logging
import re
import pandas as pd
import SimpleITK as sitk
import concurrent.futures
from functools import partial
from dotenv import load_dotenv
from typing import Dict, Any

# Ensure backend directory is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from app.core.loader import DataLoader, extract_patient_number, to_excel_id
from app.core.preprocessor import preprocess_patient_case

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("extract_radiomics")

def process_single_folder(folder_name, raw_data_dir, metadata_excel_path, config_path):
    """
    Worker function to process a single patient scan folder in parallel.
    Instantiates DataLoader and RadiomicsFeatureExtractor inside the worker to avoid pickling issues.
    """
    from app.core.loader import DataLoader, to_excel_id
    from app.core.preprocessor import preprocess_patient_case
    from radiomics import featureextractor
    import SimpleITK as sitk
    import logging
    import pandas as pd
    
    # Suppress pyradiomics logging clutter in workers
    logging.getLogger("radiomics").setLevel(logging.WARNING)
    
    try:
        loader = DataLoader(raw_data_dir, metadata_excel_path)
        extractor = featureextractor.RadiomicsFeatureExtractor(config_path)
        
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
            return {"status": "skipped_empty_mask", "folder_name": folder_name}
            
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
                        clean_name = feat_name.replace("original_shape_", "Shape_")
                        row_dict[clean_name] = feat_val
                    continue
                    
                # Prepend modality name to firstorder and texture features
                row_dict[f"{mod}_{feat_name}"] = feat_val
                
        return {"status": "success", "folder_name": folder_name, "data": row_dict}
        
    except Exception as e:
        return {"status": "error", "folder_name": folder_name, "error_msg": str(e)}

def main():
    load_dotenv()
    
    raw_data_dir = os.getenv("RAW_DATA_DIR", r"d:\RadiGenRAG\ValidPatients")
    metadata_excel_path = os.getenv("METADATA_FILE", r"d:\RadiGenRAG\UCSF-PDGM-metadata_v5-processed.xlsx")
    output_dir = r"d:\RadiGenRAG\data\processed"
    output_csv_path = os.path.join(output_dir, "features_extracted.csv")
    
    logger.info("Initializing Data Loader for folder scanning...")
    loader = DataLoader(raw_data_dir, metadata_excel_path)
    
    valid_ids = loader.get_valid_patient_ids()
    logger.info(f"Found {len(valid_ids)} unique patient IDs in raw data directory.")
    
    all_folders = []
    for pid in valid_ids:
        all_folders.extend(loader.get_patient_folders(pid))
    total_folders = len(all_folders)
    logger.info(f"Total scan folders to process (including follow-ups): {total_folders}")
    
    config_path = os.path.join(os.path.dirname(__file__), "pyradiomics_config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"PyRadiomics configuration not found at: {config_path}")
        
    # Set up parallel execution
    num_workers = max(1, os.cpu_count() - 1)
    logger.info(f"Starting parallel feature extraction on {num_workers} CPU cores...")
    
    worker_fn = partial(
        process_single_folder,
        raw_data_dir=raw_data_dir,
        metadata_excel_path=metadata_excel_path,
        config_path=config_path
    )
    
    features_rows = []
    processed_count = 0
    skipped_count = 0
    error_count = 0
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(worker_fn, folder_name): folder_name for folder_name in all_folders}
        
        for future in concurrent.futures.as_completed(futures):
            folder_name = futures[future]
            processed_count += 1
            try:
                result = future.result()
                status = result["status"]
                
                if status == "success":
                    features_rows.append(result["data"])
                    logger.info(f"[{processed_count}/{total_folders}] Successfully processed {folder_name}")
                elif status == "skipped_empty_mask":
                    skipped_count += 1
                    logger.warning(f"[{processed_count}/{total_folders}] Skipped {folder_name} (empty tumor mask)")
                elif status == "error":
                    error_count += 1
                    logger.error(f"[{processed_count}/{total_folders}] Error processing {folder_name}: {result['error_msg']}")
            except Exception as e:
                error_count += 1
                logger.error(f"[{processed_count}/{total_folders}] Process raised exception for {folder_name}: {str(e)}")
                
    logger.info("=== Feature Extraction Summary ===")
    logger.info(f"Total processed: {processed_count}")
    logger.info(f"Successfully extracted: {len(features_rows)}")
    logger.info(f"Skipped (empty mask): {skipped_count}")
    logger.info(f"Errors: {error_count}")
    
    # Save results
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
