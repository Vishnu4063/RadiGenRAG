import os
import sys
import json
import torch
import numpy as np
import pandas as pd
import SimpleITK as sitk
from torch.utils.data import Dataset

# Make sure backend is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from app.core.loader import DataLoader, extract_patient_number

def crop_and_pad_3d(arr: np.ndarray, center: tuple, crop_size: int = 128) -> np.ndarray:
    """
    Crops a 3D numpy array of shape (D, H, W) to (crop_size, crop_size, crop_size) centered at center=(z, y, x).
    Pads with zeros if the crop boundary exceeds the array bounds.
    """
    z, y, x = center
    half = crop_size // 2
    
    # Target boundaries
    z_min, z_max = z - half, z + half
    y_min, y_max = y - half, y + half
    x_min, x_max = x - half, x + half
    
    # Original shape
    d_max, h_max, w_max = arr.shape
    
    # Pad widths for numpy.pad
    pad_z_before = max(0, -z_min)
    pad_z_after = max(0, z_max - d_max)
    pad_y_before = max(0, -y_min)
    pad_y_after = max(0, y_max - h_max)
    pad_x_before = max(0, -x_min)
    pad_x_after = max(0, x_max - w_max)
    
    # Source boundaries clipped to array shape
    src_z_min, src_z_max = max(0, z_min), min(d_max, z_max)
    src_y_min, src_y_max = max(0, y_min), min(h_max, y_max)
    src_x_min, src_x_max = max(0, x_min), min(w_max, x_max)
    
    # Slice
    sliced = arr[src_z_min:src_z_max, src_y_min:src_y_max, src_x_min:src_x_max]
    
    # Pad
    padded = np.pad(
        sliced,
        ((pad_z_before, pad_z_after), (pad_y_before, pad_y_after), (pad_x_before, pad_x_after)),
        mode='constant',
        constant_values=0
    )
    return padded

def map_idh(value) -> int:
    if value is None or pd.isna(value):
        return -1
    val_str = str(value).strip().lower()
    if val_str == "wildtype":
        return 0
    elif "mutated" in val_str or "idh" in val_str or val_str != "":
        return 1
    return -1

def map_mgmt(value) -> int:
    if value is None or pd.isna(value):
        return -1
    val_str = str(value).strip().lower()
    if "positive" in val_str:
        return 1
    elif "negative" in val_str:
        return 0
    return -1

def map_1p19q(value) -> int:
    if value is None or pd.isna(value):
        return -1
    val_str = str(value).strip().lower()
    if "intact" in val_str:
        return 0
    elif "co-deletion" in val_str or "codeletion" in val_str or "relative" in val_str:
        return 1
    return -1

class GliomaDataset3D(Dataset):
    def __init__(
        self, 
        split: str = "train", 
        split_json_path: str = None, 
        raw_data_dir: str = None, 
        metadata_excel_path: str = None, 
        cache_dir: str = None, 
        transform = None
    ):
        # Resolve path defaults
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        
        if split_json_path is None:
            split_json_path = os.path.join(project_root, "data", "processed", "split_info.json")
        if cache_dir is None:
            cache_dir = os.path.join(project_root, "data", "processed", "3d_crops")
            
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # Load splits
        if not os.path.exists(split_json_path):
            raise FileNotFoundError(f"split_info.json not found at: {split_json_path}. Run split_data.py first.")
            
        with open(split_json_path, "r") as f:
            splits = json.load(f)
            
        if split == "train":
            self.folders = splits.get("train_folders", [])
        elif split == "val":
            self.folders = splits.get("val_folders", [])
        elif split == "test":
            self.folders = splits.get("test_folders", [])
        else:
            raise ValueError(f"Unknown split name: {split}")
            
        # Get raw data and metadata paths from .env if not provided
        from dotenv import load_dotenv
        load_dotenv()
        
        if raw_data_dir is None:
            raw_data_dir = os.getenv("RAW_DATA_DIR", os.path.join(project_root, "ValidPatients"))
        if metadata_excel_path is None:
            metadata_excel_path = os.getenv("METADATA_FILE", os.path.join(project_root, "UCSF-PDGM-metadata_v5-processed.xlsx"))
            
        self.loader = DataLoader(raw_data_dir, metadata_excel_path)
        self.transform = transform

    def __len__(self):
        return len(self.folders)

    def __getitem__(self, idx: int):
        from app.core.preprocessor import preprocess_patient_case
        folder_name = self.folders[idx]
        cache_path = os.path.join(self.cache_dir, f"{folder_name}.pt")
        
        # Resolve target labels first (very fast)
        try:
            meta = self.loader.get_patient_metadata(folder_name)
            idh = map_idh(meta.get("IDH"))
            mgmt = map_mgmt(meta.get("MGMT_status"))
            onep19q = map_1p19q(meta.get("1p19q"))
        except Exception:
            idh, mgmt, onep19q = -1, -1, -1
            
        # Try loading from cache
        if os.path.exists(cache_path):
            try:
                img_tensor = torch.load(cache_path)
                if self.transform:
                    img_tensor = self.transform(img_tensor)
                return img_tensor, (idh, mgmt, onep19q)
            except Exception:
                pass  # Fall back to on-the-fly preprocessing if loading fails
                
        # On-the-fly preprocessing and cropping
        try:
            file_paths = self.loader.resolve_paths_for_folder(folder_name)
            preprocessed = preprocess_patient_case(file_paths)
            
            # Find tumor centroid
            seg = preprocessed["tumor_segmentation"]
            seg_arr = sitk.GetArrayFromImage(seg)
            
            non_zero = np.argwhere(seg_arr > 0)
            if len(non_zero) > 0:
                center = np.mean(non_zero, axis=0).astype(int)
            else:
                center = [dim // 2 for dim in seg_arr.shape]
                
            # Crop each sequence
            modalities = ["T1", "T1c", "T2", "FLAIR"]
            cropped_modalities = []
            for mod in modalities:
                img_arr = sitk.GetArrayFromImage(preprocessed[mod])
                cropped = crop_and_pad_3d(img_arr, center, crop_size=128)
                cropped_modalities.append(cropped)
                
            # Stack modalities to shape (4, 128, 128, 128)
            stacked = np.stack(cropped_modalities, axis=0)
            
            # Convert to PyTorch float32 tensor
            img_tensor = torch.from_numpy(stacked).float()
            
            # Cache it
            torch.save(img_tensor, cache_path)
            
            # Apply transform
            if self.transform:
                img_tensor = self.transform(img_tensor)
                
            return img_tensor, (idh, mgmt, onep19q)
            
        except Exception as e:
            # Fallback zero tensor if preprocessing fails
            img_tensor = torch.zeros((4, 128, 128, 128), dtype=torch.float32)
            return img_tensor, (idh, mgmt, onep19q)
