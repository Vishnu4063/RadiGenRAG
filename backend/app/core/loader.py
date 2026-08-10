import os
import re
import pandas as pd
from typing import Union, List, Dict, Optional

def extract_patient_number(patient_id: Union[str, int]) -> Optional[int]:
    """
    Extracts the integer patient number from various formats.
    e.g. 23 -> 23, "UCSF-PDGM-023" -> 23, "UCSF-PDGM-0023_nifti" -> 23
    Returns None if it cannot extract a valid patient number.
    """
    if isinstance(patient_id, (int, float)):
        if pd.isna(patient_id):
            return None
        return int(patient_id)
    
    id_str = str(patient_id).strip()
    if not id_str or id_str.lower() in ("total", "nan", "none", "null"):
        return None
    
    # Matches patterns like UCSF-PDGM-0023, UCSF-PDGM-023, UCSF-PDGM-391
    match = re.search(r"UCSF-PDGM-(\d+)", id_str)
    if match:
        return int(match.group(1))
        
    # Fallback to any contiguous digits
    match = re.search(r"(\d+)", id_str)
    if match:
        return int(match.group(1))
        
    return None

def to_excel_id(patient_id: Union[str, int]) -> str:
    """Converts a patient ID to the 3-digit padded Excel ID format (e.g., UCSF-PDGM-023)"""
    num = extract_patient_number(patient_id)
    return f"UCSF-PDGM-{num:03d}"

def to_nifti_id(patient_id: Union[str, int]) -> str:
    """Converts a patient ID to the 4-digit padded folder/file format (e.g., UCSF-PDGM-0023)"""
    num = extract_patient_number(patient_id)
    return f"UCSF-PDGM-{num:04d}"

class DataLoader:
    def __init__(self, raw_data_dir: str, metadata_excel_path: str):
        self.raw_data_dir = raw_data_dir
        self.metadata_excel_path = metadata_excel_path
        self.patient_folders_map = self._scan_raw_data_dir()
        self.metadata_df = self._load_metadata()

    def _scan_raw_data_dir(self) -> Dict[int, List[str]]:
        """
        Scans the RAW_DATA_DIR to build a map of patient integer ID to folder names.
        This handles both baseline and longitudinal (follow-up) folders.
        """
        folders_map = {}
        if not os.path.exists(self.raw_data_dir):
            raise FileNotFoundError(f"Raw data directory does not exist: {self.raw_data_dir}")

        for entry in os.listdir(self.raw_data_dir):
            entry_path = os.path.join(self.raw_data_dir, entry)
            if os.path.isdir(entry_path):
                try:
                    num = extract_patient_number(entry)
                    if num is None:
                        continue
                    if num not in folders_map:
                        folders_map[num] = []
                    folders_map[num].append(entry)
                except Exception:
                    # Ignore folders that do not match patient ID naming conventions
                    continue
        return folders_map

    def _load_metadata(self) -> pd.DataFrame:
        """Loads and pre-processes the Excel metadata spreadsheet."""
        if not os.path.exists(self.metadata_excel_path):
            raise FileNotFoundError(f"Metadata Excel file not found at: {self.metadata_excel_path}")
            
        df = pd.read_excel(self.metadata_excel_path)
        
        # Add integer ID column for easy joining
        df["patient_id_int"] = df["ID"].apply(extract_patient_number)
        # Drop rows that don't have a valid patient ID (e.g. summary row "Total" or empty rows)
        df = df.dropna(subset=["patient_id_int"])
        df["patient_id_int"] = df["patient_id_int"].astype(int)
        df.set_index("patient_id_int", inplace=True)
        return df

    def get_valid_patient_ids(self) -> List[int]:
        """Returns the sorted list of patient integer IDs that exist in the folders map."""
        return sorted(list(self.patient_folders_map.keys()))

    def get_patient_folders(self, patient_id: Union[str, int]) -> List[str]:
        """Returns the list of folder names for a given patient ID."""
        num = extract_patient_number(patient_id)
        return self.patient_folders_map.get(num, [])

    def resolve_paths_for_folder(self, folder_name: str) -> Dict[str, str]:
        """
        Resolves individual scan sequence files within a patient folder.
        Returns a dictionary of sequence -> absolute file path.
        """
        folder_path = os.path.join(self.raw_data_dir, folder_name)
        if not os.path.exists(folder_path):
            raise FileNotFoundError(f"Patient folder not found: {folder_path}")

        # The prefix is the folder name with '_nifti' stripped from the end
        prefix = folder_name
        if folder_name.endswith("_nifti"):
            prefix = folder_name[:-6]

        sequences = {
            "T1": f"{prefix}_T1.nii",
            "T1c": f"{prefix}_T1c.nii",
            "T2": f"{prefix}_T2.nii",
            "FLAIR": f"{prefix}_FLAIR.nii",
            "tumor_segmentation": f"{prefix}_tumor_segmentation.nii"
        }

        resolved_paths = {}
        for seq_key, filename in sequences.items():
            full_path = os.path.join(folder_path, filename)
            # Support .nii.gz if it exists, fallback to .nii
            if not os.path.exists(full_path):
                gz_path = full_path + ".gz"
                if os.path.exists(gz_path):
                    full_path = gz_path
                else:
                    raise FileNotFoundError(f"Expected sequence file not found: {full_path}")
            resolved_paths[seq_key] = full_path

        return resolved_paths

    def get_patient_metadata(self, folder_name: str) -> Dict[str, any]:
        """
        Retrieves the molecular subtyping target labels for a specific scan folder.
        """
        num = extract_patient_number(folder_name)
        if num not in self.metadata_df.index:
            raise KeyError(f"Patient ID {num} not found in metadata Excel.")
            
        row_or_df = self.metadata_df.loc[num]
        
        if isinstance(row_or_df, pd.DataFrame):
            # We have multiple rows for this patient (e.g., baseline and longitudinal follow-up)
            is_fu = "_FU" in folder_name
            matched_row = None
            for idx, row in row_or_df.iterrows():
                row_id = str(row["ID"])
                row_is_fu = "_FU" in row_id
                if is_fu == row_is_fu:
                    if is_fu:
                        # Extract suffix (e.g., FU016d) from both and compare
                        fu_match_folder = re.search(r"FU\w+", folder_name)
                        fu_match_row = re.search(r"FU\w+", row_id)
                        if fu_match_folder and fu_match_row:
                            if fu_match_folder.group(0).lower() == fu_match_row.group(0).lower():
                                matched_row = row
                                break
                    else:
                        matched_row = row
                        break
            if matched_row is None:
                row = row_or_df.iloc[0]
            else:
                row = matched_row
        else:
            row = row_or_df
            
        # Extract features of interest
        metadata = {
            "ID": row["ID"],
            "Sex": row["Sex"],
            "Age": row["Age at MRI"],
            "Grade": int(row["WHO CNS Grade"]) if pd.notna(row["WHO CNS Grade"]) else None,
            "MGMT_status": str(row["MGMT status"]).strip().lower() if pd.notna(row["MGMT status"]) else None,
            "1p19q": str(row["1p/19q"]).strip().lower() if pd.notna(row["1p/19q"]) else None,
            "IDH": str(row["IDH"]).strip() if pd.notna(row["IDH"]) else None
        }
        return metadata
