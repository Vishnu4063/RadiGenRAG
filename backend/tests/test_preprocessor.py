import os
import sys
import unittest
import SimpleITK as sitk
from dotenv import load_dotenv

# Ensure backend directory is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.core.loader import DataLoader, extract_patient_number, to_excel_id, to_nifti_id
from app.core.preprocessor import (
    reorient_image,
    resample_image,
    align_to_reference,
    z_score_normalize,
    preprocess_patient_case
)
from radiomics import featureextractor

class TestPreprocessor(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        load_dotenv()
        cls.raw_dir = os.getenv("RAW_DATA_DIR", r"d:\RadiGenRAG\ValidPatients")
        cls.excel_path = os.getenv("METADATA_FILE", r"d:\RadiGenRAG\UCSF-PDGM-metadata_v5-processed.xlsx")
        cls.loader = DataLoader(cls.raw_dir, cls.excel_path)
        
        # Test case: we use UCSF-PDGM-0391_FU016d_nifti because it validates longitudinal cases
        cls.test_folder = "UCSF-PDGM-0391_FU016d_nifti"

    def test_id_normalization(self):
        """Verifies extracting patient numbers and formatting IDs."""
        self.assertEqual(extract_patient_number(23), 23)
        self.assertEqual(extract_patient_number("UCSF-PDGM-023"), 23)
        self.assertEqual(extract_patient_number("UCSF-PDGM-0023_nifti"), 23)
        self.assertEqual(extract_patient_number("UCSF-PDGM-0391_FU016d_nifti"), 391)
        
        # Excel IDs have 3-digit padding
        self.assertEqual(to_excel_id(23), "UCSF-PDGM-023")
        self.assertEqual(to_excel_id("UCSF-PDGM-0023_nifti"), "UCSF-PDGM-023")
        
        # NIfTI folder IDs have 4-digit padding
        self.assertEqual(to_nifti_id(23), "UCSF-PDGM-0023")
        self.assertEqual(to_nifti_id("UCSF-PDGM-023"), "UCSF-PDGM-0023")

    def test_metadata_resolution(self):
        """Verifies loading labels and resolving baseline vs. longitudinal metadata."""
        # Baseline scan check
        meta_baseline = self.loader.get_patient_metadata("UCSF-PDGM-0391_nifti")
        self.assertEqual(meta_baseline["ID"], "UCSF-PDGM-391")
        self.assertEqual(meta_baseline["Grade"], 4)
        self.assertEqual(meta_baseline["MGMT_status"], "positive")
        self.assertEqual(meta_baseline["IDH"], "wildtype")
        
        # Follow-up scan check
        meta_fu = self.loader.get_patient_metadata("UCSF-PDGM-0391_FU016d_nifti")
        self.assertEqual(meta_fu["ID"], "UCSF-PDGM-0391_FU016d")
        self.assertEqual(meta_fu["Grade"], 4)
        self.assertEqual(meta_fu["MGMT_status"], "positive")
        self.assertEqual(meta_fu["IDH"], "wildtype")

    def test_preprocessing_alignment(self):
        """Verifies spatial orientation, grid alignment, resampling, and normalization."""
        # Resolve paths
        paths = self.loader.resolve_paths_for_folder(self.test_folder)
        for key in ["T1", "T1c", "T2", "FLAIR", "tumor_segmentation"]:
            self.assertTrue(key in paths)
            self.assertTrue(os.path.exists(paths[key]))
            
        # Run preprocessing
        preprocessed = preprocess_patient_case(paths)
        
        # Verify all sequences are present and are SimpleITK Image objects
        for key in ["T1", "T1c", "T2", "FLAIR", "tumor_segmentation"]:
            self.assertTrue(isinstance(preprocessed[key], sitk.Image))
            
        t1c = preprocessed["T1c"]
        # Verify isotropic resampling
        self.assertAlmostEqual(t1c.GetSpacing()[0], 1.0)
        self.assertAlmostEqual(t1c.GetSpacing()[1], 1.0)
        self.assertAlmostEqual(t1c.GetSpacing()[2], 1.0)
        
        # Verify other modalities are resampled and registered onto the exact T1c spatial grid
        for key in ["T1", "T2", "FLAIR", "tumor_segmentation"]:
            other_img = preprocessed[key]
            self.assertEqual(other_img.GetSize(), t1c.GetSize())
            self.assertEqual(other_img.GetSpacing(), t1c.GetSpacing())
            self.assertEqual(other_img.GetOrigin(), t1c.GetOrigin())
            self.assertEqual(other_img.GetDirection(), t1c.GetDirection())
            
        # Verify Z-score normalization for T1c (mean should be close to 0, std close to 1 inside mask)
        # Brain mask is defined where T1c > 0 (or original image > 0)
        # Note: due to zero-masking background, we check strictly inside the non-zero mask region.
        img_arr = sitk.GetArrayFromImage(t1c)
        mask_pixels = img_arr[img_arr != 0]
        self.assertAlmostEqual(img_arr.mean(), 0.0, delta=0.5)
        self.assertAlmostEqual(mask_pixels.mean(), 0.0, delta=0.1)
        self.assertAlmostEqual(mask_pixels.std(), 1.0, delta=0.1)

    def test_pyradiomics_extraction(self):
        """Verifies extracting non-null features using PyRadiomics from preprocessed images."""
        paths = self.loader.resolve_paths_for_folder(self.test_folder)
        preprocessed = preprocess_patient_case(paths)
        
        seg = preprocessed["tumor_segmentation"]
        bin_seg = sitk.BinaryThreshold(seg, lowerThreshold=1, upperThreshold=255, insideValue=1, outsideValue=0)
        
        # Verify there is a tumor label in the segmentation to extract features from
        statistics = sitk.LabelShapeStatisticsImageFilter()
        statistics.Execute(bin_seg)
        self.assertTrue(statistics.HasLabel(1))
        
        # Setup extractor with config
        config_path = os.path.join(os.path.dirname(__file__), "..", "app", "models", "pyradiomics_config.yaml")
        extractor = featureextractor.RadiomicsFeatureExtractor(config_path)
        
        # Extract features for T1c modality
        features = extractor.execute(preprocessed["T1c"], bin_seg)
        
        # Assert that we have extracted features (e.g. shape, glcm, glrlm, glszm, firstorder)
        self.assertTrue(len(features) > 0)
        
        # Check that we got specific classes of features
        feature_keys = list(features.keys())
        has_shape = any("shape_" in k for k in feature_keys)
        has_firstorder = any("firstorder_" in k for k in feature_keys)
        has_glcm = any("glcm_" in k for k in feature_keys)
        
        self.assertTrue(has_shape, "Missing shape features in extraction results")
        self.assertTrue(has_firstorder, "Missing first-order intensity features in extraction")
        self.assertTrue(has_glcm, "Missing texture GLCM features in extraction")
        
        # Verify values are populated and not null/NaN
        for k in ["original_firstorder_Mean", "original_shape_VoxelVolume"]:
            self.assertTrue(k in features)
            self.assertIsNotNone(features[k])
            # Check for float NaN: float('nan') == value is false, but math.isnan is better or comparing with itself (v != v)
            val = features[k]
            self.assertTrue(val == val, f"Feature {k} is NaN")

if __name__ == "__main__":
    unittest.main()
