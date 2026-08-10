import numpy as np
import SimpleITK as sitk
from typing import Dict, Optional, Tuple

def reorient_image(image: sitk.Image, target_orientation: str = "LPS") -> sitk.Image:
    """
    Reorients the input image to a target physical orientation (default is LPS).
    """
    return sitk.DICOMOrient(image, target_orientation)

def resample_image(
    image: sitk.Image, 
    out_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0), 
    is_label: bool = False
) -> sitk.Image:
    """
    Resamples an image to a target isotropic voxel spacing (e.g. 1mm x 1mm x 1mm).
    Uses Linear interpolation for structural scans and Nearest Neighbor for labels.
    """
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()
    
    # If spacing is already identical to target, return original image
    if original_spacing == out_spacing:
        return image
        
    out_size = [
        int(round(original_size[i] * original_spacing[i] / out_spacing[i]))
        for i in range(3)
    ]
    
    resample = sitk.ResampleImageFilter()
    resample.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear)
    resample.SetOutputSpacing(out_spacing)
    resample.SetSize(out_size)
    resample.SetOutputDirection(image.GetDirection())
    resample.SetOutputOrigin(image.GetOrigin())
    resample.SetTransform(sitk.Transform())  # Identity transform
    resample.SetDefaultPixelValue(0)
    
    return resample.Execute(image)

def align_to_reference(
    moving_image: sitk.Image, 
    reference_image: sitk.Image, 
    is_label: bool = False
) -> sitk.Image:
    """
    Resamples/aligns a moving image into the exact spatial grid (origin, size, spacing, direction)
    of a reference image. Uses Identity transform mapping via physical coordinates.
    """
    resample = sitk.ResampleImageFilter()
    resample.SetReferenceImage(reference_image)
    resample.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear)
    resample.SetTransform(sitk.Transform())  # Identity transform
    resample.SetDefaultPixelValue(0)
    return resample.Execute(moving_image)

def z_score_normalize(image: sitk.Image, mask: Optional[sitk.Image] = None) -> sitk.Image:
    """
    Applies Z-score intensity normalization strictly inside the non-zero mask region.
    If no mask is provided, computes mask as voxels with intensity > 0.
    """
    img_arr = sitk.GetArrayFromImage(image)
    
    if mask is not None:
        mask_arr = sitk.GetArrayFromImage(mask)
        brain_pixels = img_arr[mask_arr > 0]
    else:
        brain_pixels = img_arr[img_arr > 0]
        mask_arr = (image > 0)
        
    if len(brain_pixels) == 0:
        # Avoid crash if image is completely empty
        return image
        
    mean = np.mean(brain_pixels)
    std = np.std(brain_pixels)
    
    if std == 0:
        std = 1.0
        
    normalized_arr = (img_arr - mean) / std
    
    # Zero out background voxels
    if mask is not None:
        normalized_arr[mask_arr == 0] = 0
    else:
        normalized_arr[img_arr == 0] = 0
        
    normalized_image = sitk.GetImageFromArray(normalized_arr)
    normalized_image.CopyInformation(image)
    return normalized_image

def preprocess_patient_case(file_paths: Dict[str, str]) -> Dict[str, sitk.Image]:
    """
    Orchestrates the entire in-memory preprocessing pipeline for a patient case:
      1. Loads all modalities and reorients them to LPS.
      2. Resamples the T1c volume to 1mm isotropic spacing to serve as the reference grid.
      3. Aligns T1, T2, FLAIR, and tumor segmentation to the T1c reference grid.
      4. Computes a brain mask from T1c and applies Z-score normalization to structural sequences.
    """
    # 1. Load and reorient T1c as reference
    t1c_raw = sitk.ReadImage(file_paths["T1c"])
    t1c_orient = reorient_image(t1c_raw, "LPS")
    t1c_resampled = resample_image(t1c_orient, (1.0, 1.0, 1.0), is_label=False)
    
    # 2. Load, reorient, and align remaining sequences to the resampled T1c grid
    modalities = ["T1", "T2", "FLAIR"]
    aligned_images = {}
    for mod in modalities:
        raw_img = sitk.ReadImage(file_paths[mod])
        orient_img = reorient_image(raw_img, "LPS")
        aligned_images[mod] = align_to_reference(orient_img, t1c_resampled, is_label=False)
        
    # Load, reorient, and align the tumor segmentation
    seg_raw = sitk.ReadImage(file_paths["tumor_segmentation"])
    seg_orient = reorient_image(seg_raw, "LPS")
    seg_aligned = align_to_reference(seg_orient, t1c_resampled, is_label=True)
    
    # 3. Create brain mask (where T1c signal > 0)
    brain_mask = t1c_resampled > 0
    
    # 4. Perform Z-score normalization on structural scans
    t1c_norm = z_score_normalize(t1c_resampled, brain_mask)
    t1_norm = z_score_normalize(aligned_images["T1"], brain_mask)
    t2_norm = z_score_normalize(aligned_images["T2"], brain_mask)
    flair_norm = z_score_normalize(aligned_images["FLAIR"], brain_mask)
    
    return {
        "T1c": t1c_norm,
        "T1": t1_norm,
        "T2": t2_norm,
        "FLAIR": flair_norm,
        "tumor_segmentation": seg_aligned
    }
