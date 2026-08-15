import os
import sys
import torch
import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt

# Ensure backend directory is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.models.dataset3d import crop_and_pad_3d, GliomaDataset3D
from app.models.resnet3d import resnet50_3d

# grad-cam imports
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# Wrapper to isolate a single task's output for Grad-CAM
class ModelTaskWrapper(torch.nn.Module):
    def __init__(self, model, task_idx):
        super(ModelTaskWrapper, self).__init__()
        self.model = model
        self.task_idx = task_idx

    def forward(self, x):
        outputs = self.model(x)
        return outputs[self.task_idx]

def main():
    print("=== Start Grad-CAM Verification ===")
    
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    checkpoint_path = os.path.join(project_root, "models", "deep", "checkpoint_best.pth")
    output_dir = os.path.join(project_root, "data", "output_saliency")
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print("Loading model...")
    model = resnet50_3d().to(device)
    
    if os.path.exists(checkpoint_path):
        print(f"Loading weights from: {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    else:
        print("WARNING: checkpoint_best.pth not found. Running verification with random weights.")
        
    model.eval()
    
    # Load validation dataset to pick a patient case
    print("Loading validation dataset...")
    val_dataset = GliomaDataset3D(split="val")
    
    if len(val_dataset) == 0:
        print("ERROR: Validation dataset is empty.")
        sys.exit(1)
        
    # We will pick the first validation case
    folder_name = val_dataset.folders[0]
    patient_id = folder_name.split("_")[0]
    if "_FU" in folder_name:
        patient_id = folder_name.split("_nifti")[0]
        if patient_id.endswith("_nifti"):
            patient_id = patient_id[:-6]
            
    print(f"Selected case: {folder_name} (Patient ID/Folder prefix: {patient_id})")
    
    # Load patient scans
    input_tensor, labels = val_dataset[0]
    input_batch = input_tensor.unsqueeze(0).to(device)  # Add batch dim -> (1, 4, 128, 128, 128)
    
    # Wrap model to isolate the IDH prediction head (task_idx=0)
    wrapped_model = ModelTaskWrapper(model, task_idx=0)
    target_layers = [wrapped_model.model.layer4[-1]]
    
    # Run Grad-CAM
    print("Running Grad-CAM on layer4[-1]...")
    cam = GradCAM(model=wrapped_model, target_layers=target_layers)
    
    # Target the predicted class for IDH
    with torch.no_grad():
        idh_out, _, _ = model(input_batch)
        pred_class = torch.argmax(idh_out, dim=1).item()
        
    targets = [ClassifierOutputTarget(pred_class)]
    
    # Generate heatmap
    grayscale_cam = cam(input_tensor=input_batch, targets=targets)  # shape (1, 128, 128, 128)
    grayscale_cam = grayscale_cam[0]  # shape (128, 128, 128)
    
    print(f"CAM shape: {grayscale_cam.shape}")
    print(f"CAM values range: [{grayscale_cam.min():.4f}, {grayscale_cam.max():.4f}]")
    
    # Assertions
    assert grayscale_cam.shape == (128, 128, 128), f"Expected shape (128, 128, 128), got {grayscale_cam.shape}"
    assert np.all(grayscale_cam >= 0.0) and np.all(grayscale_cam <= 1.0), "CAM values are not normalized in [0, 1]"
    
    # Extract maximum tumor width slice index from tumor segmentation
    file_paths = val_dataset.loader.resolve_paths_for_folder(folder_name)
    from app.core.preprocessor import preprocess_patient_case
    preprocessed = preprocess_patient_case(file_paths)
    
    # Original segmentations
    seg = preprocessed["tumor_segmentation"]
    seg_arr = sitk.GetArrayFromImage(seg)
    
    # Center of mass of the tumor
    non_zero = np.argwhere(seg_arr > 0)
    if len(non_zero) > 0:
        center = np.mean(non_zero, axis=0).astype(int)
    else:
        center = [dim // 2 for dim in seg_arr.shape]
        
    # Crop segmentation and T1c to match cropped model input
    cropped_seg = crop_and_pad_3d(seg_arr, center, crop_size=128)
    t1c_arr = sitk.GetArrayFromImage(preprocessed["T1c"])
    cropped_t1c = crop_and_pad_3d(t1c_arr, center, crop_size=128)
    
    # Find slice index with max tumor area in the crop
    slice_sums = np.sum(cropped_seg > 0, axis=(1, 2))
    if np.max(slice_sums) > 0:
        max_slice_idx = np.argmax(slice_sums)
    else:
        max_slice_idx = 64  # center slice fallback
        
    print(f"Max tumor width slice index in crop: {max_slice_idx}")
    
    # Extract slices
    t1c_slice = cropped_t1c[max_slice_idx, :, :]
    cam_slice = grayscale_cam[max_slice_idx, :, :]
    
    # Normalize T1c slice to [0, 1] for visualization
    t1c_slice_norm = (t1c_slice - t1c_slice.min()) / (t1c_slice.max() - t1c_slice.min() + 1e-8)
    
    # Generate colormap overlay
    import cv2
    cam_colored = cv2.applyColorMap(np.uint8(255 * cam_slice), cv2.COLORMAP_JET)
    cam_colored = cv2.cvtColor(cam_colored, cv2.COLOR_BGR2RGB) / 255.0
    
    # Blend overlay: 60% T1c, 40% CAM
    t1c_rgb = np.stack([t1c_slice_norm, t1c_slice_norm, t1c_slice_norm], axis=-1)
    overlay = 0.6 * t1c_rgb + 0.4 * cam_colored
    overlay = np.clip(overlay, 0.0, 1.0)
    
    # Save output image
    # Note: PLAN.md specifies output_saliency/[patient_id]_gradcam.png
    output_filename = f"{patient_id}_gradcam.png"
    output_path = os.path.join(output_dir, output_filename)
    plt.imsave(output_path, overlay)
    
    print(f"Grad-CAM visualization saved to: {output_path}")
    assert os.path.exists(output_path), "Failed to save Grad-CAM visualization image"
    print("Verification Successful!")

if __name__ == "__main__":
    main()
