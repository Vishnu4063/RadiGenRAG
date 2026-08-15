import os
import sys
import argparse
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from app.models.dataset3d import GliomaDataset3D

def main():
    parser = argparse.ArgumentParser(description="Pre-cache preprocessed 3D cropped scans to accelerate training.")
    parser.add_argument("--limit", type=int, default=None, help="Limit the number of scans to cache (for testing).")
    args = parser.parse_args()
    
    print("=== Start Pre-caching Glioma 3D Dataset ===")
    
    start_time = time.time()
    
    splits = ["train", "val", "test"]
    total_cached = 0
    
    for split in splits:
        print(f"\nProcessing split: {split}...")
        try:
            dataset = GliomaDataset3D(split=split)
        except FileNotFoundError as e:
            print(f"Error loading split {split}: {e}")
            continue
            
        n = len(dataset)
        print(f"Found {n} scans in split '{split}'.")
        
        # Calculate limit for this split based on global limit
        if args.limit is not None:
            remaining = args.limit - total_cached
            if remaining <= 0:
                break
            limit = min(remaining, n)
        else:
            limit = n
            
        for i in range(limit):
            folder_name = dataset.folders[i]
            print(f"[{total_cached + 1}] Caching {folder_name}...", end="", flush=True)
            
            t0 = time.time()
            # Accessing dataset[i] triggers preprocessing, cropping, and caching
            _ = dataset[i]
            t1 = time.time()
            
            print(f" Done ({t1 - t0:.2f}s)")
            total_cached += 1
            
    elapsed = time.time() - start_time
    print(f"\n=== Pre-caching Completed ===")
    print(f"Successfully processed and cached {total_cached} scans.")
    print(f"Total time elapsed: {elapsed:.2f} seconds.")

if __name__ == "__main__":
    main()
