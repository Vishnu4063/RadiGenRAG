import os
import sys
import torch
from dotenv import load_dotenv

load_dotenv()

required_libs = [
    "nibabel",
    "SimpleITK",
    "radiomics",
    "sklearn",
    "xgboost",
    "pandas",
    "chromadb",
    "fastapi",
    "langchain"
]

missing = []
for lib in required_libs:
    try:
        __import__(lib)
    except ImportError:
        missing.append(lib)

print("\n=== RadiGenRAG Environment Verification ===")
print(f"Python Version: {sys.version}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    print(f"Device Capability: {torch.cuda.get_device_capability(0)}")

print(f"Raw data directory path: {os.getenv('RAW_DATA_DIR')}")
print(f"Metadata file path: {os.getenv('METADATA_FILE')}")

if missing:
    print(f"FAILED: Missing libraries {missing}")
    sys.exit(1)
else:
    print("SUCCESS: All required libraries loaded successfully!")
    sys.exit(0)
