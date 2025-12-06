"""Test the detector"""
import os
import sys

# ============== CONFIGURATION ==============
DATA_DIR = r"D:\RL inbreast\INbreast Release 1.0\AllDICOMs"
# ===========================================

# Test imports
try:
    from pipeline import MammogramDetector
    print("Import successful!")
except Exception as e:
    print(f"Import failed: {e}")
    sys.exit(1)

# Initialize detector
print("\nInitializing detector...")
detector = MammogramDetector()

# Test on sample image if available
data_dir = DATA_DIR
if os.path.exists(data_dir):
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut
    import numpy as np
    
    dcm_files = [f for f in os.listdir(data_dir) if f.endswith('.dcm')][:3]
    
    for f in dcm_files:
        print(f"\nTesting: {f}")
        dcm = pydicom.dcmread(os.path.join(data_dir, f))
        img = apply_voi_lut(dcm.pixel_array, dcm)
        img = ((img - img.min()) / (img.max() - img.min() + 1e-8) * 255).astype(np.uint8)
        
        result = detector.detect(img)
        print(f"  Detections: {result.count}")
        
        detector.visualize(result, f'outputs/test_{f.replace(".dcm", ".png")}', img)
    
    print("\nTest complete! Check outputs/ folder.")
else:
    print("Dataset not found for testing")
