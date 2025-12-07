# final_verify.py
import os
import sys

try:
    import tensorflow as tf
    print(f"✅ TensorFlow Loaded: {tf.__version__}")
    
    # Check if Keras is loading correctly (common failure point)
    import keras
    print(f"✅ Keras Loaded: {keras.__version__}")
    
    # Check Object Detection
    import object_detection
    print("✅ Object Detection API: Accessible")

    # Check for the specific AWS build indicator (optional, but good to see)
    if "aws" in sys.modules['tensorflow'].__file__:
        print("✅ Verified: Using AWS-optimized build")
    else:
        print("ℹ️  Note: Using standard path (this is fine if versions match)")

except ImportError as e:
    print(f"❌ IMPORT ERROR: {e}")
except AttributeError as e:
    print(f"❌ VERSION MISMATCH: {e}")
    print("   (This usually means Keras 3.x is trying to run on TF 2.x code)")