#!/bin/bash

# 0) [CRITICAL] Install system-level protobuf compiler
# The python 'protobuf' package does NOT include the compiler executable needed later.
sudo apt-get update
sudo apt-get install -y protobuf-compiler

# 1) Clean Cleanup (Delete old venv if exists)
echo "Removing old environment..."
rm -rf ../venv

# 2) Create venv
echo "Creating new venv..."
python3.10 -m venv ../venv

# 3) Activate it
source ../venv/bin/activate
pip install --upgrade pip

# ---------------------------------------------------------
# CORE STACK (The "Safe" Versions)
# ---------------------------------------------------------
echo "Installing Core TensorFlow Stack..."

# 1. Standard TensorFlow 2.13 (Includes GPU support automatically on DGX)
pip install "tensorflow==2.13.0"

# 2. Critical dependencies pinned to match TF 2.13
pip install "keras==2.13.1"
pip install "tensorboard==2.13.0"
pip install "tensorflow-estimator==2.13.0"
pip install "protobuf==3.20.3"
pip install "numpy==1.24.3"

# ---------------------------------------------------------
# API DEPENDENCIES
# ---------------------------------------------------------
echo "Installing API Dependencies..."

# 3. Utilities & Libraries required by Object Detection API
# We install these MANUALLY now so we can skip deps later
pip install "cython" "lxml" "jupyter" "matplotlib" "pandas" "pillow" 
pip install "contextlib2" "tf-slim" "pycocotools"
pip install "lvis==0.5.3" --no-deps
pip install "scipy==1.10.1"
pip install "opencv-python==4.8.0.74" --no-deps
# Install the matching IO library without breaking dependencies
pip install "tensorflow-io==0.34.0" --no-deps
pip install "tqdm"

# Install the missing utilities for tf-models-official
pip install "gin-config" \
            "google-api-python-client" \
            "oauth2client" \
            "py-cpuinfo" \
            "sentencepiece" \
            "seqeval" \
            "tensorflow-model-optimization==0.7.5" \
            "tensorflow-hub>=0.6.0" \
            "tensorflow-datasets" \
            --no-deps

# 4. Official Models Library (Pinned to 2.13 to avoid upgrades)
pip install "tf-models-official==2.13.2" --no-deps


# ---------------------------------------------------------
# OBJECT DETECTION API INSTALL
# ---------------------------------------------------------
echo "Installing Object Detection API..."

cd ~/AI_Projects/models/research

# 5. Compile Protobufs (CRITICAL STEP - Do not skip!)
echo "Compiling Protos..."
protoc object_detection/protos/*.proto --python_out=.

# 6. Install the API Package
# KEY FIX: We use --no-deps to stop it from upgrading TensorFlow to 2.19
cp object_detection/packages/tf2/setup.py .
python3 -m pip install . --no-deps

# Return to root
cd ../..

# ---------------------------------------------------------
# VERIFICATION
# ---------------------------------------------------------
echo "------------------------------------------------"
echo "Final Version Check (Should be TF 2.13 & Keras 2.13)"
pip list | grep -E "tensorflow|keras|numpy|protobuf"
echo "------------------------------------------------"

echo "Verifying Import..."
python3 -c "import object_detection; print('✅ Object Detection API installed successfully!')"