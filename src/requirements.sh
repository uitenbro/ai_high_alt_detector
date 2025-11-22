# Install numpy FIRST (lock it)
pip install "numpy==1.26.4"

# Install opencv WITHOUT deps to avoid numpy upgrade
pip install "opencv-python==4.10.0.84" --no-deps

# Install other dependencies
pip install pillow>=10.0

# Coral pycoral package
pip install --extra-index-url https://google-coral.github.io/py-repo/ pycoral~=2.0

# macOS-compatible tflite-runtime
pip install "tflite-runtime==2.5.0.post1"

# Display installed packages
pip list