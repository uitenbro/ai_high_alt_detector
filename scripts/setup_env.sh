# 1) Create venv
python -m venv ../venv

# 2) Activate it
source ../venv/bin/activate

# 3) Install dependencies in safe order:
pip install --upgrade pip
pip install "numpy==1.26.4"
pip install "opencv-python==4.10.0.84" --no-deps
pip install --extra-index-url https://google-coral.github.io/py-repo/ pycoral~=2.0
pip install "pillow>10.0"
pip install "tflite-runtime==2.5.0.post1"
pip install "tensorflow==2.13.0"
pip install importlib-metadata
pip install tqdm
pip list
