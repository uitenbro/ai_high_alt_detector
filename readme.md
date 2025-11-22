# Ravenity AI

This repository contains the development environment and example code for running
Google Coral Edge TPU accelerated inference for the Ravenity flight system.

---

## Project Structure

ravenity_ai/
├── src/ # Python source code
│ ├── coral_classifier.py
│ ├── demo_classify_stream.py
│ └── <add your code here>
│
├── models/ # Base TFLite models + optional EdgeTPU versions
│ ├── mobilenet_v2_1.0_224_quant.tflite
│ ├── imagenet_labels.txt
│ └── (optional) mobilenet_v2_1.0_224_quant_edgetpu.tflite
│
└── scripts/
  └── setup_env.sh # Environment setup script

# Setup your environment with 
source script/setup_env.sh

# Run example classifier
cd src
python demo_classify_stream.py
