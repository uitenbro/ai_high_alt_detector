# Ravenity AI Models

This directory contains **portable base models** and optional **Edge TPU–compiled models** used by the Ravenity AI runtime.

## 📁 Files

### 1. Base TFLite Models (✔ Commit to Git)
These are the source models used for:
- CPU inference
- TPU compilation (`edgetpu_compiler`)
- Reproducible builds
- CI testing

Examples:
- `mobilenet_v2_1.0_224_quant.tflite`
- `mobilenet_v2_1.0_224_inat_bird_quant.tflite`

Base models are **architecture-independent** and safe to version-control.

### 2. Edge TPU Models (Optional – may commit)
These models are compiled specifically for the Coral Edge TPU:

- `mobilenet_v2_1.0_224_quant_edgetpu.tflite`
- `mobilenet_v2_1.0_224_inat_bird_quant_edgetpu.tflite`

They:
- run only on Coral hardware  
- depend on the installed Edge TPU runtime version  
- are not portable across architectures  
- can be re-generated at any time  

It is *okay* to commit them for team convenience, but they are treated as **artifacts**, not source.

## 🔄 Regenerating Edge TPU Models

On **Linux** (flight computer or dev machine with Coral compiler installed):

```bash
cd ravenity_ai/models

# Compile a base TFLite model for Edge TPU
edgetpu_compiler mobilenet_v2_1.0_224_quant.tflite

