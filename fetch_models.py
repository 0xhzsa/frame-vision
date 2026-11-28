"""Download the four model files (~165 MB total) into ./models.

    python fetch_models.py

CLIP ViT-B/32 ONNX (text + vision, quantized) and its tokenizer come from
Xenova/clip-vit-base-patch32 on Hugging Face; yolo11n.onnx comes from the
Ultralytics release assets. All open weights.
"""
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.environ.get("VISION_MODELS", os.path.join(HERE, "models"))

FILES = {
    "text_model_quantized.onnx":
        "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/text_model_quantized.onnx",
    "vision_model_quantized.onnx":
        "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_quantized.onnx",
    "tokenizer.json":
        "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/tokenizer.json",
    "yolo11n.onnx":
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx",
}


def main():
    os.makedirs(DEST, exist_ok=True)
    for name, url in FILES.items():
        path = os.path.join(DEST, name)
        if os.path.exists(path) and os.path.getsize(path) > 1000:
            print("have   %s" % name)
            continue
        print("fetch  %s" % name, flush=True)
        tmp = path + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
        print("  ->   %.1f MB" % (os.path.getsize(path) / 1e6))
    print("models ready in %s" % DEST)


if __name__ == "__main__":
    sys.exit(main())
