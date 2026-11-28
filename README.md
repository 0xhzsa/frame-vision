# frame-vision

**CLIP ViT-B/32 + YOLO11n + RapidOCR — one local pass that actually watches your video.**

Sample frames, then read each one three ways:

| model | what it answers |
| --- | --- |
| **CLIP ViT-B/32** (ONNX, quantized) | setting, action, shot size, colour — zero-shot, softmax over a fixed prompt set with confidence + margin |
| **YOLO11n** (ONNX) | people and objects, with boxes and scores (COCO-80) |
| **RapidOCR** | burned-in / on-screen text, verbatim |

Everything is measured from pixels. No captions, no handles, no hashtags, no audio, no engagement numbers — every field is either backed by a detector score or left `null`.

CPU only. No API key, no GPU, no cloud. ~165 MB of open weights.

![annotated frame with detections](assets/annotated-bus.jpg)

![video sweep](assets/video-sweep.jpg)

![terminal output](assets/terminal-output.jpg)

![report json](assets/report-json.jpg)

## Install

```bash
git clone https://github.com/0xhzsa/frame-vision.git
cd frame-vision
python -m venv .venv && source .venv/bin/activate   # .venv\Scripts\activate on Windows
pip install -r requirements.txt
python fetch_models.py          # ~165 MB, once
```

## Run

```bash
python vision_pass.py input.mp4 --out out --frames 8 --fps 0.5
python vision_pass.py photo.jpg --out out            # single image works too
```

```
clip ready 4.4s
ocr ready
yolo ready
sampled 8 frames / people.mp4 (53.9s, 647 total)
[   0.0s] overhead flat lay shot. evenly lit neutral light.
[   2.0s] wide shot. showing person. a person in frame. evenly lit neutral light.
...
report -> out/report.json  (4.9s)
```

Outputs:

- `out/report.json` — one scene object per sampled frame
- `out/frames/shot_*.jpg` — annotated screenshot per frame (boxes, labels, CLIP chips, OCR strip)

## Output shape

```json
{
  "model": "openai/clip-vit-base-patch32 + yolo11n + rapidocr",
  "duration_s": 53.9,
  "frames_sampled": 8,
  "summary": "8 sampled frames over 53.9s. Opening frame: overhead flat lay shot.",
  "scenes": [
    {
      "frame": 1, "t_s": 2.0,
      "description": "wide shot. showing person. a person in frame. evenly lit neutral light.",
      "shot_size": "wide",
      "setting": "an outdoor street",
      "subject": "person",
      "product_visible": null,
      "action": "a person in frame",
      "on_screen_text": null,
      "lighting": "evenly lit neutral light",
      "dominant_colour": "grey",
      "detections": [{"label": "person", "score": 0.87, "box": [431.2, 108.5, 486.7, 163.9]}],
      "clip": {
        "setting":  {"label": "an outdoor street", "p": 0.23, "margin": 0.05},
        "action":   {"label": "a person walking",  "p": 0.31, "margin": 0.06},
        "shot_size":{"label": "a wide shot photo", "p": 0.56, "margin": 0.18}
      }
    }
  ]
}
```

Rules baked in:

- **shot size is measured**, from how much of the frame the person/object box covers — CLIP is only the fallback.
- an object is only named when it shows up in at least two sampled frames (kills flicker);
- CLIP fields are dropped below a probability + margin floor instead of guessing;
- burned-in text is copied verbatim, never summarised;
- `made_with`-style claims are evidence strings, not vibes.

## Flags

| flag | default | |
| --- | --- | --- |
| `--fps` | 1.0 | sampling rate |
| `--frames` | 8 | max sampled frames |
| `--ocr-frames` | 3 | how many frames get an OCR read (OCR is the slow part) |
| `--batch` | 8 | CLIP batch size |
| `--clip-threads` / `--ocr-threads` | 8 / 4 | intra-op threads |
| `--no-annotate` | | skip the annotated screenshots |
| `--photo-mode` | | treat the input as a still |

Model paths are overridable with `VISION_MODELS`, `CLIP_TEXT_MODEL`, `CLIP_VISION_MODEL`, `CLIP_TOKENIZER`, `YOLO_MODEL`.

## Credits

- [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32) ONNX export by [Xenova](https://huggingface.co/Xenova/clip-vit-base-patch32) (MIT)
- [yolo11n](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
- [RapidOCR](https://github.com/RapidAI/RapidOCR) (Apache-2.0)

## License

MIT — see [LICENSE](LICENSE). Note that YOLO11n weights are AGPL-3.0; the code here is MIT and the weights are downloaded by `fetch_models.py`, not shipped.
