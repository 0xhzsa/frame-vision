# frame-vision

**CLIP ViT-B/32 + YOLO11n + RapidOCR — one local pass that actually watches your reels.**

Built for social media video: sample the frames, then read each one three ways.

| model | what it answers |
| --- | --- |
| **CLIP ViT-B/32** (ONNX, quantized) | setting, action, shot size, colour — zero-shot, softmax over a fixed prompt set with confidence + margin |
| **YOLO11n** (ONNX) | people and objects, with boxes and scores (COCO-80) |
| **RapidOCR** | burned-in captions, handles, CTAs, view counts — verbatim |

Everything is measured from pixels. No captions metadata, no hashtags from the post, no audio, no engagement numbers from the API — every field is either backed by a score or left `null`.

CPU only. No API key, no GPU, no cloud. ~165 MB of open weights.

![reel with detections](assets/reel-detections.jpg)

![ad frame with detections](assets/ad-frame-detections.jpg)

## Why this exists

If you're building an agent that operates real social apps — Instagram, TikTok, X, YouTube — you know the problem: a vision model can tell you *what* a reel is about, but not in a form you can act on.

- **Ask a captioner** and you get prose — "a person in a kitchen". Useful once, impossible to diff across a library of competitor reels, and it happily invents a CTA that was never on screen.
- **Ask OCR alone** and you get `595K views` with no idea there's a person holding the product above it, and no way to tell a hook from a hashtag.
- **Ask a cloud video API** and you get a per-minute bill, a rate limit, and your unreleased creative uploaded to somebody else's GPU.

So this runs one local pass and hands your agent JSON it can actually use:

- `on_screen_text` **verbatim** — hooks, CTAs, handles, hashtags, view counts, searchable and diffable across videos;
- `detections` with boxes + confidences — grounded element selection ("the cup", "the product") instead of guessing pixel coordinates;
- `setting` / `action` / `shot_size` with softmax `p` + `margin` — classify or route a clip without another model call;
- `description` — the one-line human summary of the frame;
- every field scored or `null` — nothing to fact-check, nothing to sanitize before the action layer sees it.

Measured on a CPU laptop: 8 frames from a 22s 720×1280 reel with OCR reads = 25s; a 6-frame pass with three OCR reads = 2.3s. Weights are ~167 MB, fetched once, and your footage never leaves the machine.

Jobs it powers: indexing a competitor's reel library and searching it by caption text · finding every frame where the CTA or price is on screen · picking cover frames · UGC / ad intake and moderation triage · feeding an agent's action layer element positions instead of raw pixels.

## Why not just `ffmpeg`?

ffmpeg is the best decoder there is — and it is already underneath this (OpenCV ships its ffmpeg backend). What it cannot do is **tell you what is in the frame**. `ffmpeg -vf fps=1` gives you a pile of JPEGs and a timestamp; you still have nothing to search, filter or index.

This is the missing reading layer on top: same sampling step, then a real answer per frame — `wide shot, person holding a cup, caption reads "Top5 USEFUL kitchen finds", 595K views` — as structured JSON instead of files.

| | `ffmpeg` alone | cloud vision / big VLM | **frame-vision** |
| --- | --- | --- | --- |
| output | files + timestamps | fluent paragraph | scored, fielded scene records |
| cost | free | per minute of video, or a GPU | free, offline |
| your footage | local | uploaded | never leaves the machine |
| burned-in text | none | paraphrased | verbatim OCR |
| wrong answers | n/a | confident hallucinations | dropped below the score floor → `null` |
| size | GBs | 7B+ params | 165 MB total, CPU |

## Why not a big model (Florence-2, LLaVA, Qwen-VL, GPT-4o)?

- **Speed/size** — three quantized ONNX graphs, seconds for a whole reel on CPU. A 7B VLM needs a GPU and minutes per clip; a cloud API costs per minute and rate-limits you.
- **Honesty** — VLM captions read beautifully and are confidently wrong. Here every field carries its evidence: CLIP gives `p` + `margin` per prompt group, YOLO gives a box confidence, RapidOCR gives a text score. Below the floor the field is `null`, never a guess.
- **Text** — a captioner rewrites your hook, your CTA and your handles. RapidOCR copies them exactly, so `@husfinds`, `595K views`, `AmazonPrime Day` stay searchable and comparable across videos.
- **Determinism** — same input, same output, every run. No sampling temperature, no "slightly different caption today".
- **Auditability** — each record carries provenance: which model produced which field, and what was deliberately ignored.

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
python vision_pass.py reel.mp4 --out out --frames 8 --fps 0.4
python vision_pass.py ad.mp4 --out out --fps 0.3     # slower cut? sample denser
python vision_pass.py cover.jpg --out out            # single image works too
```

```
clip ready 2.7s
ocr ready
yolo ready
sampled 8 frames / reel.mp4 (22.0s, 659 total)
[   0.0s] overhead flat lay shot. dim neutral light.
[   2.5s] wide shot. showing person. a person holding an object. on-screen text "99 95 93 ...
[   5.0s] wide shot. showing person, cup. a person holding an object. cup visible. on-screen text ...
...
report -> out/report.json  (25.0s)
```

Outputs:

- `out/report.json` — one scene object per sampled frame
- `out/frames/shot_*.jpg` — annotated screenshot per frame (boxes, labels, CLIP chips, OCR strip)

## Output shape

```json
{
  "model": "openai/clip-vit-base-patch32 + yolo11n + rapidocr",
  "duration_s": 22.0,
  "frames_sampled": 8,
  "summary": "8 sampled frames over 22.0s. Opening frame: overhead flat lay shot.",
  "scenes": [
    {
      "frame": 1, "t_s": 2.5,
      "description": "wide shot. showing person. a person holding an object. on-screen text \"...\".",
      "shot_size": "wide",
      "setting": "a kitchen counter",
      "subject": "person, cup",
      "action": "a person holding an object",
      "on_screen_text": "99 95 93 Scramble upurname ... @husfinds @kami.larae 160K views",
      "lighting": "evenly lit warm light",
      "dominant_colour": "brown",
      "detections": [{"label": "person", "score": 0.75, "box": [44.0, 642.0, 240.0, 917.0]}],
      "clip": {
        "setting":  {"label": "a kitchen counter", "p": 0.27, "margin": 0.05},
        "action":   {"label": "a person opening a jar", "p": 0.20},
        "shot_size":{"label": "an overhead flat-lay photo", "p": 0.39}
      }
    }
  ]
}
```

Rules baked in:

- **shot size is measured**, from how much of the frame the person/object box covers — CLIP is only the fallback;
- an object is only named when it shows up in at least two sampled frames (kills flicker);
- CLIP fields are dropped below a probability + margin floor instead of guessing;
- burned-in text is copied verbatim, never summarised;
- captions, handles, hashtags, audio and engagement from the post are explicitly ignored.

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

## Limits

- no audio / speech-to-text, no Whisper in this repo;
- frames are sampled independently — scene cuts are not reasoned about yet;
- CLIP prompt sets are fixed in `GROUPS`; add your own to specialise (niche settings, products);
- YOLO11n is COCO-80 — swap in a bigger detector via `YOLO_MODEL` for niche objects.

## Credits

- [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32) ONNX export by [Xenova](https://huggingface.co/Xenova/clip-vit-base-patch32) (MIT)
- [yolo11n](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
- [RapidOCR](https://github.com/RapidAI/RapidOCR) (Apache-2.0)

## License

MIT — see [LICENSE](LICENSE). Note that YOLO11n weights are AGPL-3.0; the code here is MIT and the weights are downloaded by `fetch_models.py`, not shipped.
