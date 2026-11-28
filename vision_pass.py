"""Frame-level video understanding with three tiny local models.

  CLIP ViT-B/32 ONNX   setting, action, shot size, colour (zero-shot)
  YOLO11n ONNX         people and objects, with boxes
  RapidOCR             burned-in text, verbatim

    python vision_pass.py input.mp4 --out out

Writes out/report.json plus an annotated screenshot per sampled frame.
No API keys, no GPU, no cloud.
"""
import argparse
import colorsys
import json
import math
import os
import re
import sys
import time
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tokenizers import Tokenizer
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("VISION_MODELS", os.path.join(HERE, "models"))

CLIP_TEXT = os.environ.get("CLIP_TEXT_MODEL", os.path.join(MODELS, "text_model_quantized.onnx"))
CLIP_VISION = os.environ.get("CLIP_VISION_MODEL", os.path.join(MODELS, "vision_model_quantized.onnx"))
CLIP_TOKENIZER = os.environ.get("CLIP_TOKENIZER", os.path.join(MODELS, "tokenizer.json"))
YOLO_MODEL = os.environ.get("YOLO_MODEL", os.path.join(MODELS, "yolo11n.onnx"))

ENGINE = "clip-vit-b32+yolo11n+rapidocr"
MODEL = "openai/clip-vit-base-patch32 + yolo11n + rapidocr"

GROUPS = {
    "setting": [
        "a photo of a kitchen", "a photo of a bathroom", "a photo of a bedroom",
        "a photo of a living room", "a photo of a retail store", "a photo of a supermarket aisle",
        "a photo of a warehouse", "a photo of a gym", "a photo of a restaurant or cafe",
        "a photo of an office", "a photo of a car interior", "a photo of an outdoor street",
        "a photo of an outdoor nature scene", "a photo of a plain studio background",
        "a photo of a laundry room", "a photo of a closet", "a photo of a garage",
        "a photo of a beauty salon", "a photo of a pharmacy", "a photo of a hotel room",
        "a photo of a kitchen counter", "a photo of products on a shelf", "a photo of a table top",
        "a photo of a bathroom counter",
    ],
    "shot_size": ["an extreme close-up photo", "a close-up photo", "a medium shot photo", "a wide shot photo", "an overhead flat-lay photo"],
    "action": [
        "a photo of a person holding a product", "a photo of a person showing a product to the camera",
        "a photo of a person applying makeup", "a photo of a person applying skincare", "a photo of a person cleaning a surface",
        "a photo of a person cooking food", "a photo of a person unboxing a package", "a photo of a person talking to the camera",
        "a photo of a person walking", "a photo of a person restocking a shelf", "a photo of a person pouring a liquid",
        "a photo of a person folding clothes", "a photo of a person trying on clothes", "a photo of a person using a phone",
        "a photo of a person opening a jar", "a photo of a person spraying a bottle", "a photo of a person brushing hair",
        "a photo of a person eating food", "a photo of a person exercising", "a photo of a person assembling furniture",
        "a photo of a person packing an order", "a photo of a person writing", "a photo of a person showing their nails",
        "a photo of a person showing their outfit", "a close-up photo of a product with no person",
        "a screenshot of an app", "a text-only graphic", "a before-and-after comparison photo",
        "a photo of products on a shelf", "a photo of an empty room",
    ],
    "product": [
        "a photo of a skincare bottle", "a photo of a cosmetic jar", "a photo of a perfume bottle",
        "a photo of a makeup palette", "a photo of a piece of clothing", "a photo of a pair of shoes",
        "a photo of a handbag", "a photo of a piece of jewelry", "a photo of a food package",
        "a photo of a household cleaner", "a photo of a kitchen gadget", "a photo of a piece of furniture",
        "a photo of a toy", "a photo of a phone", "a photo of a laptop", "a photo of a book",
        "a photo of a candle", "a photo of a plant", "a photo of a hair tool",
        "a photo of a supplement bottle", "a photo of a coffee cup", "a photo of a water bottle",
        "a photo with no product visible", "a photo of something else",
    ],
    "color": ["a photo of a white object", "a photo of a black object", "a photo of a red object", "a photo of a pink object",
              "a photo of a blue object", "a photo of a green object", "a photo of a yellow object", "a photo of an orange object",
              "a photo of a brown object", "a photo of a gold object", "a photo of a silver object", "a photo of a clear object"],
}

COCO = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

_clip = None
_text = None
_vision = None
_text_emb = None
_tok = None
_flat = []
_spans = {}
_yolo = None
_ocr = None


def load_models(clip_threads=8, ocr_threads=4):
    global _clip, _text, _vision, _text_emb, _tok, _flat, _spans, _yolo, _ocr
    if _clip is not None:
        return
    for path in (CLIP_TEXT, CLIP_VISION, CLIP_TOKENIZER, YOLO_MODEL):
        if not os.path.exists(path):
            sys.exit("missing %s -- run: python fetch_models.py" % path)
    t0 = time.time()
    _tok = Tokenizer.from_file(CLIP_TOKENIZER)
    for name, labels in GROUPS.items():
        _spans[name] = (len(_flat), len(_flat) + len(labels))
        _flat += labels
    so = ort.SessionOptions()
    so.intra_op_num_threads = clip_threads
    so.inter_op_num_threads = 1
    _text = ort.InferenceSession(CLIP_TEXT, sess_options=so, providers=["CPUExecutionProvider"])
    _vision = ort.InferenceSession(CLIP_VISION, sess_options=so, providers=["CPUExecutionProvider"])
    ids = np.zeros((len(_flat), 77), dtype=np.int64)
    for i, prompt in enumerate(_flat):
        enc = _tok.encode(prompt)
        ids[i, :min(77, len(enc.ids))] = enc.ids[:77]
    emb = _text.run(None, {"input_ids": ids})[0].astype(np.float32)
    emb /= np.maximum(1e-6, np.linalg.norm(emb, axis=-1, keepdims=True))
    _text_emb = emb
    _clip = _vision
    print("clip ready %.1fs" % (time.time() - t0), flush=True)

    from rapidocr_onnxruntime import RapidOCR
    _ocr = RapidOCR(det_limit_side_len=320, use_cls=False, intra_op_num_threads=ocr_threads)
    print("ocr ready", flush=True)

    so = ort.SessionOptions()
    so.intra_op_num_threads = ocr_threads
    so.inter_op_num_threads = 1
    _yolo = ort.InferenceSession(YOLO_MODEL, sess_options=so, providers=["CPUExecutionProvider"])
    print("yolo ready", flush=True)


def clean(text, limit=300):
    if text is None:
        return None
    s = re.sub(r"\s+", " ", str(text)).strip()
    return s[:limit] if s else None


CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def clip_pixels(images):
    batch = np.empty((len(images), 3, 224, 224), dtype=np.float32)
    for i, img in enumerate(images):
        img = img.convert("RGB")
        w, h = img.size
        scale = 224.0 / min(w, h)
        nw, nh = max(224, int(round(w * scale))), max(224, int(round(h * scale)))
        img = img.resize((nw, nh), Image.BICUBIC)
        left, top = (nw - 224) // 2, (nh - 224) // 2
        img = img.crop((left, top, left + 224, top + 224))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - CLIP_MEAN) / CLIP_STD
        batch[i] = arr.transpose(2, 0, 1)
    return batch


def clip_attributes(images):
    emb = _vision.run(None, {"pixel_values": clip_pixels(images)})[0].astype(np.float32)
    emb /= np.maximum(1e-6, np.linalg.norm(emb, axis=-1, keepdims=True))
    logits = (emb @ _text_emb.T) * 100.0
    out = []
    for i in range(len(images)):
        row = {}
        for name, (a, b) in _spans.items():
            part = logits[i, a:b].astype(np.float64)
            p = np.exp(part - part.max())
            p /= p.sum()
            order = np.argsort(p)[::-1]
            top = int(order[0])
            second = float(p[order[1]]) if len(order) > 1 else 0.0
            row[name] = {
                "label": GROUPS[name][top].replace("a photo of ", "").replace("a photo ", ""),
                "p": round(float(p[top]), 3),
                "margin": round(float(p[top]) - second, 3),
            }
        out.append(row)
    return out


def run_ocr(img):
    result, _ = _ocr(np.asarray(img)[:, :, ::-1])
    if not result:
        return None, 0
    seen = []
    boxes = 0
    for row in result:
        try:
            text, score = row[1], float(row[2])
        except Exception:
            continue
        if score < 0.55:
            continue
        boxes += 1
        t = clean(text, 120)
        if t and t.lower() not in {s.lower() for s in seen}:
            seen.append(t)
    return (clean(" ".join(seen), 300) if seen else None), boxes


def letterbox(img, size=640):
    w, h = img.size
    scale = min(size / w, size / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), ((size - nw) // 2, (size - nh) // 2))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    return arr.transpose(2, 0, 1)[None], scale, (size - nw) // 2, (size - nh) // 2


def nms(boxes, scores, iou_thr=0.45):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        if not rest.size:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(1e-6, area_i + area_r - inter)
        order = rest[iou <= iou_thr]
    return keep


def yolo(img, conf=0.4):
    arr, scale, dx, dy = letterbox(img)
    out = _yolo.run(None, {_yolo.get_inputs()[0].name: arr})[0]
    pred = out[0].T
    scores = pred[:, 4:]
    cls = scores.argmax(1)
    best = scores.max(1)
    sel = best > conf
    pred, cls, best = pred[sel], cls[sel], best[sel]
    if not len(pred):
        return []
    boxes = np.empty((len(pred), 4), dtype=np.float32)
    boxes[:, 0] = (pred[:, 0] - pred[:, 2] / 2 - dx) / scale
    boxes[:, 1] = (pred[:, 1] - pred[:, 2] / 2 - dy) / scale
    boxes[:, 2] = (pred[:, 0] + pred[:, 2] / 2 - dx) / scale
    boxes[:, 3] = (pred[:, 1] + pred[:, 3] / 2 - dy) / scale
    boxes[:, 0::2] = boxes[:, 0::2].clip(0, img.width)
    boxes[:, 1::2] = boxes[:, 1::2].clip(0, img.height)
    keep = nms(boxes, best)
    dets = []
    for i in keep:
        label = COCO[int(cls[i])] if int(cls[i]) < len(COCO) else "object"
        dets.append({"label": label, "score": round(float(best[i]), 3),
                     "box": [round(float(v), 1) for v in boxes[i]]})
    dets.sort(key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]), reverse=True)
    return dets[:6]


def shot_size_from(dets, img, clip):
    person = next((d for d in dets if d["label"] == "person"), None)
    d = person or (dets[0] if dets else None)
    if d:
        x1, y1, x2, y2 = d["box"]
        cover = max((y2 - y1) / max(1, img.height), (x2 - x1) / max(1, img.width) * 0.75)
        if cover >= 0.85:
            return "extreme-close-up"
        if cover >= 0.6:
            return "close-up"
        if cover >= 0.3:
            return "medium"
        return "wide"
    c = clip.get("shot_size") or {}
    if c.get("p", 0) >= 0.35 and c.get("margin", 0) >= 0.06:
        return c["label"].replace(" photo", "").replace("an ", "").replace("a ", "").replace(" ", "-")
    return None


def lighting_of(img):
    small = img.convert("RGB").resize((32, 32))
    arr = np.asarray(small, dtype=np.float32)
    lum = float(arr.mean())
    r, b = float(arr[:, :, 0].mean()), float(arr[:, :, 2].mean())
    tone = "bright" if lum >= 155 else ("dim" if lum <= 75 else "evenly lit")
    temp = "warm" if r - b > 12 else ("cool" if b - r > 12 else "neutral")
    return "%s %s light" % (tone, temp)


def dominant_colour(img):
    w, h = img.size
    crop = img.convert("RGB").crop((int(w * 0.25), int(h * 0.25), int(w * 0.75), int(h * 0.75))).resize((24, 24))
    arr = np.asarray(crop, dtype=np.float32) / 255.0
    r, g, b = [float(arr[..., i].mean()) for i in range(3)]
    hue, sat, val = colorsys.rgb_to_hsv(r, g, b)
    deg = hue * 360.0
    if val < 0.18:
        return "black"
    if sat < 0.10:
        if val > 0.80:
            return "white"
        return "light grey" if val > 0.50 else "dark grey"
    if 15 <= deg < 45 and val < 0.58:
        return "brown"
    if 15 <= deg < 45 and sat > 0.45 and val > 0.65:
        return "orange"
    if 40 <= deg < 65 and sat > 0.35 and val > 0.55:
        return "gold"
    if deg < 15 or deg >= 345:
        return "red"
    if deg < 40:
        return "orange"
    if deg < 65:
        return "yellow"
    if deg < 170:
        return "green"
    if deg < 200:
        return "teal"
    if deg < 260:
        return "blue"
    if deg < 290:
        return "purple"
    return "pink"


def setting_phrase(label):
    if not label:
        return None
    if label == "products on a shelf":
        label = "a shelf of products"
    if label.startswith("products on") or label in ("a table top", "a bathroom counter",
                                                    "a kitchen counter", "a plain studio background"):
        return "on " + label
    return "in " + label


def setting_of(clip):
    c = clip.get("setting") or {}
    if c.get("p", 0) >= 0.30 and c.get("margin", 0) >= 0.03:
        return c["label"]
    return None


def product_of(dets, clip, colour, stable, single):
    objs = [d for d in dets if d["label"] != "person" and d["label"] not in
            ("bed", "couch", "chair", "dining table", "toilet", "sink", "refrigerator",
             "oven", "microwave", "bench", "potted plant", "vase", "clock", "tv")]
    if single:
        objs = [d for d in objs if d["score"] >= 0.55]
    else:
        objs = [d for d in objs if stable.get(d["label"], 0) >= 2]
    if objs:
        best = max(objs, key=lambda d: d["score"])
        prefix = (colour + " ") if colour and colour not in ("light grey", "dark grey") else ""
        return True, prefix + best["label"]
    c = clip.get("product") or {}
    label = (c.get("label") or "").strip()
    if label in ("a piece of furniture", "something else", "no product visible", ""):
        label = ""
    if label and c.get("p", 0) >= 0.55 and c.get("margin", 0) >= 0.20:
        return True, label
    if (c.get("label") == "no product visible") and c.get("p", 0) >= 0.5:
        return False, None
    return None, None


def action_of(dets, clip, ocr_boxes, photo_mode):
    c = clip.get("action") or {}
    if c.get("p", 0) >= 0.38 and c.get("margin", 0) >= 0.04:
        return c["label"]
    if photo_mode:
        return None
    person = any(d["label"] == "person" for d in dets)
    objects = [d for d in dets if d["label"] != "person"]
    if person and objects:
        return "a person holding an object"
    if person:
        return "a person in frame"
    if ocr_boxes >= 3:
        return "text on screen"
    if objects:
        return "a product on a surface"
    return None


def compose(size, setting, subject, action, product, text, light, colour):
    head = (size.replace("-", " ") + " shot") if size else "Frame"
    phrase = setting_phrase(setting)
    if phrase:
        head += " " + phrase
    if not size and not phrase:
        head = "Frame, mostly " + (colour or "unclear")
    bits = [head]
    if subject:
        bits.append("showing " + subject)
    if action:
        bits.append(action)
    if product:
        bits.append(product + " visible")
    if text:
        bits.append('on-screen text "' + text + '"')
    if light:
        bits.append(light)
    s = ". ".join(b.strip().rstrip(".") for b in bits if b) + "."
    return clean(s, 420)


PALETTE = ["#00e5ff", "#ff4d8d", "#ffe14d", "#7dff6b", "#ff9d33", "#b48dff", "#4dffd2", "#ff6b6b"]


def annotate(img, dets, ocr_text, chips, path, max_width=960):
    scale = min(1.0, max_width / float(img.width))
    if scale < 1.0:
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
        f = scale
    else:
        f = 1.0
    draw = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.truetype("arial.ttf", max(11, int(13 * f)))
        big = ImageFont.truetype("arial.ttf", max(13, int(16 * f)))
    except Exception:
        font = big = ImageFont.load_default()
    for i, d in enumerate(dets):
        col = PALETTE[i % len(PALETTE)]
        x1, y1, x2, y2 = [v * f for v in d["box"]]
        draw.rectangle([x1, y1, x2, y2], outline=col, width=max(2, int(3 * f)))
        label = "%s %.2f" % (d["label"], d["score"])
        tb = draw.textbbox((0, 0), label, font=font)
        draw.rectangle([x1, max(0, y1 - (tb[3] - tb[1]) - 6 * f), x1 + (tb[2] - tb[0]) + 8 * f, max(1, y1)],
                       fill=col)
        draw.text((x1 + 4 * f, max(0, y1 - (tb[3] - tb[1]) - 4 * f)), label, fill="#000", font=font)
    y = 6 * f
    for chip in chips:
        tb = draw.textbbox((0, 0), chip, font=big)
        w, h = tb[2] - tb[0], tb[3] - tb[1]
        draw.rectangle([6 * f, y, 6 * f + w + 14 * f, y + h + 10 * f], fill=(0, 0, 0, 175))
        draw.text((13 * f, y + 4 * f), chip, fill="#ffffff", font=big)
        y += h + 16 * f
    if ocr_text:
        tb = draw.textbbox((0, 0), ocr_text, font=font)
        w, h = tb[2] - tb[0], tb[3] - tb[1]
        draw.rectangle([6 * f, img.height - h - 18 * f, 6 * f + w + 14 * f, img.height - 4 * f],
                       fill=(0, 0, 0, 175))
        draw.text((13 * f, img.height - h - 14 * f), ocr_text, fill="#ffe14d", font=font)
    img.save(path, quality=90)


def sample_frames(path, fps_wanted, cap, workdir):
    import cv2
    cap_video = cv2.VideoCapture(path)
    if not cap_video.isOpened():
        raise RuntimeError("cannot open " + path)
    fps = cap_video.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap_video.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / fps if fps else 0
    step = max(1, int(round(fps / fps_wanted)))
    wanted = list(range(0, total, step))[:cap]
    frames = []
    for n, idx in enumerate(wanted):
        cap_video.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap_video.read()
        if not ok:
            continue
        out = os.path.join(workdir, "frame_%03d.jpg" % n)
        cv2.imwrite(out, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        frames.append({"index": n, "frame": idx, "t": round(idx / fps, 2), "path": out})
    cap_video.release()
    return frames, round(duration, 2), total


VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".gif")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def load_inputs(path, fps_wanted, cap, workdir):
    ext = os.path.splitext(path)[1].lower()
    if ext in IMAGE_EXT:
        return [{"index": 0, "frame": 0, "t": 0.0, "path": path}], 0.0, 1
    if ext in VIDEO_EXT:
        return sample_frames(path, fps_wanted, cap, workdir)
    raise RuntimeError("expected a video file or an image")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="CLIP + YOLO11n + RapidOCR frame understanding")
    ap.add_argument("input", help="video (mp4/mov/...) or image")
    ap.add_argument("--out", default="out", help="output directory")
    ap.add_argument("--fps", type=float, default=1.0, help="frames per second to sample")
    ap.add_argument("--frames", type=int, default=8, help="max sampled frames")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ocr-frames", type=int, default=3, help="how many frames get an OCR read")
    ap.add_argument("--clip-threads", type=int, default=8)
    ap.add_argument("--ocr-threads", type=int, default=4)
    ap.add_argument("--annotate", action="store_true", default=True)
    ap.add_argument("--no-annotate", dest="annotate", action="store_false")
    ap.add_argument("--photo-mode", action="store_true", help="input is a still, not a video")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    frame_dir = os.path.join(args.out, "frames")
    os.makedirs(frame_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out, "raw"), exist_ok=True)

    load_models(args.clip_threads, args.ocr_threads)
    t0 = time.time()
    frames, duration, total = load_inputs(args.input, args.fps, args.frames,
                                          os.path.join(args.out, "raw"))
    if not frames:
        sys.exit("no frames decoded")
    photo_mode = args.photo_mode or duration == 0
    print("sampled %d frames / %s (%.1fs, %d total)" % (len(frames), os.path.basename(args.input),
                                                        duration, total), flush=True)

    raw = []
    for start in range(0, len(frames), args.batch):
        chunk = frames[start:start + args.batch]
        images = [Image.open(f["path"]).convert("RGB") for f in chunk]
        attrs = clip_attributes(images)
        for frame, img, clip in zip(chunk, images, attrs):
            dets = yolo(img)
            if len(raw) < args.ocr_frames:
                ocr_text, ocr_boxes = run_ocr(img)
            else:
                ocr_text, ocr_boxes = None, 0
            raw.append({
                "frame": frame["index"],
                "frame_index": frame["frame"],
                "t_s": frame["t"],
                "clip": clip,
                "dets": dets,
                "ocr_text": ocr_text,
                "ocr_boxes": ocr_boxes,
                "colour": dominant_colour(img),
                "light": lighting_of(img),
                "size": shot_size_from(dets, img, clip),
                "src": frame["path"],
                "_img": img,
            })

    stable = Counter()
    for r in raw:
        for d in r["dets"]:
            if d["label"] != "person" and d["label"] not in ("bed", "couch", "chair", "dining table",
                                                              "toilet", "sink", "refrigerator", "oven",
                                                              "microwave", "bench", "potted plant",
                                                              "vase", "clock", "tv"):
                stable[d["label"]] += 1
    single = len(raw) == 1

    scenes = []
    for r in raw:
        dets = r["dets"]
        setting = setting_of(r["clip"])
        pv, pd = product_of(dets, r["clip"], r["colour"], stable, single)
        action = action_of(dets, r["clip"], r["ocr_boxes"], photo_mode)
        persons = [d["label"] for d in dets if d["label"] == "person"]
        objects = [d["label"] for d in dets if d["label"] != "person" and d["label"] not in
                   ("bed", "couch", "chair", "dining table", "toilet", "sink", "refrigerator",
                    "oven", "microwave", "bench", "potted plant", "vase", "clock", "tv")]
        if not single:
            objects = [l for l in objects if stable.get(l, 0) >= 2]
        subject = ", ".join(dict.fromkeys(persons + objects)) or pd
        desc = compose(r["size"], setting, subject, action, pd, r["ocr_text"], r["light"], r["colour"])

        shot = {
            "frame": r["frame"],
            "frame_index": r["frame_index"],
            "t_s": r["t_s"],
            "description": desc,
            "shot_size": r["size"],
            "setting": setting,
            "subject": subject,
            "product_visible": pv,
            "product_description": pd,
            "action": action,
            "on_screen_text": r["ocr_text"],
            "lighting": r["light"],
            "dominant_colour": r["colour"],
            "detections": dets,
            "clip": {k: v for k, v in r["clip"].items()},
        }

        if args.annotate:
            chips = []
            top = r["clip"]["setting"]
            chips.append("setting: %s (%.2f)" % (top["label"], top["p"]))
            act = r["clip"]["action"]
            chips.append("action:  %s (%.2f)" % (act["label"], act["p"]))
            ss = r["clip"]["shot_size"]
            chips.append("shot:    %s (%.2f)" % (ss["label"], ss["p"]))
            if r["size"]:
                chips.append("measured shot size: " + r["size"])
            name = "shot_%03d_%s.jpg" % (r["frame"], str(r["t_s"]).replace(".", "p"))
            out_path = os.path.join(frame_dir, name)
            annotate(r["_img"], dets, r["ocr_text"], chips, out_path)
            shot["annotated"] = os.path.relpath(out_path, args.out).replace("\\", "/")
        r["_img"].close()
        scenes.append(shot)

    described = sum(1 for s in scenes if s["description"])
    summary = ("%d photo-mode still." % len(scenes) if photo_mode else
                "%d sampled frames over %.1fs. Opening frame: %s"
                % (len(scenes), duration, scenes[0]["description"].rstrip(".")))

    doc = {
        "model": MODEL,
        "engine": ENGINE,
        "input": os.path.abspath(args.input),
        "duration_s": duration,
        "frames_total": total,
        "frames_sampled": len(scenes),
        "described": described,
        "summary": summary,
        "elapsed_s": round(time.time() - t0, 1),
        "provenance": {
            "setting_action_colour": "CLIP ViT-B/32 zero-shot, softmax over a fixed prompt set",
            "objects": "YOLO11n ONNX boxes, COCO-80, an object is only named when it appears in at least two sampled frames",
            "text": "RapidOCR read of burned-in text",
            "shot_size": "measured from the detector box coverage, CLIP only as fallback",
            "ignored": ["captions", "handle", "hashtags", "audio", "engagement"],
        },
        "scenes": scenes,
    }
    out_path = os.path.join(args.out, "report.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=2)
    for s in scenes:
        print("[%6.1fs] %s" % (s["t_s"], s["description"]))
    print("report -> %s  (%.1fs)" % (out_path, doc["elapsed_s"]))


if __name__ == "__main__":
    main()
