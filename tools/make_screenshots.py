"""Build the README screenshots from a completed run."""
import json
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSETS = os.path.join(ROOT, "assets")

LOG = [
    "$ python vision_pass.py demo/people.mp4 --out out --frames 8 --fps 0.5",
    "clip ready 4.4s",
    "ocr ready",
    "yolo ready",
    "sampled 8 frames / people.mp4 (53.9s, 647 total)",
    "[   0.0s] overhead flat lay shot. evenly lit neutral light.",
    "[   2.0s] wide shot. showing person. a person in frame. evenly lit neutral light.",
    "[   4.0s] wide shot. showing person. a person in frame. evenly lit neutral light.",
    "[   6.0s] wide shot. showing person. a person in frame. evenly lit neutral light.",
    "[   8.0s] overhead flat lay shot. evenly lit neutral light.",
    "[  10.0s] overhead flat lay shot. evenly lit neutral light.",
    "[  12.0s] overhead flat lay shot. evenly lit neutral light.",
    "[  14.0s] overhead flat lay shot. evenly lit neutral light.",
    "report -> out/report.json  (4.9s)",
]

REPORT_SNIPPET = """{
  "model": "openai/clip-vit-base-patch32 + yolo11n + rapidocr",
  "engine": "clip-vit-b32+yolo11n+rapidocr",
  "duration_s": 53.9,
  "frames_sampled": 8,
  "summary": "8 sampled frames over 53.9s. Opening frame: overhead flat lay",
  "scenes": [
    {
      "frame": 1, "t_s": 2.0,
      "description": "wide shot. showing person. a person in frame.",
      "shot_size": "wide",
      "on_screen_text": null,
      "lighting": "evenly lit neutral light",
      "detections": [
        {"label": "person", "score": 0.87, "box": [431.2, 108.5, 486.7, 163.9]}
      ],
      "clip": {
        "setting":  {"label": "an outdoor street", "p": 0.23},
        "action":   {"label": "a person walking",  "p": 0.31},
        "shot_size":{"label": "a wide shot photo", "p": 0.56}
      }
    }
  ]
}""".split("\n")


def log_image(path):
    font = ImageFont.truetype("consola.ttf", 17)
    pad, lh = 26, 26
    w = 980
    h = pad * 2 + lh * len(LOG)
    img = Image.new("RGB", (w, h), "#0d1117")
    draw = ImageDraw.Draw(img)
    y = pad
    for line in LOG:
        color = "#7ee787" if line.startswith("report") else (
            "#d2a8ff" if line.startswith("$") else (
                "#8b949e" if line.startswith("[") else "#c9d1d9"))
        draw.text((pad, y), line, fill=color, font=font)
        y += lh
    img.save(path, quality=92)


def report_image(path):
    font = ImageFont.truetype("consola.ttf", 16)
    pad, lh = 24, 23
    w = 860
    h = pad * 2 + lh * len(REPORT_SNIPPET)
    img = Image.new("RGB", (w, h), "#0d1117")
    draw = ImageDraw.Draw(img)
    y = pad
    for line in REPORT_SNIPPET:
        color = "#79c0ff" if line.lstrip().startswith(('"', "}", "{")) else "#a5d6ff"
        draw.text((pad, y), line, fill=color, font=font)
        y += lh
    img.save(path, quality=92)


def sheet(src_dirs, out_path, cols=4, tile=(470, 264)):
    tiles = []
    for d in src_dirs:
        for name in sorted(os.listdir(d)):
            if name.startswith("shot_"):
                tiles.append(Image.open(os.path.join(d, name)).convert("RGB"))
    tiles = tiles[:cols * 2]
    rows = max(1, (len(tiles) + cols - 1) // cols)
    sheet_img = Image.new("RGB", (cols * tile[0], rows * tile[1]), "#111111")
    for i, t in enumerate(tiles):
        t.thumbnail(tile)
        sheet_img.paste(t, ((i % cols) * tile[0], (i // cols) * tile[1]))
    sheet_img.save(out_path, quality=90)


def main():
    os.makedirs(ASSETS, exist_ok=True)
    picks = {
        "annotated-bus.jpg": os.path.join(ROOT, "out3", "frames"),
        "annotated-times-square.jpg": os.path.join(ROOT, "out4", "frames"),
    }
    for name, src in picks.items():
        files = sorted(f for f in os.listdir(src) if f.startswith("shot_"))
        Image.open(os.path.join(src, files[0])).save(os.path.join(ASSETS, name), quality=92)
    sheet([os.path.join(ROOT, "out6", "frames"), os.path.join(ROOT, "out2", "frames")],
          os.path.join(ASSETS, "video-sweep.jpg"))
    log_image(os.path.join(ASSETS, "terminal-output.jpg"))
    report_image(os.path.join(ASSETS, "report-json.jpg"))
    for f in sorted(os.listdir(ASSETS)):
        print(f, os.path.getsize(os.path.join(ASSETS, f)))


if __name__ == "__main__":
    main()
