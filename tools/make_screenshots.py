"""Build the README screenshots from a completed social-media run."""
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSETS = os.path.join(ROOT, "assets")


def cut(line, n=96):
    return line if len(line) <= n else line[: n - 1] + "…"


LOG = [
    "$ python vision_pass.py reel.mp4 --out out --frames 8 --fps 0.4",
    "clip ready 2.7s",
    "ocr ready",
    "yolo ready",
    "sampled 8 frames / reel.mp4 (22.0s, 659 total)",
    cut("[   0.0s] overhead flat lay shot. dim neutral light."),
    cut('[   2.5s] wide shot. showing person. a person holding an object. on-screen text "99 95 93 '
        'ScrambleupurnameSI\'lltryto Top5USEFULkitchenfindsfor asmrguestbathroomrestock for '
        'guessit AmazonPrimeDay mytiktokbesties @scout2015 @husfinds @kami.larae 160K views…'),
    cut('[   5.0s] wide shot. showing person, cup. a person holding an object. cup visible. on-screen '
        'text "95 87 84 10 AMAZON Kitchen Gadgets Top5USEFULkitchenfindsfor greenrestock '
        'IfyouhaveaKitchenAidmixer,you AmazonPrimeDay need these. @husfinds @restockkasmr '
        '@smartsfinds_hub 595K views…'),
    cut("[   7.5s] wide shot. showing person, cup. a person holding an object. cup visible. dim neutral light."),
    cut("[  10.0s] wide shot. showing person. a person holding an object. evenly lit neutral light."),
    cut("[  12.5s] wide shot. showing person. a person in frame. dim neutral light."),
    cut('[  15.0s] wide shot. showing person. a screenshot of an app. dim neutral light.'),
    cut('[  17.5s] overhead flat lay shot on a plain studio background. a screenshot of an app. dim neutral light.'),
    "report -> out/report.json  (25.0s)",
]

REPORT_SNIPPET = """{
  "model": "openai/clip-vit-base-patch32 + yolo11n + rapidocr",
  "engine": "clip-vit-b32+yolo11n+rapidocr",
  "duration_s": 22.0,
  "frames_sampled": 8,
  "summary": "8 sampled frames over 22.0s. Opening frame: overhead flat lay shot.",
  "scenes": [
    {
      "frame": 1, "t_s": 2.5,
      "description": "wide shot. showing person. a person holding an object.
                       on-screen text \\"99 95 93 Scramble upurname ... @husfinds @kami.larae 160K views\\".",
      "shot_size": "wide",
      "on_screen_text": "99 95 93 Scramble upurname ... @husfinds @kami.larae 160K views",
      "lighting": "evenly lit warm light",
      "detections": [
        {"label": "person", "score": 0.75, "box": [44.0, 642.0, 240.0, 917.0]},
        {"label": "cup",    "score": 0.43, "box": [255.0, 600.0, 380.0, 762.0]}
      ],
      "clip": {
        "setting":  {"label": "a kitchen counter", "p": 0.27, "margin": 0.05},
        "action":   {"label": "a person opening a jar", "p": 0.20},
        "shot_size":{"label": "an overhead flat-lay photo", "p": 0.39}
      }
    }
  ]
}""".split("\n")


def log_image(path):
    font = ImageFont.truetype("consola.ttf", 15)
    pad, lh = 24, 23
    w = 1000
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
    font = ImageFont.truetype("consola.ttf", 15)
    pad, lh = 24, 22
    w = 900
    h = pad * 2 + lh * len(REPORT_SNIPPET)
    img = Image.new("RGB", (w, h), "#0d1117")
    draw = ImageDraw.Draw(img)
    y = pad
    for line in REPORT_SNIPPET:
        color = "#79c0ff" if line.lstrip().startswith(('"', "}", "{")) else "#a5d6ff"
        draw.text((pad, y), line, fill=color, font=font)
        y += lh
    img.save(path, quality=92)


def sheet(src_dirs, out_path, cols=4, tile=(300, 540)):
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
        x = (i % cols) * tile[0] + (tile[0] - t.width) // 2
        y = (i // cols) * tile[1] + (tile[1] - t.height) // 2
        sheet_img.paste(t, (x, y))
    sheet_img.save(out_path, quality=90)


def main():
    os.makedirs(ASSETS, exist_ok=True)
    picks = {
        "reel-detections.jpg": os.path.join(ROOT, "social1", "frames", "shot_002_5p0.jpg"),
        "ad-frame-detections.jpg": os.path.join(ROOT, "social2", "frames", "shot_000_0p0.jpg"),
    }
    for name, src in picks.items():
        Image.open(src).convert("RGB").save(os.path.join(ASSETS, name), quality=92)
    sheet([os.path.join(ROOT, "social1", "frames")], os.path.join(ASSETS, "reel-sweep.jpg"))
    log_image(os.path.join(ASSETS, "terminal-output.jpg"))
    report_image(os.path.join(ASSETS, "report-json.jpg"))
    for f in sorted(os.listdir(ASSETS)):
        print(f, os.path.getsize(os.path.join(ASSETS, f)))


if __name__ == "__main__":
    main()
