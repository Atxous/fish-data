import json
from pathlib import Path
from PIL import Image

PROC = Path("data/processing/deep_vision")
JSON = PROC / "annotations_coco_compressed.json"
IMAGES = PROC / "JPEGImages"

d = json.load(open(JSON))

fixed = 0
missing = 0
cache = {}
for img in d["images"]:
    if img.get("width") and img.get("height"):
        continue
    p = IMAGES / img["file_name"]
    if not p.exists():
        missing += 1
        continue
    try:
        if p.name not in cache:
            with Image.open(p) as im:
                cache[p.name] = im.size
        w, h = cache[p.name]
        img["width"], img["height"] = w, h
        fixed += 1
    except Exception as e:
        missing += 1

json.dump(d, open(JSON, "w"))
print(f"fixed {fixed} images (could not resolve {missing})")
