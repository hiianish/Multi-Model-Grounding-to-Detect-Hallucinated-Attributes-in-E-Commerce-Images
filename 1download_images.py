import os
import json
import gzip
import requests
from PIL import Image
from io import BytesIO
from tqdm import tqdm

TARGET_PER_CATEGORY = 100
CATEGORIES          = ["CHAIR", "LAMP", "SOFA", "TABLE"]
IMAGE_DIR           = "images"
DATA_DIR            = "data"
METADATA_DIR        = os.path.join(DATA_DIR, "listings", "metadata")
METADATA_FILE       = os.path.join(DATA_DIR, "metadata.json")
IMAGE_BASE_URL      = "https://m.media-amazon.com/images/I/"

os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(DATA_DIR,  exist_ok=True)

def get_value(field):
    if not field:
        return None
    if isinstance(field, list) and len(field) > 0:
        first = field[0]
        if isinstance(first, dict):
            return first.get("value", None)
        return first
    return field

def download_image(item_id: str, image_id: str) -> bool:
    local_path = os.path.join(IMAGE_DIR, f"{item_id}.jpg")
    if os.path.exists(local_path):
        return True
    try:
        url      = IMAGE_BASE_URL + image_id + ".jpg"
        response = requests.get(url, timeout=10)
        image    = Image.open(BytesIO(response.content)).convert("RGB")
        image.save(local_path)
        return True
    except Exception:
        return False

def load_abo():
    collected = {cat: [] for cat in CATEGORIES}
    metadata  = {}
    failed    = []

    gz_files = sorted([
        f for f in os.listdir(METADATA_DIR)
        if f.endswith(".json.gz")
    ])

    for gz_file in gz_files:
        gz_path = os.path.join(METADATA_DIR, gz_file)
        print(f"\nReading {gz_file}...")

        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            for line in tqdm(f, desc=gz_file):
                try:
                    item = json.loads(line.strip())

                    product_type = get_value(item.get("product_type"))
                    if not product_type:
                        continue

                    matched = None
                    for cat in CATEGORIES:
                        if cat in str(product_type).upper():
                            matched = cat
                            break
                    if matched is None:
                        continue

                    if len(collected[matched]) >= TARGET_PER_CATEGORY:
                        continue

                    color = get_value(item.get("color"))
                    style = get_value(item.get("style"))
                    if not color or not style:
                        continue

                    image_id = item.get("main_image_id", None)
                    if not image_id:
                        continue

                    item_id = str(item.get("item_id", f"{matched}_{len(collected[matched])}"))

                    success = download_image(item_id, image_id)
                    if not success:
                        failed.append(item_id)
                        continue

                    metadata[item_id] = {
                        "item_id":     item_id,
                        "category":    matched,
                        "image_path":  os.path.join(IMAGE_DIR, f"{item_id}.jpg"),
                        "gt_color":    color,
                        "gt_style":    style,
                    }
                    collected[matched].append(item_id)

                    print(f"  [{matched}] {item_id} | color: {color} | style: {style}")

                    if all(len(v) >= TARGET_PER_CATEGORY for v in collected.values()):
                        return metadata, collected, failed

                except Exception:
                    continue

    return metadata, collected, failed

if __name__ == "__main__":
    metadata, collected, failed = load_abo()

    with open(METADATA_FILE, "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n── Download Summary ──")
    for cat, items in collected.items():
        print(f"  {cat}: {len(items)} products")
    print(f"  Failed: {len(failed)}")
    print(f"  Metadata saved to {METADATA_FILE}")
    print(f"  Images saved to {IMAGE_DIR}/")