import os
import json
import torch
import open_clip
from PIL import Image
from transformers import pipeline
from ultralytics import YOLO
from tqdm import tqdm

DATA_DIR    = "data"
CLAIMS_FILE = os.path.join(DATA_DIR, "claims.json")
RESULTS_FILE = os.path.join(DATA_DIR, "results.json")
IMAGE_DIR   = "images"

print("Loading CLIP...")
clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="openai"
)
clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")
clip_model.eval()

print("Loading NLI...")
nli = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli",
    device=-1
)

print("Loading YOLO...")
yolo = YOLO("yolov8n.pt")

print("All models loaded.\n")

def clip_score(image: Image.Image, claim_text: str) -> float:
    img_tensor  = clip_preprocess(image).unsqueeze(0)
    text_tensor = clip_tokenizer([claim_text])
    with torch.no_grad():
        img_feat  = clip_model.encode_image(img_tensor)
        text_feat = clip_model.encode_text(text_tensor)
        img_feat  /= img_feat.norm(dim=-1, keepdim=True)
        text_feat /= text_feat.norm(dim=-1, keepdim=True)
        score = (img_feat @ text_feat.T).item()
    return (score + 1) / 2

def nli_score(claim_text: str, gt_attribute: str) -> float:
    if not gt_attribute:
        return 0.5
    try:
        result = nli(claim_text, candidate_labels=[gt_attribute, "other"])
        idx    = result["labels"].index(gt_attribute)
        return result["scores"][idx]
    except Exception:
        return 0.5

def yolo_score(image: Image.Image, claim_text: str) -> float:
    try:
        results      = yolo(image, verbose=False)
        detected     = [
            results[0].names[int(box.cls)]
            for box in results[0].boxes
        ]
        claim_words  = set(claim_text.lower().split())
        detected_set = set(" ".join(detected).lower().split())
        overlap      = claim_words & detected_set
        return 1.0 if overlap else 0.2
    except Exception:
        return 0.5

def fuse_and_label(claim: dict, image: Image.Image,
                   gt_color: str, gt_style: str) -> dict:
    atype = claim["attribute_type"]
    text  = claim["claim_text"]

    if atype == "color":
        score = clip_score(image, text)

    elif atype == "material":
        score = nli_score(text, gt_style)

    elif atype == "component":
        score = yolo_score(image, text)

    elif atype == "style":
        score = 0.6 * clip_score(image, text) + \
                0.4 * nli_score(text, gt_style)
    else:
        score = 0.5

    if score >= 0.60:
        label = "verified"
    elif score <= 0.35:
        label = "hallucinated"
    else:
        label = "uncertain"

    return {
        "attribute_type": atype,
        "claim_text":     text,
        "score":          round(score, 3),
        "label":          label
    }

if __name__ == "__main__":
    with open(CLAIMS_FILE) as f:
        all_claims = json.load(f)

    results = {}

    for item_id, data in tqdm(all_claims.items(), desc="Verifying"):
        try:
            image_path = os.path.join(IMAGE_DIR, f"{item_id}.jpg")
            image      = Image.open(image_path).convert("RGB")

            labeled = [
                fuse_and_label(
                    claim, image,
                    data["gt_color"],
                    data["gt_style"]
                )
                for claim in data["claims"]
            ]

            results[item_id] = {
                "item_id":        item_id,
                "category":       data["category"],
                "caption":        data["caption"],
                "gt_color":       data["gt_color"],
                "gt_style":       data["gt_style"],
                "labeled_claims": labeled
            }

        except Exception as e:
            print(f"Failed {item_id}: {e}")
            continue

    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)

    total   = sum(len(v["labeled_claims"]) for v in results.values())
    verified    = sum(
        1 for v in results.values()
        for c in v["labeled_claims"] if c["label"] == "verified"
    )
    hallucinated = sum(
        1 for v in results.values()
        for c in v["labeled_claims"] if c["label"] == "hallucinated"
    )
    uncertain = sum(
        1 for v in results.values()
        for c in v["labeled_claims"] if c["label"] == "uncertain"
    )

    print(f"\n── Verification Summary ──")
    print(f"  Total claims labeled: {total}")
    print(f"  Verified:     {verified} ({verified/total*100:.1f}%)")
    print(f"  Hallucinated: {hallucinated} ({hallucinated/total*100:.1f}%)")
    print(f"  Uncertain:    {uncertain} ({uncertain/total*100:.1f}%)")
    print(f"  Results saved to {RESULTS_FILE}")