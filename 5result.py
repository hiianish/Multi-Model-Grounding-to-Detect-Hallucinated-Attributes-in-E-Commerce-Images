import json
import pandas as pd
from collections import defaultdict

DATA_DIR     = "data"
RESULTS_FILE = f"{DATA_DIR}/results.json"

with open(RESULTS_FILE, encoding="utf-8") as f:
    data = json.load(f)

rows = []
for item in data.values():
    for claim in item["labeled_claims"]:
        rows.append({
            "item_id":        item["item_id"],
            "category":       item["category"],
            "attribute_type": claim["attribute_type"],
            "claim_text":     claim["claim_text"],
            "score":          claim["score"],
            "label":          claim["label"]
        })

df = pd.DataFrame(rows)

total        = len(df)
verified     = len(df[df["label"] == "verified"])
hallucinated = len(df[df["label"] == "hallucinated"])
uncertain    = len(df[df["label"] == "uncertain"])

print("=" * 50)
print("OVERALL RESULTS")
print("=" * 50)
print(f"Total claims:    {total}")
print(f"Verified:        {verified} ({verified/total*100:.1f}%)")
print(f"Hallucinated:    {hallucinated} ({hallucinated/total*100:.1f}%)")
print(f"Uncertain:       {uncertain} ({uncertain/total*100:.1f}%)")

print()
print("=" * 50)
print("HALLUCINATION RATE BY ATTRIBUTE TYPE")
print("=" * 50)
for atype in ["color", "material", "component", "style"]:
    subset = df[df["attribute_type"] == atype]
    if len(subset) == 0:
        continue
    h_rate = len(subset[subset["label"] == "hallucinated"]) / len(subset) * 100
    v_rate = len(subset[subset["label"] == "verified"])     / len(subset) * 100
    u_rate = len(subset[subset["label"] == "uncertain"])    / len(subset) * 100
    print(f"{atype:<12} | verified: {v_rate:5.1f}%  hallucinated: {h_rate:5.1f}%  uncertain: {u_rate:5.1f}%  (n={len(subset)})")

print()
print("=" * 50)
print("HALLUCINATION RATE BY CATEGORY")
print("=" * 50)
for cat in ["CHAIR", "LAMP", "SOFA", "TABLE"]:
    subset = df[df["category"] == cat]
    if len(subset) == 0:
        continue
    h_rate = len(subset[subset["label"] == "hallucinated"]) / len(subset) * 100
    v_rate = len(subset[subset["label"] == "verified"])     / len(subset) * 100
    print(f"{cat:<8} | verified: {v_rate:5.1f}%  hallucinated: {h_rate:5.1f}%  (n={len(subset)})")

print()
print("=" * 50)
print("HALLUCINATION RATE BY CATEGORY + ATTRIBUTE TYPE")
print("=" * 50)
for cat in ["CHAIR", "LAMP", "SOFA", "TABLE"]:
    print(f"\n{cat}:")
    for atype in ["color", "material", "component", "style"]:
        subset = df[(df["category"] == cat) & (df["attribute_type"] == atype)]
        if len(subset) == 0:
            continue
        h_rate = len(subset[subset["label"] == "hallucinated"]) / len(subset) * 100
        print(f"  {atype:<12} hallucination rate: {h_rate:.1f}%  (n={len(subset)})")

print()
print("=" * 50)
print("MOST HALLUCINATED CLAIMS (top 10)")
print("=" * 50)
hall_df = df[df["label"] == "hallucinated"].sort_values("score")
for _, row in hall_df.head(10).iterrows():
    print(f"[{row['category']}][{row['attribute_type']}] {row['claim_text'][:60]}  score={row['score']}")