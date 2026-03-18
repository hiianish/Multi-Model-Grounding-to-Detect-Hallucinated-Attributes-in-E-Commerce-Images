import json
import pandas as pd
import matplotlib.pyplot as plt
import os


RESULTS_FILE = "data/results.json"
OUTPUT_DIR = "plots"

os.makedirs(OUTPUT_DIR, exist_ok=True)


with open(RESULTS_FILE) as f:
    data = json.load(f)

rows = []

for item in data.values():
    for claim in item["labeled_claims"]:
        rows.append({
            "item_id": item["item_id"],
            "category": item["category"],
            "attribute_type": claim["attribute_type"],
            "label": claim["label"]
        })

df = pd.DataFrame(rows)

print("Total claims:", len(df))


label_counts = df["label"].value_counts()

plt.figure(figsize=(6,4))
label_counts.plot(kind="bar")
plt.title("Distribution of Claim Verification Labels")
plt.xlabel("Label")
plt.ylabel("Number of Claims")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(f"{OUTPUT_DIR}/label_distribution.png", dpi=300)
plt.close()



attribute_rates = (
    df.groupby("attribute_type")["label"]
    .apply(lambda x: (x == "hallucinated").mean() * 100)
)

plt.figure(figsize=(6,4))
attribute_rates.plot(kind="bar")
plt.title("Hallucination Rate by Attribute Type")
plt.xlabel("Attribute Type")
plt.ylabel("Hallucination Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(f"{OUTPUT_DIR}/attribute_hallucination.png", dpi=300)
plt.close()


category_rates = (
    df.groupby("category")["label"]
    .apply(lambda x: (x == "hallucinated").mean() * 100)
)

plt.figure(figsize=(6,4))
category_rates.plot(kind="bar")
plt.title("Hallucination Rate by Product Category")
plt.xlabel("Category")
plt.ylabel("Hallucination Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(f"{OUTPUT_DIR}/category_hallucination.png", dpi=300)
plt.close()


total = len(df)
verified = len(df[df["label"] == "verified"])
hallucinated = len(df[df["label"] == "hallucinated"])
uncertain = len(df[df["label"] == "uncertain"])

print("\n===== SUMMARY =====")
print("Total Claims:", total)
print("Verified:", verified, f"({verified/total*100:.1f}%)")
print("Hallucinated:", hallucinated, f"({hallucinated/total*100:.1f}%)")
print("Uncertain:", uncertain, f"({uncertain/total*100:.1f}%)")

print("\nGraphs saved in:", OUTPUT_DIR)
print(" - label_distribution.png")
print(" - attribute_hallucination.png")
print(" - category_hallucination.png")