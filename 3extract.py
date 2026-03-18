import os
import json
from tqdm import tqdm
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

DATA_DIR      = "data"
CAPTIONS_FILE = os.path.join(DATA_DIR, "captions.json")
CLAIMS_FILE   = os.path.join(DATA_DIR, "claims.json")

llm = OllamaLLM(model="mistral", temperature=0)

prompt = ChatPromptTemplate.from_template("""
Extract all attribute claims from this product description.
Return ONLY valid JSON, no explanation, no markdown, no backticks.

Format:
{{
  "claims": [
    {{"attribute_type": "color", "claim_text": "the sofa is dark red"}},
    {{"attribute_type": "material", "claim_text": "made of genuine leather"}},
    {{"attribute_type": "component", "claim_text": "has four wooden legs"}},
    {{"attribute_type": "style", "claim_text": "modern minimalist design"}}
  ]
}}

Allowed attribute_type values: color, material, component, style

Product description:
{caption}

JSON:
""")

parser = JsonOutputParser()
chain  = prompt | llm | parser

def extract_claims(caption: str) -> list:
    try:
        result = chain.invoke({"caption": caption})
        claims = result.get("claims", [])
        valid  = [
            c for c in claims
            if isinstance(c, dict)
            and c.get("attribute_type") in ["color", "material", "component", "style"]
            and c.get("claim_text")
        ]
        return valid
    except Exception as e:
        print(f"  Extraction error: {e}")
        return []

if __name__ == "__main__":
    with open(CAPTIONS_FILE) as f:
        captions = json.load(f)

    print(f"Extracting claims from {len(captions)} captions...")

    all_claims = {}
    failed     = []

    for item_id, data in tqdm(captions.items(), desc="Extracting"):
        claims = extract_claims(data["caption"])

        if not claims:
            failed.append(item_id)

        all_claims[item_id] = {
            "item_id":   item_id,
            "category":  data["category"],
            "caption":   data["caption"],
            "gt_color":  data["gt_color"],
            "gt_style":  data["gt_style"],
            "claims":    claims
        }

    with open(CLAIMS_FILE, "w") as f:
        json.dump(all_claims, f, indent=2)

    total_claims = sum(len(v["claims"]) for v in all_claims.values())

    print(f"\n── Extraction Summary ──")
    print(f"  Products processed: {len(all_claims)}")
    print(f"  Total claims extracted: {total_claims}")
    print(f"  Avg claims per product: {total_claims/len(all_claims):.1f}")
    print(f"  Failed extractions: {len(failed)}")
    print(f"  Claims saved to {CLAIMS_FILE}")