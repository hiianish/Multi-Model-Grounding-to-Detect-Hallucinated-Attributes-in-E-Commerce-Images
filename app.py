import streamlit as st
import json
import os
from PIL import Image
import numpy as np

st.set_page_config(
    page_title="VLM Hallucination Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

.stApp {
    background: #0d0f14;
    color: #e2e8f0;
}

section[data-testid="stSidebar"] {
    background: #111318;
    border-right: 1px solid #1e2330;
}

h1, h2, h3 {
    font-family: 'IBM Plex Mono', monospace;
    letter-spacing: -0.02em;
}

.metric-card {
    background: #161920;
    border: 1px solid #1e2330;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 12px;
}

.label-verified {
    background: #0d2b1f;
    border: 1px solid #1a5c3a;
    color: #4ade80;
    padding: 3px 10px;
    border-radius: 4px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

.label-hallucinated {
    background: #2b0d0d;
    border: 1px solid #5c1a1a;
    color: #f87171;
    padding: 3px 10px;
    border-radius: 4px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

.label-uncertain {
    background: #2b220d;
    border: 1px solid #5c440a;
    color: #fbbf24;
    padding: 3px 10px;
    border-radius: 4px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

.claim-row {
    background: #161920;
    border: 1px solid #1e2330;
    border-radius: 6px;
    padding: 12px 16px;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.caption-box {
    background: #161920;
    border-left: 3px solid #3b82f6;
    border-radius: 0 6px 6px 0;
    padding: 14px 18px;
    font-size: 0.92rem;
    line-height: 1.6;
    color: #94a3b8;
    margin-bottom: 16px;
}

.score-bar-bg {
    background: #1e2330;
    border-radius: 4px;
    height: 6px;
    width: 100%;
    margin-top: 4px;
}

.attr-chip {
    display: inline-block;
    background: #1e2330;
    color: #94a3b8;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    padding: 2px 8px;
    border-radius: 3px;
    margin-right: 6px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.section-header {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #475569;
    margin-bottom: 12px;
    padding-bottom: 6px;
    border-bottom: 1px solid #1e2330;
}

.overall-pill {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1rem;
    font-weight: 600;
    padding: 6px 16px;
    border-radius: 6px;
}

.stat-box {
    background: #161920;
    border: 1px solid #1e2330;
    border-radius: 8px;
    padding: 12px 16px;
    text-align: center;
}

.stat-num {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.6rem;
    font-weight: 600;
    color: #e2e8f0;
}

.stat-label {
    font-size: 0.72rem;
    color: #475569;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

div[data-testid="stSelectbox"] label,
div[data-testid="stFileUploader"] label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #475569 !important;
}

.stButton > button {
    background: #1d4ed8;
    color: white;
    border: none;
    border-radius: 6px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem;
    letter-spacing: 0.05em;
    padding: 8px 20px;
    width: 100%;
}

.stButton > button:hover {
    background: #2563eb;
    border: none;
}

.live-badge {
    display: inline-block;
    background: #0d2b1f;
    border: 1px solid #1a5c3a;
    color: #4ade80;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    padding: 2px 8px;
    border-radius: 3px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-left: 8px;
}

.results-badge {
    display: inline-block;
    background: #0d1f2b;
    border: 1px solid #1a3a5c;
    color: #60a5fa;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    padding: 2px 8px;
    border-radius: 3px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-left: 8px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    root = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(root, "data")
    results  = json.load(open(os.path.join(data, "results.json")))
    captions = json.load(open(os.path.join(data, "captions.json")))
    claims   = json.load(open(os.path.join(data, "claims.json")))
    metadata = json.load(open(os.path.join(data, "metadata.json")))
    return results, captions, claims, metadata


def get_overall_label(labeled_claims):
    labels = [c["label"] for c in labeled_claims]
    if "hallucinated" in labels:
        return "hallucinated"
    if "uncertain" in labels:
        return "uncertain"
    return "verified"


def get_confidence(labeled_claims):
    if not labeled_claims:
        return 0.0
    return round(sum(c["score"] for c in labeled_claims) / len(labeled_claims), 3)


def label_html(label):
    return f'<span class="label-{label}">{label}</span>'


def render_score_bar(score, color):
    pct = int(score * 100)
    # Kept on a single line to prevent unwanted Markdown formatting
    return f'<div style="background:#1e2330; border-radius:4px; height:6px; width:100%; margin-top:4px;"><div style="width:{pct}%; height:6px; background:{color}; border-radius:4px;"></div></div>'


def score_color(score):
    if score >= 0.6:
        return "#4ade80"
    if score >= 0.35:
        return "#fbbf24"
    return "#f87171"


def render_claims(labeled_claims):
    for claim in labeled_claims:
        attr = claim["attribute_type"]
        text = claim["claim_text"]
        score = claim["score"]
        label = claim["label"]
        color = score_color(score)
        
        # Flushed entirely to the left so it doesn't trigger a Markdown code block
        st.markdown(f"""
<div class="claim-row">
<div style="flex:1">
<span class="attr-chip">{attr}</span>
<span style="font-size:0.88rem; color:#cbd5e1;">{text}</span>
{render_score_bar(score, color)}
</div>
<div style="margin-left:16px; text-align:right; min-width:110px;">
{label_html(label)}<br>
<span style="font-family:'IBM Plex Mono',monospace; font-size:0.78rem; color:#475569;">score: {score}</span>
</div>
</div>
""", unsafe_allow_html=True)


results, captions, claims_data, metadata = load_data()

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 VLM Hallucination\nDetector")
    st.markdown("---")
    mode = st.radio(
        "Mode",
        ["📂  Results Browser", "⚡  Live Demo"],
        label_visibility="collapsed"
    )
    st.markdown("---")

    all_labels = [get_overall_label(v["labeled_claims"]) for v in results.values()]
    total = len(all_labels)
    n_hall = all_labels.count("hallucinated")
    n_unc = all_labels.count("uncertain")
    n_ver = all_labels.count("verified")

    st.markdown('<div class="section-header">Dataset Stats</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="stat-box" style="margin-bottom:8px">
        <div class="stat-num">{total}</div>
        <div class="stat-label">Total Images</div>
    </div>
    <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:6px; margin-bottom:12px">
        <div class="stat-box"><div class="stat-num" style="color:#f87171;font-size:1.1rem">{n_hall}</div><div class="stat-label">Hall.</div></div>
        <div class="stat-box"><div class="stat-num" style="color:#fbbf24;font-size:1.1rem">{n_unc}</div><div class="stat-label">Uncert.</div></div>
        <div class="stat-box"><div class="stat-num" style="color:#4ade80;font-size:1.1rem">{n_ver}</div><div class="stat-label">Verif.</div></div>
    </div>
    """, unsafe_allow_html=True)

    categories = sorted(set(v["category"] for v in results.values()))
    st.markdown('<div class="section-header">By Category</div>', unsafe_allow_html=True)
    for cat in categories:
        cat_items = [v for v in results.values() if v["category"] == cat]
        h = sum(1 for v in cat_items if get_overall_label(v["labeled_claims"]) == "hallucinated")
        st.markdown(f"""
        <div style="display:flex; justify-content:space-between; margin-bottom:4px; font-size:0.82rem;">
            <span style="color:#94a3b8; font-family:'IBM Plex Mono',monospace">{cat}</span>
            <span style="color:#f87171">{h}/{len(cat_items)} hall.</span>
        </div>
        """, unsafe_allow_html=True)


# ── Mode 1: Results Browser ───────────────────────────────────────────────────
if "Results" in mode:
    st.markdown(f'<h1 style="margin-bottom:4px">Results Browser <span class="results-badge">400 images</span></h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#475569; margin-bottom:24px; font-size:0.88rem">Browse pre-computed hallucination detection results from the ABO dataset pipeline.</p>', unsafe_allow_html=True)

    col_f1, col_f2, col_f3 = st.columns([1.5, 1.5, 1])
    with col_f1:
        cat_filter = st.selectbox("Category", ["All"] + categories)
    with col_f2:
        label_filter = st.selectbox("Label", ["All", "hallucinated", "uncertain", "verified"])
    with col_f3:
        search_id = st.text_input("Item ID", placeholder="B072ZLCB3M")

    filtered = {
        k: v for k, v in results.items()
        if (cat_filter == "All" or v["category"] == cat_filter)
        and (label_filter == "All" or get_overall_label(v["labeled_claims"]) == label_filter)
        and (not search_id or search_id.upper() in k.upper())
    }

    st.markdown(f'<p style="color:#475569; font-size:0.8rem; margin-bottom:16px">{len(filtered)} results</p>', unsafe_allow_html=True)

    if not filtered:
        st.info("No results match the current filters.")
    else:
        item_ids = list(filtered.keys())
        selected_id = st.selectbox("Select Item", item_ids, format_func=lambda x: f"{x}  [{filtered[x]['category']}]")

        st.markdown("---")
        item = filtered[selected_id]
        overall = get_overall_label(item["labeled_claims"])
        conf = get_confidence(item["labeled_claims"])

        col_img, col_detail = st.columns([1, 1.8])

        with col_img:
            root = os.path.dirname(os.path.abspath(__file__))
            img_path = os.path.join(root, "images", f"{selected_id}.jpg")
            if os.path.exists(img_path):
                st.image(Image.open(img_path), use_container_width=True)
            else:
                st.markdown(f"""
                <div style="background:#161920; border:1px dashed #1e2330; border-radius:8px;
                    height:260px; display:flex; align-items:center; justify-content:center;
                    color:#334155; font-family:'IBM Plex Mono',monospace; font-size:0.8rem;">
                    {selected_id}.jpg
                </div>
                """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="metric-card" style="margin-top:12px">
                <div class="section-header" style="margin-bottom:8px">Overall Result</div>
                <div>{label_html(overall)}</div>
                <div style="margin-top:8px; font-family:'IBM Plex Mono',monospace; font-size:0.82rem; color:#475569;">
                    avg score: {conf} &nbsp;·&nbsp; {item['category']}
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_detail:
            st.markdown('<div class="section-header">Generated Caption</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="caption-box">{item["caption"]}</div>', unsafe_allow_html=True)

            st.markdown('<div class="section-header">Claim Verification</div>', unsafe_allow_html=True)
            render_claims(item["labeled_claims"])

            gt_color = item.get("gt_color", "—")
            gt_style = item.get("gt_style", "—")
            st.markdown(f"""
            <div class="metric-card" style="margin-top:8px">
                <div class="section-header" style="margin-bottom:8px">Ground Truth Metadata</div>
                <div style="font-size:0.85rem; color:#94a3b8;">
                    <span style="color:#475569; font-family:'IBM Plex Mono',monospace; font-size:0.75rem">COLOR</span>&nbsp;&nbsp;{gt_color}<br>
                    <span style="color:#475569; font-family:'IBM Plex Mono',monospace; font-size:0.75rem">STYLE</span>&nbsp;&nbsp;{gt_style}
                </div>
            </div>
            """, unsafe_allow_html=True)


# ── Mode 2: Live Demo ─────────────────────────────────────────────────────────
else:
    st.markdown(f'<h1 style="margin-bottom:4px">Live Demo <span class="live-badge">lite models</span></h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#475569; margin-bottom:24px; font-size:0.88rem">Upload any product image — lightweight models run hallucination detection in real time.</p>', unsafe_allow_html=True)

    st.markdown("""
    <div style="background:#161920; border:1px solid #1e2330; border-radius:8px; padding:14px 18px; margin-bottom:20px;">
        <div style="font-family:'IBM Plex Mono',monospace; font-size:0.72rem; color:#475569; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:8px">Pipeline</div>
        <div style="font-size:0.85rem; color:#94a3b8; line-height:1.8">
            <span style="color:#60a5fa">BLIP-base</span> → caption &nbsp;→&nbsp;
            <span style="color:#60a5fa">Flan-T5-base</span> → claim extraction &nbsp;→&nbsp;
            <span style="color:#60a5fa">CLIP ViT-B/32</span> → color/style verify &nbsp;→&nbsp;
            <span style="color:#60a5fa">BART-MNLI</span> → material verify &nbsp;→&nbsp;
            <span style="color:#60a5fa">YOLOv8n</span> → component verify
        </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload Product Image", type=["jpg", "jpeg", "png", "webp"])

    if uploaded:
        col_up, col_res = st.columns([1, 1.8])

        with col_up:
            img = Image.open(uploaded).convert("RGB")
            st.image(img, use_container_width=True)
            st.markdown(f'<p style="color:#475569; font-size:0.78rem; font-family:\'IBM Plex Mono\',monospace">{uploaded.name}</p>', unsafe_allow_html=True)

        with col_res:
            run = st.button("Run Detection")

            if run:
                with st.spinner("Loading models and running pipeline…"):
                    try:
                        import torch
                        from transformers import (
                            BlipProcessor, BlipForConditionalGeneration,
                            CLIPProcessor, CLIPModel, AutoTokenizer, AutoModelForSeq2SeqLM,
                            pipeline as hf_pipeline
                        )
                        from ultralytics import YOLO

                        device = "cuda" if torch.cuda.is_available() else "cpu"

                        # ── Step 1: BLIP caption ──────────────────────────────
                        st.markdown('<div class="section-header">Step 1 — Caption Generation</div>', unsafe_allow_html=True)
                        blip_proc = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
                        blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
                        inputs = blip_proc(img, return_tensors="pt").to(device)
                        with torch.no_grad():
                            out = blip_model.generate(**inputs, max_new_tokens=80)
                        caption = blip_proc.decode(out[0], skip_special_tokens=True)
                        st.markdown(f'<div class="caption-box">{caption}</div>', unsafe_allow_html=True)

                        # ── Step 2: Claim extraction via Flan-T5 ──────────────
                        st.markdown('<div class="section-header">Step 2 — Claim Extraction</div>', unsafe_allow_html=True)

                        # Load tokenizer and model directly instead of using the deprecated pipeline
                        t5_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
                        t5_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base").to(device)

                        prompts = {
                            "color": f"What color is the product? Answer in a short phrase. Caption: {caption}",
                            "material": f"What material is the product made of? Answer in a short phrase. Caption: {caption}",
                            "component": f"What are the main physical components of the product? Answer in a short phrase. Caption: {caption}",
                        }
                        raw_claims = {}
                        
                        for attr, prompt in prompts.items():
                            # Tokenize the prompt and move to the appropriate device (CPU or GPU)
                            inputs = t5_tokenizer(prompt, return_tensors="pt", truncation=True).to(device)
                            
                            # Generate the response
                            with torch.no_grad():
                                outputs = t5_model.generate(**inputs, max_new_tokens=30)
                                
                            # Decode the generated tokens back into a string
                            result = t5_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
                            raw_claims[attr] = result

                        # ── Step 3: CLIP color/style verification ─────────────
                        clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
                        clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

                        def clip_score(image, text):
                            inp = clip_proc(text=[text], images=image, return_tensors="pt", padding=True).to(device)
                            with torch.no_grad():
                                logits = clip_model(**inp).logits_per_image
                            return round(torch.sigmoid(logits).item(), 3)

                        # ── Step 4: BART NLI material verification ────────────
                        nli = hf_pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=-1)

                        def nli_score(claim):
                            res = nli(caption, candidate_labels=[claim, f"not {claim}"])
                            idx = res["labels"].index(claim)
                            return round(res["scores"][idx], 3)

                        # ── Step 5: YOLOv8n component verification ────────────
                        yolo = YOLO("yolov8n.pt")
                        img_np = np.array(img)
                        yolo_res = yolo(img_np, verbose=False)[0]
                        detected = set()
                        if yolo_res.boxes is not None:
                            for cls_id in yolo_res.boxes.cls.tolist():
                                detected.add(yolo.names[int(cls_id)].lower())

                        def yolo_score(claim):
                            words = claim.lower().split()
                            for w in words:
                                if w in detected:
                                    return 0.75
                            return 0.2

                        # ── Score fusion & labeling ───────────────────────────
                        def label_from_score(score):
                            if score >= 0.55:
                                return "verified"
                            if score >= 0.35:
                                return "uncertain"
                            return "hallucinated"

                        labeled_claims = []
                        for attr, claim_text in raw_claims.items():
                            if attr == "color":
                                score = clip_score(img, claim_text)
                            elif attr == "material":
                                score = nli_score(claim_text)
                            else:
                                score = yolo_score(claim_text)
                            labeled_claims.append({
                                "attribute_type": attr,
                                "claim_text": claim_text,
                                "score": score,
                                "label": label_from_score(score)
                            })

                        # ── Render results ────────────────────────────────────
                        st.markdown('<div class="section-header">Claim Verification</div>', unsafe_allow_html=True)
                        render_claims(labeled_claims)

                        overall = get_overall_label(labeled_claims)
                        conf = get_confidence(labeled_claims)
                        st.markdown(f"""
                        <div class="metric-card" style="margin-top:12px">
                            <div class="section-header" style="margin-bottom:8px">Overall Result</div>
                            {label_html(overall)}
                            <span style="font-family:'IBM Plex Mono',monospace; font-size:0.82rem; color:#475569; margin-left:12px">avg score: {conf}</span>
                        </div>
                        """, unsafe_allow_html=True)

                    except ImportError as e:
                        st.error(f"Missing dependency: {e}")
                        st.code("pip install transformers torch ultralytics", language="bash")
                    except Exception as e:
                        st.error(f"Pipeline error: {e}")
    else:
        st.markdown("""
        <div style="background:#161920; border:1px dashed #1e2330; border-radius:8px;
            height:200px; display:flex; align-items:center; justify-content:center;
            color:#334155; font-family:'IBM Plex Mono',monospace; font-size:0.85rem; text-align:center">
            Upload an image to begin
        </div>
        """, unsafe_allow_html=True)