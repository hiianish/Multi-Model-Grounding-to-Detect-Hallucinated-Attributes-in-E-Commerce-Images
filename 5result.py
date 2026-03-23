import streamlit as st
import json
import os
from PIL import Image
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

st.set_page_config(
    page_title="VLM Hallucination Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }

.stApp { background: #0d0f14; color: #e2e8f0; }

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
    background: #0d2b1f; border: 1px solid #1a5c3a; color: #4ade80;
    padding: 3px 10px; border-radius: 4px;
    font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem;
    font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em;
}
.label-hallucinated {
    background: #2b0d0d; border: 1px solid #5c1a1a; color: #f87171;
    padding: 3px 10px; border-radius: 4px;
    font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem;
    font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em;
}
.label-uncertain {
    background: #2b220d; border: 1px solid #5c440a; color: #fbbf24;
    padding: 3px 10px; border-radius: 4px;
    font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem;
    font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em;
}

.claim-row {
    background: #161920; border: 1px solid #1e2330; border-radius: 6px;
    padding: 12px 16px; margin-bottom: 8px;
    display: flex; align-items: center; justify-content: space-between;
}

.caption-box {
    background: #161920; border-left: 3px solid #3b82f6;
    border-radius: 0 6px 6px 0; padding: 14px 18px;
    font-size: 0.92rem; line-height: 1.6; color: #94a3b8; margin-bottom: 16px;
}

.score-bar-bg {
    background: #1e2330; border-radius: 4px; height: 6px;
    width: 100%; margin-top: 4px;
}

.attr-chip {
    display: inline-block; background: #1e2330; color: #94a3b8;
    font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem;
    padding: 2px 8px; border-radius: 3px; margin-right: 6px;
    text-transform: uppercase; letter-spacing: 0.05em;
}

.section-header {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem;
    text-transform: uppercase; letter-spacing: 0.12em; color: #475569;
    margin-bottom: 12px; padding-bottom: 6px; border-bottom: 1px solid #1e2330;
}

.stat-box {
    background: #161920; border: 1px solid #1e2330;
    border-radius: 8px; padding: 12px 16px; text-align: center;
}
.stat-num {
    font-family: 'IBM Plex Mono', monospace; font-size: 1.6rem;
    font-weight: 600; color: #e2e8f0;
}
.stat-label {
    font-size: 0.72rem; color: #475569;
    text-transform: uppercase; letter-spacing: 0.08em;
}

div[data-testid="stSelectbox"] label,
div[data-testid="stFileUploader"] label {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem;
    text-transform: uppercase; letter-spacing: 0.08em; color: #475569 !important;
}

.stButton > button {
    background: #1d4ed8; color: white; border: none; border-radius: 6px;
    font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem;
    letter-spacing: 0.05em; padding: 8px 20px; width: 100%;
}
.stButton > button:hover { background: #2563eb; border: none; }

.live-badge {
    display: inline-block; background: #0d2b1f; border: 1px solid #1a5c3a;
    color: #4ade80; font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem;
    padding: 2px 8px; border-radius: 3px; text-transform: uppercase;
    letter-spacing: 0.1em; margin-left: 8px;
}
.results-badge {
    display: inline-block; background: #0d1f2b; border: 1px solid #1a3a5c;
    color: #60a5fa; font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem;
    padding: 2px 8px; border-radius: 3px; text-transform: uppercase;
    letter-spacing: 0.1em; margin-left: 8px;
}
.analysis-badge {
    display: inline-block; background: #1a0d2b; border: 1px solid #3a1a5c;
    color: #c084fc; font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem;
    padding: 2px 8px; border-radius: 3px; text-transform: uppercase;
    letter-spacing: 0.1em; margin-left: 8px;
}

.pipeline-step {
    background: #161920; border: 1px solid #1e2330; border-radius: 6px;
    padding: 10px 14px; margin-bottom: 8px;
    display: flex; align-items: center; gap: 12px;
}
.step-num {
    background: #1e2330; color: #60a5fa;
    font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; font-weight: 600;
    padding: 4px 8px; border-radius: 4px; min-width: 28px; text-align: center;
}
.step-model { color: #60a5fa; font-family: 'IBM Plex Mono', monospace; font-size: 0.82rem; }
.step-desc  { color: #475569; font-size: 0.8rem; }
</style>
""", unsafe_allow_html=True)


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    root = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(root, "data")
    results  = json.load(open(os.path.join(data, "results.json"),  encoding="utf-8"))
    captions = json.load(open(os.path.join(data, "captions.json"), encoding="utf-8"))
    claims   = json.load(open(os.path.join(data, "claims.json"),   encoding="utf-8"))
    metadata = json.load(open(os.path.join(data, "metadata.json"), encoding="utf-8"))
    return results, captions, claims, metadata


# ── Helpers ───────────────────────────────────────────────────────────────────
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

def score_color(score):
    if score >= 0.6:
        return "#4ade80"
    if score >= 0.35:
        return "#fbbf24"
    return "#f87171"

def render_score_bar(score, color):
    pct = int(score * 100)
    return f"""
    <div class="score-bar-bg">
        <div style="width:{pct}%; height:6px; background:{color}; border-radius:4px;"></div>
    </div>"""

def render_claims(labeled_claims):
    for claim in labeled_claims:
        attr  = claim["attribute_type"]
        text  = claim["claim_text"]
        score = claim["score"]
        label = claim["label"]
        color = score_color(score)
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

def make_df(results):
    rows = []
    for item in results.values():
        for claim in item["labeled_claims"]:
            rows.append({
                "item_id":        item["item_id"],
                "category":       item["category"],
                "attribute_type": claim["attribute_type"],
                "claim_text":     claim["claim_text"],
                "score":          claim["score"],
                "label":          claim["label"]
            })
    return pd.DataFrame(rows)

def dark_bar(ax):
    ax.set_facecolor("#161920")
    ax.figure.patch.set_facecolor("#0d0f14")
    ax.tick_params(colors="#94a3b8", labelsize=9)
    ax.xaxis.label.set_color("#475569")
    ax.yaxis.label.set_color("#475569")
    ax.title.set_color("#e2e8f0")
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e2330")
    ax.yaxis.grid(True, color="#1e2330", linewidth=0.7)
    ax.set_axisbelow(True)


# ── Load ──────────────────────────────────────────────────────────────────────
results, captions, claims_data, metadata = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 VLM Hallucination\nDetector")
    st.markdown("---")
    mode = st.radio(
        "Mode",
        ["📂  Results Browser", "📊  Analysis", "⚡  Live Demo"],
        label_visibility="collapsed"
    )
    st.markdown("---")

    all_labels = [get_overall_label(v["labeled_claims"]) for v in results.values()]
    total  = len(all_labels)
    n_hall = all_labels.count("hallucinated")
    n_unc  = all_labels.count("uncertain")
    n_ver  = all_labels.count("verified")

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


# ══════════════════════════════════════════════════════════════════════════════
# MODE 1 — Results Browser
# ══════════════════════════════════════════════════════════════════════════════
if "Results" in mode:
    st.markdown('<h1 style="margin-bottom:4px">Results Browser <span class="results-badge">400 images</span></h1>', unsafe_allow_html=True)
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
        item_ids    = list(filtered.keys())
        selected_id = st.selectbox("Select Item", item_ids, format_func=lambda x: f"{x}  [{filtered[x]['category']}]")

        st.markdown("---")
        item    = filtered[selected_id]
        overall = get_overall_label(item["labeled_claims"])
        conf    = get_confidence(item["labeled_claims"])

        col_img, col_detail = st.columns([1, 1.8])

        with col_img:
            root     = os.path.dirname(os.path.abspath(__file__))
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


# ══════════════════════════════════════════════════════════════════════════════
# MODE 2 — Analysis
# ══════════════════════════════════════════════════════════════════════════════
elif "Analysis" in mode:
    st.markdown('<h1 style="margin-bottom:4px">Analysis <span class="analysis-badge">project results</span></h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#475569; margin-bottom:24px; font-size:0.88rem">Hallucination detection statistics across 400 ABO product images.</p>', unsafe_allow_html=True)

    df = make_df(results)
    total_claims = len(df)
    n_v = len(df[df["label"] == "verified"])
    n_h = len(df[df["label"] == "hallucinated"])
    n_u = len(df[df["label"] == "uncertain"])

    # ── Top stats row ─────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    for col, val, lbl, color in [
        (c1, total_claims,               "Total Claims",   "#e2e8f0"),
        (c2, f"{n_v/total_claims*100:.1f}%", "Verified",      "#4ade80"),
        (c3, f"{n_h/total_claims*100:.1f}%", "Hallucinated",  "#f87171"),
        (c4, f"{n_u/total_claims*100:.1f}%", "Uncertain",     "#fbbf24"),
    ]:
        col.markdown(f"""
        <div class="stat-box">
            <div class="stat-num" style="color:{color}">{val}</div>
            <div class="stat-label">{lbl}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    root      = os.path.dirname(os.path.abspath(__file__))
    plots_dir = os.path.join(root, "plots")
    p1 = os.path.join(plots_dir, "label_distribution.png")
    p2 = os.path.join(plots_dir, "attribute_hallucination.png")
    p3 = os.path.join(plots_dir, "category_hallucination.png")

    if os.path.exists(p1) and os.path.exists(p2) and os.path.exists(p3):
        # Use pre-generated plots from 6plot_results.py
        st.markdown('<div class="section-header">Label Distribution</div>', unsafe_allow_html=True)
        st.image(p1, use_container_width=True)
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.markdown('<div class="section-header">Hallucination Rate by Attribute</div>', unsafe_allow_html=True)
            st.image(p2, use_container_width=True)
        with col_p2:
            st.markdown('<div class="section-header">Hallucination Rate by Category</div>', unsafe_allow_html=True)
            st.image(p3, use_container_width=True)
    else:
        # Generate inline with dark theme if plots folder missing
        st.markdown('<div class="section-header">Label Distribution</div>', unsafe_allow_html=True)
        label_counts = df["label"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 3))
        colors_map = {"verified": "#4ade80", "hallucinated": "#f87171", "uncertain": "#fbbf24"}
        bar_colors = [colors_map.get(l, "#60a5fa") for l in label_counts.index]
        ax.bar(label_counts.index, label_counts.values, color=bar_colors, width=0.5)
        ax.set_title("Distribution of Claim Verification Labels")
        ax.set_ylabel("Number of Claims")
        dark_bar(ax)
        st.pyplot(fig)
        plt.close()

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.markdown('<div class="section-header">Hallucination Rate by Attribute</div>', unsafe_allow_html=True)
            attr_rates = df.groupby("attribute_type")["label"].apply(
                lambda x: (x == "hallucinated").mean() * 100
            )
            fig2, ax2 = plt.subplots(figsize=(5, 3))
            ax2.bar(attr_rates.index, attr_rates.values, color="#f87171", width=0.5)
            ax2.set_ylabel("Hallucination Rate (%)")
            ax2.set_title("By Attribute Type")
            dark_bar(ax2)
            st.pyplot(fig2)
            plt.close()

        with col_p2:
            st.markdown('<div class="section-header">Hallucination Rate by Category</div>', unsafe_allow_html=True)
            cat_rates = df.groupby("category")["label"].apply(
                lambda x: (x == "hallucinated").mean() * 100
            )
            fig3, ax3 = plt.subplots(figsize=(5, 3))
            ax3.bar(cat_rates.index, cat_rates.values, color="#60a5fa", width=0.5)
            ax3.set_ylabel("Hallucination Rate (%)")
            ax3.set_title("By Product Category")
            dark_bar(ax3)
            st.pyplot(fig3)
            plt.close()

    # ── Attribute × Category breakdown table ──────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Hallucination Rate — Attribute × Category</div>', unsafe_allow_html=True)

    attr_types = sorted(df["attribute_type"].unique())
    header_cols = st.columns([1.2] + [1] * len(attr_types))
    header_cols[0].markdown('<span style="color:#475569; font-family:\'IBM Plex Mono\',monospace; font-size:0.75rem">CATEGORY</span>', unsafe_allow_html=True)
    for i, at in enumerate(attr_types):
        header_cols[i+1].markdown(f'<span style="color:#475569; font-family:\'IBM Plex Mono\',monospace; font-size:0.75rem">{at.upper()}</span>', unsafe_allow_html=True)

    for cat in ["CHAIR", "LAMP", "SOFA", "TABLE"]:
        row_cols = st.columns([1.2] + [1] * len(attr_types))
        row_cols[0].markdown(f'<span style="color:#94a3b8; font-family:\'IBM Plex Mono\',monospace; font-size:0.82rem">{cat}</span>', unsafe_allow_html=True)
        for i, at in enumerate(attr_types):
            subset = df[(df["category"] == cat) & (df["attribute_type"] == at)]
            if len(subset) == 0:
                row_cols[i+1].markdown('<span style="color:#334155">—</span>', unsafe_allow_html=True)
            else:
                h_rate = (subset["label"] == "hallucinated").mean() * 100
                color  = "#f87171" if h_rate > 40 else "#fbbf24" if h_rate > 20 else "#4ade80"
                row_cols[i+1].markdown(f'<span style="color:{color}; font-family:\'IBM Plex Mono\',monospace; font-size:0.82rem">{h_rate:.1f}%</span>', unsafe_allow_html=True)

    # ── Top hallucinated claims ───────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Top 10 Most Hallucinated Claims</div>', unsafe_allow_html=True)
    hall_df = df[df["label"] == "hallucinated"].sort_values("score").head(10)
    for _, row in hall_df.iterrows():
        st.markdown(f"""
        <div class="claim-row">
            <div style="flex:1">
                <span class="attr-chip">{row['attribute_type']}</span>
                <span style="color:#475569; font-family:'IBM Plex Mono',monospace; font-size:0.75rem">{row['category']}</span>
                &nbsp;·&nbsp;
                <span style="font-size:0.88rem; color:#cbd5e1;">{row['claim_text'][:70]}</span>
            </div>
            <div style="margin-left:16px; text-align:right; min-width:110px;">
                {label_html('hallucinated')}<br>
                <span style="font-family:'IBM Plex Mono',monospace; font-size:0.78rem; color:#475569;">score: {row['score']}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# MODE 3 — Live Demo
# ══════════════════════════════════════════════════════════════════════════════
else:
    st.markdown('<h1 style="margin-bottom:4px">Live Demo <span class="live-badge">lite models · cpu</span></h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#475569; margin-bottom:20px; font-size:0.88rem">Upload any product image — same pipeline architecture as the project, with lightweight model substitutes.</p>', unsafe_allow_html=True)

    st.markdown("""
    <div class="metric-card" style="margin-bottom:20px">
        <div class="section-header" style="margin-bottom:12px">Pipeline</div>
        <div class="pipeline-step">
            <span class="step-num">01</span>
            <div><div class="step-model">BLIP-base</div><div class="step-desc">Image captioning → generates product description</div></div>
        </div>
        <div class="pipeline-step">
            <span class="step-num">02</span>
            <div><div class="step-model">Flan-T5-base</div><div class="step-desc">Claim extraction → color, material, component claims</div></div>
        </div>
        <div class="pipeline-step">
            <span class="step-num">03</span>
            <div><div class="step-model">CLIP ViT-B/32</div><div class="step-desc">Color verification → image-text cosine similarity</div></div>
        </div>
        <div class="pipeline-step">
            <span class="step-num">04</span>
            <div><div class="step-model">BART-large-MNLI</div><div class="step-desc">Material verification → zero-shot NLI</div></div>
        </div>
        <div class="pipeline-step">
            <span class="step-num">05</span>
            <div><div class="step-model">YOLOv8n</div><div class="step-desc">Component verification → object detection overlap</div></div>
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
            run = st.button("▶  Run Detection")

            if run:
                progress = st.progress(0, text="Initialising…")
                try:
                    import torch
                    from transformers import (
                        BlipProcessor, BlipForConditionalGeneration,
                        pipeline as hf_pipeline
                    )
                    import open_clip
                    from ultralytics import YOLO

                    device = "cuda" if torch.cuda.is_available() else "cpu"

                    # ── Step 1: BLIP caption ──────────────────────────────────
                    progress.progress(10, text="Step 1 — Generating caption (BLIP-base)…")
                    blip_proc  = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
                    blip_model = BlipForConditionalGeneration.from_pretrained(
                        "Salesforce/blip-image-captioning-base"
                    ).to(device)
                    inputs = blip_proc(img, return_tensors="pt").to(device)
                    with torch.no_grad():
                        out = blip_model.generate(**inputs, max_new_tokens=80)
                    caption = blip_proc.decode(out[0], skip_special_tokens=True)

                    st.markdown('<div class="section-header">Generated Caption</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="caption-box">{caption}</div>', unsafe_allow_html=True)

                    # ── Step 2: Flan-T5 claim extraction ─────────────────────
                    progress.progress(30, text="Step 2 — Extracting claims (Flan-T5-base)…")
                    extractor = hf_pipeline("text2text-generation", model="google/flan-t5-base", device=-1)
                    prompts = {
                        "color":     f"What color is the product? Short phrase only. Caption: {caption}",
                        "material":  f"What material is the product made of? Short phrase only. Caption: {caption}",
                        "component": f"What are the main physical components? Short phrase only. Caption: {caption}",
                    }
                    raw_claims = {}
                    for attr, prompt in prompts.items():
                        raw_claims[attr] = extractor(prompt, max_new_tokens=30)[0]["generated_text"].strip()

                    # ── Step 3: CLIP (open_clip, matches 4verify.py) ──────────
                    progress.progress(50, text="Step 3 — CLIP color verification…")
                    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
                        "ViT-B-32", pretrained="openai"
                    )
                    clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")
                    clip_model.eval()

                    def clip_score(image, text):
                        img_t  = clip_preprocess(image).unsqueeze(0)
                        text_t = clip_tokenizer([text])
                        with torch.no_grad():
                            i_feat = clip_model.encode_image(img_t)
                            t_feat = clip_model.encode_text(text_t)
                            i_feat /= i_feat.norm(dim=-1, keepdim=True)
                            t_feat /= t_feat.norm(dim=-1, keepdim=True)
                            score  = (i_feat @ t_feat.T).item()
                        return round((score + 1) / 2, 3)

                    # ── Step 4: BART NLI ──────────────────────────────────────
                    progress.progress(65, text="Step 4 — NLI material verification (BART)…")
                    nli_pipe = hf_pipeline(
                        "zero-shot-classification",
                        model="facebook/bart-large-mnli",
                        device=-1
                    )

                    def nli_score(claim_text):
                        try:
                            result = nli_pipe(claim_text, candidate_labels=[claim_text, "other"])
                            idx    = result["labels"].index(claim_text)
                            return round(result["scores"][idx], 3)
                        except Exception:
                            return 0.5

                    # ── Step 5: YOLOv8n ───────────────────────────────────────
                    progress.progress(80, text="Step 5 — YOLOv8n component detection…")
                    yolo     = YOLO("yolov8n.pt")
                    yolo_res = yolo(np.array(img), verbose=False)[0]
                    detected = set()
                    if yolo_res.boxes is not None:
                        for cls_id in yolo_res.boxes.cls.tolist():
                            detected.add(yolo.names[int(cls_id)].lower())

                    def yolo_score(claim_text):
                        for w in claim_text.lower().split():
                            if w in detected:
                                return 0.75
                        return 0.2

                    # ── Score fusion ──────────────────────────────────────────
                    progress.progress(95, text="Fusing scores and labelling…")

                    def label_from_score(score):
                        if score >= 0.60:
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
                            "claim_text":     claim_text,
                            "score":          score,
                            "label":          label_from_score(score)
                        })

                    progress.progress(100, text="Done.")
                    progress.empty()

                    st.markdown('<div class="section-header">Claim Verification</div>', unsafe_allow_html=True)
                    render_claims(labeled_claims)

                    overall = get_overall_label(labeled_claims)
                    conf    = get_confidence(labeled_claims)
                    st.markdown(f"""
                    <div class="metric-card" style="margin-top:12px">
                        <div class="section-header" style="margin-bottom:8px">Overall Result</div>
                        {label_html(overall)}
                        <span style="font-family:'IBM Plex Mono',monospace; font-size:0.82rem; color:#475569; margin-left:12px">avg score: {conf}</span>
                    </div>
                    """, unsafe_allow_html=True)

                except ImportError as e:
                    st.error(f"Missing dependency: {e}")
                    st.code("pip install transformers torch open-clip-torch ultralytics pillow pandas matplotlib", language="bash")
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