# 📌 HalluScan — VLM Hallucination Detection for E-Commerce

## Overview
HalluScan detects hallucinations in Vision-Language Models (VLMs) when generating product descriptions.

AI models sometimes describe things that are not present in the image. This project identifies such incorrect claims and classifies them as:
- ✅ Verified  
- ❌ Hallucinated  
- ⚠️ Uncertain  

---

##  What This Project Does
- Takes product images  
- Generates captions using a VLM  
- Extracts structured claims (color, material, etc.)  
- Verifies each claim using multiple models  
- Labels claims as verified / hallucinated / uncertain  
- Provides analysis and visualizations  

---

##  Pipeline

### 1. Data Collection
- Download images and metadata  
- Categories: Chair, Lamp, Sofa, Table  
- Includes ground truth (color, style)  

### 2. Caption Generation
- Generate product descriptions using a Vision-Language Model  

### 3. Claim Extraction
- Extract claims like:
  - color  
  - material  
  - component  
  - style  

### 4. Claim Verification
Different models are used:
- CLIP → visual similarity (color, style)  
- BART-MNLI → logical consistency (material)  
- YOLOv8 → object detection (components)  

Each claim gets a score and label:
- Verified  
- Hallucinated  
- Uncertain  

### 5. Results & Analysis
- Calculate hallucination rates  
- Analyze by category and attribute type  

### 6. Visualization
- Label distribution  
- Hallucination rate graphs  

### 7. Web App
- Streamlit app for live testing  
- Upload image → detect hallucinations  

---

## Tech Stack

### Models
- LLaVA-1.5-7B (caption generation)  
- Mixtral-8x7B (claim extraction)  
- CLIP (image-text similarity)  
- BART-Large-MNLI (NLI)  
- YOLOv8 (object detection)  

### Tools & Libraries
- Python  
- PyTorch  
- Transformers (Hugging Face)  
- OpenCLIP  
- Ultralytics YOLO  
- LangChain  
- Streamlit  
- Pandas, Matplotlib, Plotly  