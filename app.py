"""Steel surface defect segmentation - Streamlit app.

Model: SegFormer B4 + B2 + B0 weighted ensemble (from the Kaggle notebook),
flip TTA, per-class tuned thresholds and minimum blob areas.
"""
import io
import os
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import SegformerConfig, SegformerForSemanticSegmentation

# ----------------------------------------------------------------- constants
H, W = 128, 800
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
NC = len(CLASSES)
MEAN, STD = 0.3385098874568939, 0.1923355758190155  # training-set pixel stats

# Tuned on validation in the notebook for the SegFormer ensemble
THR = np.array([0.50, 0.35, 0.50, 0.50], dtype=np.float32)
MIN_AREA = [20, 100, 0, 50]
ENSEMBLE_WEIGHTS = {"segformer_b4": 0.25, "segformer_b2": 0.25, "segformer_b0": 0.50}
HF_CONFIG = {
    "segformer_b4": "nvidia/segformer-b4-finetuned-ade-512-512",
    "segformer_b2": "nvidia/segformer-b2-finetuned-ade-512-512",
    "segformer_b0": "nvidia/segformer-b0-finetuned-ade-512-512",
}
# Default: full ensemble (B4 + B2 + B0). To save RAM without editing code, set the env var / Streamlit
# secret MODELS="segformer_b0,segformer_b2" (weights are renormalised automatically).
def _models_setting():
    val = os.environ.get("MODELS")
    if not val:
        try:
            val = st.secrets.get("MODELS", None)
        except Exception:
            val = None
    if val:
        return [m.strip() for m in val.split(",") if m.strip() in HF_CONFIG]
    return ["segformer_b4", "segformer_b2", "segformer_b0"]

USE_MODELS = _models_setting()
# Hugging Face MODEL repo that holds the .pt files (used when they are not in ./models)
WEIGHTS_REPO = os.environ.get("WEIGHTS_REPO", "25f1000091/steel-defect-weights")
COLORS = {  # RGB overlay colour per class
    "defect_a": (230, 57, 70),
    "defect_b": (42, 157, 143),
    "defect_c": (255, 183, 3),
    "defect_d": (69, 123, 157),
}
MODEL_DIR = Path(__file__).parent / "models"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------- model
class SegFormerModel(torch.nn.Module):
    """Same wrapper as in the notebook (so checkpoint keys match: net.*)."""

    def __init__(self, hf_name):
        super().__init__()
        cfg = SegformerConfig.from_pretrained(hf_name, num_labels=NC)
        self.net = SegformerForSemanticSegmentation(cfg)

    def forward(self, x):  # x: normalised (B,1,H,W) as in the notebook
        h, w = x.shape[-2:]
        x = (x * STD + MEAN).clamp(0, 1).repeat(1, 3, 1, 1)
        m = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        s = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        logits = self.net(pixel_values=(x - m) / s).logits
        return F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    models, weights = {}, {}
    for name in USE_MODELS:
        hf_name = HF_CONFIG[name]
        ckpt = MODEL_DIR / f"{name}.pt"
        if not ckpt.exists():
            try:
                from huggingface_hub import hf_hub_download
                ckpt = Path(hf_hub_download(repo_id=WEIGHTS_REPO, filename=f"{name}.pt"))
            except Exception:
                continue
        m = SegFormerModel(hf_name)
        state = torch.load(ckpt, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        m.load_state_dict(state)
        del state
        models[name] = m.eval().to(DEVICE)
        weights[name] = ENSEMBLE_WEIGHTS[name]
    total = sum(weights.values()) or 1.0
    return models, {k: v / total for k, v in weights.items()}  # renormalise if some are missing


# ------------------------------------------------------------------ inference
def preprocess(pil_img):
    g = np.array(pil_img.convert("L"))
    if g.shape != (H, W):
        g = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
    x = (g.astype(np.float32) / 255.0 - MEAN) / STD
    return g, torch.from_numpy(x)[None, None]


@torch.no_grad()
def predict_probs(models, weights, x, tta=True):
    x = x.to(DEVICE)
    views = [(lambda t: t), (lambda t: t.flip(-1)), (lambda t: t.flip(-2))] if tta else [lambda t: t]
    probs = 0
    for name, m in models.items():
        acc = 0
        for f in views:  # flips are their own inverse
            acc = acc + f(torch.sigmoid(m(f(x)).float()))
        probs = probs + weights[name] * acc / len(views)
    return probs[0].cpu().numpy()  # (4,H,W)


def postprocess(probs, thr, min_area):
    out = np.zeros((NC, H, W), bool)
    for k in range(NC):
        m = probs[k] > thr[k]
        if min_area[k] > 0 and m.any():
            _, lab, st_, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
            keep = st_[:, cv2.CC_STAT_AREA] >= min_area[k]
            keep[0] = False
            m = keep[lab]
        out[k] = m
    return out


def overlay(gray, masks, active, alpha=0.55):
    rgb = np.stack([gray] * 3, -1).astype(np.float32)
    for k, c in enumerate(CLASSES):
        if active[k] and masks[k].any():
            rgb[masks[k]] = (1 - alpha) * rgb[masks[k]] + alpha * np.array(COLORS[c], np.float32)
    return rgb.astype(np.uint8)


def to_png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


# ------------------------------------------------------------------------ UI
st.set_page_config(page_title="Steel Surface Defect Detector", page_icon="🔍", layout="wide")
st.title("🔍 Steel Surface Defect Detector")
st.write(
    "Upload a grayscale steel-surface image (128 x 800 px; other sizes are resized). "
    "The app highlights the four defect types and reports how much of the surface each one covers."
)

models, weights = load_models()

with st.sidebar:
    st.header("Settings")
    tta = st.toggle("Flip test-time augmentation", value=True, help="Slower but slightly more accurate.")
    st.caption("Show defect classes")
    active = [st.checkbox(c, value=True) for c in CLASSES]
    sens = st.slider(
        "Sensitivity", 0.5, 1.5, 1.0, 0.05,
        help="Higher = flag more pixels (lower thresholds). 1.0 = thresholds tuned on validation.",
    )
    st.divider()
    st.caption(f"Device: {DEVICE} | Models loaded: {', '.join(models) or 'none'}")

if not models:
    st.error(
        "No model weights found. Put `segformer_b0.pt` / `segformer_b2.pt` in `models/` "
        f"or upload them to the Hugging Face model repo `{WEIGHTS_REPO}`."
    )
    st.stop()

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
samples = sorted((Path(__file__).parent / "samples").glob("*.*")) if (Path(__file__).parent / "samples").exists() else []
chosen = st.selectbox("...or try a sample image", ["-"] + [p.name for p in samples]) if samples else "-"

img = None
if uploaded is not None:
    try:
        img = Image.open(uploaded)
    except Exception:
        st.error("That file could not be read as an image. Please upload a JPG or PNG.")
elif chosen != "-":
    img = Image.open(Path(__file__).parent / "samples" / chosen)

def looks_like_steel(pil_img):
    """Heuristic input check: steel images are grayscale strips about 800x128 (aspect ~6.25)."""
    w, h = pil_img.size
    aspect = w / max(h, 1)
    arr = np.asarray(pil_img.convert("RGB")).astype(np.int16)
    colourfulness = float(np.abs(arr[..., 0] - arr[..., 1]).mean() + np.abs(arr[..., 1] - arr[..., 2]).mean())
    problems = []
    if not (4.0 <= aspect <= 9.0):
        problems.append(f"its shape is {w}x{h} (steel strips are about 800x128)")
    if colourfulness > 12:
        problems.append("it is a colour image (steel images are grayscale)")
    return problems


if img is not None:
    issues = looks_like_steel(img)
    if issues:
        st.error(
            "This does not look like a steel-surface image: " + " and ".join(issues) + ". "
            "The model was only trained on grayscale steel strips, so the result below is "
            "not meaningful. Please upload an image like the samples."
        )
    gray, x = preprocess(img)
    with st.spinner("Analysing..."):
        probs = predict_probs(models, weights, x, tta=tta)
        thr = np.clip(THR / sens, 0.05, 0.95)
        masks = postprocess(probs, thr, MIN_AREA)

    found = [CLASSES[k] for k in range(NC) if masks[k].any()]
    if found:
        st.warning(f"Defects detected: {', '.join(found)}")
    elif not issues:
        st.success("No defects detected - surface looks clean.")

    c1, c2 = st.columns(2)
    c1.subheader("Original")
    c1.image(gray, use_container_width=True, clamp=True)
    result = overlay(gray, masks, active)
    c2.subheader("Detected defects")
    c2.image(result, use_container_width=True)

    legend = "  ".join(
        f"<span style='background:rgb{COLORS[c]};padding:2px 8px;border-radius:4px;color:white'>{c}</span>"
        for c in CLASSES
    )
    st.markdown(legend, unsafe_allow_html=True)

    st.subheader("Per-class summary")
    rows = []
    for k, c in enumerate(CLASSES):
        rows.append({
            "class": c,
            "detected": "yes" if masks[k].any() else "no",
            "area (px)": int(masks[k].sum()),
            "coverage (%)": round(100 * masks[k].mean(), 2),
            "max confidence": round(float(probs[k].max()), 3),
        })
    st.dataframe(rows, hide_index=True, use_container_width=True)

    with st.expander("Probability maps"):
        cols = st.columns(NC)
        for k, c in enumerate(CLASSES):
            cols[k].caption(c)
            cols[k].image((probs[k] * 255).astype(np.uint8), use_container_width=True, clamp=True)

    st.download_button("Download overlay (PNG)", to_png_bytes(result), "defect_overlay.png", "image/png")
else:
    st.info("Upload an image or pick a sample to begin.")
