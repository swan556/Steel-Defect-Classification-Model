"""
Streamlit Web UI for Steel Surface Defect Classification.

A dark-themed, industrial-aesthetic interface for real-time defect detection.
Upload a steel surface image and the model predicts the defect class with
confidence scores and severity guidance.

Usage:
    streamlit run app.py
"""

import os
from pathlib import Path

import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms

from src.model import load_model_from_checkpoint

# === Page Configuration ===
st.set_page_config(
    page_title="Steel Defect Classifier — NEU",
    page_icon="🔩",
    layout="wide",
    initial_sidebar_state="expanded",
)

# === Custom CSS — Industrial Dark Theme ===
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global font */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Dark background */
    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    }

    /* Header styling */
    .main-header {
        background: linear-gradient(90deg, #e94560, #0f3460);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 0;
    }

    .sub-header {
        color: #a0a0b8;
        text-align: center;
        font-size: 1.1rem;
        font-weight: 300;
        margin-top: -10px;
        margin-bottom: 30px;
    }

    /* Card styling */
    .result-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px;
        margin: 12px 0;
        backdrop-filter: blur(10px);
    }

    .defect-name {
        font-size: 1.8rem;
        font-weight: 700;
        color: #e94560;
        margin-bottom: 4px;
    }

    .confidence-value {
        font-size: 1.2rem;
        font-weight: 500;
        color: #4ecca3;
    }

    .severity-badge {
        display: inline-block;
        padding: 4px 16px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-top: 8px;
    }

    .severity-high {
        background: rgba(233, 69, 96, 0.2);
        color: #e94560;
        border: 1px solid #e94560;
    }

    .severity-medium {
        background: rgba(255, 183, 77, 0.2);
        color: #ffb74d;
        border: 1px solid #ffb74d;
    }

    .severity-low {
        background: rgba(78, 204, 163, 0.2);
        color: #4ecca3;
        border: 1px solid #4ecca3;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(15, 15, 26, 0.95);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }

    /* Progress bars */
    .stProgress > div > div {
        background: linear-gradient(90deg, #e94560, #0f3460);
    }

    /* Upload area */
    [data-testid="stFileUploader"] {
        border: 2px dashed rgba(233, 69, 96, 0.3);
        border-radius: 16px;
        padding: 10px;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 16px;
    }
</style>
""", unsafe_allow_html=True)

# === ImageNet normalization (must match training) ===
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# === Defect metadata ===
DEFECT_INFO = {
    "Crazing": {
        "description": "Fine web-like surface cracks caused by thermal fatigue or improper cooling during the rolling process.",
        "severity": "medium",
        "action": "Inspect cooling systems. May affect fatigue life under cyclic loading. Consider surface treatment.",
    },
    "Inclusion": {
        "description": "Foreign material (slag, oxide, or refractory) trapped within the steel surface during casting.",
        "severity": "high",
        "action": "Reject for critical structural applications. Inclusions are stress concentrators and can initiate fracture.",
    },
    "Patches": {
        "description": "Irregular smooth or rough surface regions caused by uneven roll pressure or temperature distribution.",
        "severity": "low",
        "action": "Cosmetic defect in most cases. Acceptable for structural use. Monitor roll alignment.",
    },
    "Pitted_Surface": {
        "description": "Small craters or holes on the surface from acid pickling over-exposure or localized corrosion.",
        "severity": "medium",
        "action": "Check pickling bath concentration and timing. Pitting reduces corrosion resistance in service.",
    },
    "Rolled-in_Scale": {
        "description": "Oxide scale pressed into the surface during the hot-rolling process due to inadequate descaling.",
        "severity": "high",
        "action": "Calibrate descaling jet pressure. Rolled-in scale creates surface discontinuities affecting coating adhesion.",
    },
    "Scratches": {
        "description": "Linear marks from mechanical contact with guides, rollers, or handling equipment.",
        "severity": "low",
        "action": "Inspect guide alignment and roller surfaces. Typically cosmetic unless deep enough to affect thickness tolerance.",
    },
}


@st.cache_resource
def load_model(checkpoint_path: str):
    """Load and cache the model so it's only loaded once."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model_from_checkpoint(checkpoint_path, device)
    return model, checkpoint, device


def preprocess_image(image: Image.Image, img_size: int = 224) -> torch.Tensor:
    """Apply the same transforms used during validation/testing."""
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    tensor = transform(image)
    return tensor.unsqueeze(0)  # Add batch dimension


def predict(model, image_tensor, class_names, device):
    """Run inference and return sorted class probabilities."""
    image_tensor = image_tensor.to(device)
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)[0]

    # Sort by confidence
    sorted_indices = torch.argsort(probabilities, descending=True)
    results = []
    for idx in sorted_indices:
        results.append({
            "class": class_names[idx.item()],
            "confidence": probabilities[idx].item() * 100.0,
        })

    return results


def get_severity_badge(severity: str) -> str:
    """Returns HTML badge for defect severity."""
    return f'<span class="severity-badge severity-{severity}">{severity.upper()} SEVERITY</span>'


# === Sidebar ===
with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    # Find available checkpoints
    ckpt_dir = Path("checkpoints")
    available_ckpts = list(ckpt_dir.glob("*.pth")) if ckpt_dir.exists() else []

    if available_ckpts:
        checkpoint_path = st.selectbox(
            "Model Checkpoint",
            options=[str(p) for p in available_ckpts],
            index=0,
        )
    else:
        checkpoint_path = st.text_input(
            "Checkpoint Path",
            value="checkpoints/best_model.pth",
            help="Train a model first: python -m src.train",
        )

    st.markdown("---")
    st.markdown("## 📋 Defect Classes")
    for cls_name, info in DEFECT_INFO.items():
        severity = info["severity"]
        icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}[severity]
        with st.expander(f"{icon} {cls_name.replace('_', ' ')}"):
            st.write(info["description"])
            st.caption(f"Severity: {severity.upper()}")

    st.markdown("---")
    st.markdown(
        "<p style='color:#666; font-size:0.8rem; text-align:center;'>"
        "Built with PyTorch & Streamlit<br>"
        "Dataset: NEU Surface Defect Database"
        "</p>",
        unsafe_allow_html=True,
    )

# === Main Content ===
st.markdown('<h1 class="main-header">🔩 Steel Defect Classifier</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">AI-powered surface defect detection for hot-rolled steel strips</p>',
    unsafe_allow_html=True,
)

# Upload area
col_upload, col_result = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown("### 📸 Upload Steel Surface Image")
    uploaded_file = st.file_uploader(
        "Upload a steel surface image (BMP, JPG, PNG)",
        type=["bmp", "jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)

with col_result:
    st.markdown("### 🔍 Analysis Results")

    if uploaded_file is not None:
        if not os.path.exists(checkpoint_path):
            st.error(
                f"Checkpoint `{checkpoint_path}` not found. "
                "Train a model first:\n```\npython -m src.train\n```"
            )
        else:
            with st.spinner("Analyzing surface defect..."):
                model, checkpoint, device = load_model(checkpoint_path)
                class_names = checkpoint["class_names"]

                image_tensor = preprocess_image(image)
                results = predict(model, image_tensor, class_names, device)

            # Top prediction
            top = results[0]
            defect_name = top["class"]
            confidence = top["confidence"]
            info = DEFECT_INFO.get(defect_name, {})
            severity = info.get("severity", "medium")

            st.markdown(
                f'<div class="result-card">'
                f'<div class="defect-name">{defect_name.replace("_", " ")}</div>'
                f'<div class="confidence-value">Confidence: {confidence:.1f}%</div>'
                f'{get_severity_badge(severity)}'
                f'</div>',
                unsafe_allow_html=True,
            )

            # Description and action
            if info:
                st.markdown(f"**What is this?** {info.get('description', '')}")
                st.info(f"🔧 **Recommended Action:** {info.get('action', '')}")

            # Confidence bar chart for all classes
            st.markdown("#### Class Probabilities")
            for r in results:
                cls_display = r["class"].replace("_", " ")
                conf = r["confidence"]
                st.progress(conf / 100.0, text=f"{cls_display}: {conf:.1f}%")

    else:
        st.markdown(
            '<div class="result-card" style="text-align:center; padding:60px 24px;">'
            '<p style="color:#666; font-size:1.1rem;">Upload a steel surface image to begin analysis</p>'
            "</div>",
            unsafe_allow_html=True,
        )
