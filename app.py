"""
NeuroAI — Streamlit-based Neurological Diagnosis App
Multimodal diagnosis: Alzheimer's (MRI + Clinical) | Parkinson's (MRI + Voice)
"""

import os, io, json, base64, pickle, warnings, tempfile
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from datetime import date
from torchvision import models, transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import cv2
import streamlit as st
import shap

try:
    import librosa
    import librosa.display
except ImportError:
    st.warning("⚠️ librosa not installed. Install with: pip install librosa")
    librosa = None


# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS & CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

AD_MRI_CLASSES  = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']
PD_MRI_CLASSES  = ['Normal', "Parkinson's"]
AD_TAB_CLASSES  = ['Normal (CN)', 'Alzheimer (AD)']
PD_TAB_CLASSES  = ['Healthy', "Parkinson's"]
UNIFIED_CLASSES = ['Normal', "Alzheimer's", "Parkinson's"]

EMBED_DIM = 128
MODELS_DIR = Path(os.environ.get('MODELS_DIR', './models'))

# Image transformations
VAL_TF = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

# Spectrogram transform (for Parkinson's voice)
VAL_TF_SPEC = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL CLASSES
# ═══════════════════════════════════════════════════════════════════════════════

class VoiceEncoder(nn.Module):
    def __init__(self, input_dim, embed_dim=128, num_classes=2, dropout=0.3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 128),       nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, embed_dim), nn.BatchNorm1d(embed_dim), nn.ReLU(),
        )
        self.classifier = nn.Sequential(nn.Dropout(dropout/2), nn.Linear(embed_dim, num_classes))

    def forward(self, x, return_embedding=False):
        emb    = self.encoder(x)
        logits = self.classifier(emb)
        return (logits, emb) if return_embedding else logits

    def get_embedding(self, x):
        return self.encoder(x)


class MRIEncoder(nn.Module):
    def __init__(self, num_classes, embed_dim=128):
        super().__init__()
        base = models.resnet18(weights=None)
        orig_weight = base.conv1.weight.data
        base.conv1  = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        base.conv1.weight.data = orig_weight.mean(dim=1, keepdim=True)
        self.backbone   = nn.Sequential(*list(base.children())[:-1])
        self.embed_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, embed_dim), nn.BatchNorm1d(embed_dim), nn.ReLU(),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(embed_dim, num_classes))
        self._features  = None
        self._grads     = None
        self.layer4     = list(base.children())[7]
        self.layer4.register_forward_hook(self._save_features)
        self.layer4.register_full_backward_hook(self._save_grads)

    def _save_features(self, m, i, o): self._features = o
    def _save_grads(self, m, gi, go):  self._grads = go[0]

    def forward(self, x, return_embedding=False):
        feat      = self.backbone(x)
        embedding = self.embed_head(feat)
        logits    = self.classifier(embedding)
        return (logits, embedding) if return_embedding else logits

    def get_embedding(self, x):
        return self.embed_head(self.backbone(x))

    def grad_cam(self, x, class_idx=None):
        self.eval()
        x      = x.clone().requires_grad_(True)
        logits = self.forward(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()
        self.zero_grad()
        logits[0, class_idx].backward()
        weights = self._grads.mean(dim=[2,3], keepdim=True)
        cam     = (weights * self._features).sum(dim=1, keepdim=True)
        cam     = F.relu(cam).squeeze().detach().cpu().numpy()
        cam     = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx


class FusionGate(nn.Module):
    def __init__(self, embed_dim=128, num_classes=3, dropout=0.3):
        super().__init__()
        self.attention  = nn.Sequential(
            nn.Linear(embed_dim*2, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 2), nn.Softmax(dim=1)
        )
        self.mri_proj   = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.BatchNorm1d(embed_dim), nn.ReLU())
        self.tab_proj   = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.BatchNorm1d(embed_dim), nn.ReLU())
        self.fusion_mlp = nn.Sequential(
            nn.Linear(embed_dim*2, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128),         nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout/2),
            nn.Linear(128, num_classes)
        )

    def forward(self, emb_mri, emb_other, return_weights=False, modality_dropout=0.0):
        mri_p    = self.mri_proj(emb_mri)
        tab_p    = self.tab_proj(emb_other)
        combined = torch.cat([emb_mri, emb_other], dim=1)
        weights  = self.attention(combined)
        fused    = torch.cat([mri_p, tab_p], dim=1)
        logits   = self.fusion_mlp(fused)
        return (logits, weights) if return_weights else logits


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING (cached)
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def load_models():
    """Load all pre-trained models from .pth files."""
    with open(MODELS_DIR / 'encoders_config.json') as f:
        cfg = json.load(f)

    ad_encoder     = VoiceEncoder(cfg['ad_input_dim'], EMBED_DIM).to(DEVICE)
    pd_spec_encoder = MRIEncoder(num_classes=2, embed_dim=EMBED_DIM).to(DEVICE)  # CNN for spectrograms
    ad_mri_encoder = MRIEncoder(num_classes=4, embed_dim=EMBED_DIM).to(DEVICE)
    pd_mri_encoder = MRIEncoder(num_classes=2, embed_dim=EMBED_DIM).to(DEVICE)
    fusion_model   = FusionGate(embed_dim=EMBED_DIM, num_classes=3).to(DEVICE)

    ad_encoder.load_state_dict(torch.load(MODELS_DIR/'ad_encoder_final.pth',     map_location=DEVICE))
    pd_spec_encoder.load_state_dict(torch.load(MODELS_DIR/'pd_spec_encoder_final.pth', map_location=DEVICE))
    ad_mri_encoder.load_state_dict(torch.load(MODELS_DIR/'ad_mri_encoder_final.pth', map_location=DEVICE))
    pd_mri_encoder.load_state_dict(torch.load(MODELS_DIR/'pd_mri_encoder_final.pth', map_location=DEVICE))
    fusion_model.load_state_dict(torch.load(MODELS_DIR/'fusion_model_final.pth', map_location=DEVICE))

    for m in [ad_encoder, pd_spec_encoder, ad_mri_encoder, pd_mri_encoder, fusion_model]:
        m.eval()

    with open(MODELS_DIR/'ad_scaler.pkl','rb') as f: ad_scaler = pickle.load(f)
    with open(MODELS_DIR/'ad_feat_cols.pkl','rb') as f: ad_feat_cols = pickle.load(f)

    return ad_encoder, pd_spec_encoder, ad_mri_encoder, pd_mri_encoder, fusion_model, ad_scaler, ad_feat_cols


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def wav_to_melspec(wav_path, n_mels=128, duration=3.0, sr_target=8000):
    """
    Convert WAV file to mel-spectrogram PIL Image.
    Returns: PIL Image of mel-spectrogram
    """
    if librosa is None:
        raise ImportError("librosa is required for WAV processing")
    
    # Load audio
    y, sr = librosa.load(wav_path, sr=sr_target, mono=True, duration=duration)
    
    # Pad if shorter than duration
    target_len = int(sr_target * duration)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    
    # Compute mel-spectrogram
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr_target,
        n_mels=n_mels,
        fmax=4000,
        n_fft=512,
        hop_length=128
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    # Convert to image
    fig, ax = plt.subplots(figsize=(2.24, 2.24), dpi=100)
    ax.imshow(mel_db, aspect='auto', origin='lower', cmap='magma', vmin=-80, vmax=0)
    ax.axis('off')
    
    # Save to PIL Image
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    buf.seek(0)
    spec_img = Image.open(buf).convert('RGB')
    plt.close(fig)
    
    return spec_img


def overlay_gradcam(original_pil, cam_map):
    """Overlay Grad-CAM heatmap on original brain scan."""
    orig        = np.array(original_pil.convert('RGB').resize((224, 224)))
    cam_resized = cv2.resize(cam_map, (224, 224))
    heatmap     = (cm.jet(cam_resized)[:, :, :3] * 255).astype(np.uint8)
    overlay     = (0.5 * orig + 0.5 * heatmap).astype(np.uint8)
    return Image.fromarray(overlay)


def compute_shap_values(model, features_tensor, feat_cols, device):
    """Compute SHAP feature importance using gradient-based method."""
    features_tensor = features_tensor.clone().detach().requires_grad_(True)
    
    with torch.enable_grad():
        output = model(features_tensor)
        if isinstance(output, tuple):
            output = output[0]
        
        pred_class = output.argmax(dim=1).item()
        output[0, pred_class].backward()
        gradients = features_tensor.grad.abs().detach().cpu().numpy().flatten()
    
    importance = gradients / (gradients.sum() + 1e-8)
    return importance, pred_class


def run_inference(disease, mri_file, secondary_input, models_dict):
    """Run multimodal inference on MRI + clinical/spectrogram data."""
    ad_encoder, pd_spec_encoder, ad_mri_encoder, pd_mri_encoder, fusion_model, ad_scaler, ad_feat_cols = models_dict

    if disease == 'alzheimer':
        mri_enc = ad_mri_encoder; sec_enc = ad_encoder
        scaler  = ad_scaler;      feat_cols = ad_feat_cols
        mri_cls = AD_MRI_CLASSES; sec_cls   = AD_TAB_CLASSES
        sec_type = 'tabular'
    else:
        mri_enc = pd_mri_encoder; sec_enc = pd_spec_encoder
        scaler  = None;           feat_cols = None
        mri_cls = PD_MRI_CLASSES; sec_cls   = PD_TAB_CLASSES
        sec_type = 'spectrogram'

    # MRI Inference
    orig_img   = Image.open(mri_file).convert('RGB')
    mri_tensor = VAL_TF(orig_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        mri_logits = mri_enc(mri_tensor)
        mri_probs  = F.softmax(mri_logits, dim=1).squeeze().cpu().numpy()
        mri_emb    = mri_enc.get_embedding(mri_tensor)
    mri_pred_idx = int(np.argmax(mri_probs))
    cam_map, _   = mri_enc.grad_cam(mri_tensor, class_idx=mri_pred_idx)
    cam_img      = overlay_gradcam(orig_img, cam_map)

    # Initialize spectrogram-related variables
    spec_img = None
    spec_cam_img = None
    
    # Secondary modality inference (clinical tabular OR spectrogram)
    if sec_type == 'tabular':
        # Alzheimer's: Clinical features
        tab_vec    = np.array([secondary_input[c] for c in feat_cols], dtype=np.float32).reshape(1,-1)
        tab_scaled = scaler.transform(tab_vec)
        sec_tensor = torch.tensor(tab_scaled, dtype=torch.float32).to(DEVICE)
        shap_importance, _ = compute_shap_values(sec_enc, sec_tensor, feat_cols, DEVICE)
        top_indices = np.argsort(shap_importance)[-10:][::-1]
        top_features = [feat_cols[i] for i in top_indices]
        top_importance = shap_importance[top_indices]
    else:
        # Parkinson's: Convert WAV to spectrogram, then process
        # secondary_input is a file-like object (UploadedFile) or file path
        wav_bytes = secondary_input.getvalue() if hasattr(secondary_input, 'getvalue') else None
        
        # Save to temporary file if it's an UploadedFile
        if wav_bytes:
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                tmp.write(wav_bytes)
                wav_path = tmp.name
        else:
            wav_path = str(secondary_input)
        
        # Convert WAV to mel-spectrogram
        spec_img = wav_to_melspec(wav_path)
        sec_tensor = VAL_TF_SPEC(spec_img).unsqueeze(0).to(DEVICE)
        top_features = []  # No feature importance for spectrograms
        top_importance = np.array([])

    with torch.no_grad():
        sec_logits = sec_enc(sec_tensor)
        sec_probs  = F.softmax(sec_logits, dim=1).squeeze().cpu().numpy()
        sec_emb    = sec_enc.get_embedding(sec_tensor)
    sec_pred_idx = int(np.argmax(sec_probs))
    
    # Grad-CAM for spectrogram (Parkinson's only)
    if disease == 'parkinson' and spec_img is not None:
        spec_cam_map, _ = sec_enc.grad_cam(sec_tensor, class_idx=sec_pred_idx)
        spec_cam_img = overlay_gradcam(spec_img, spec_cam_map)

    # Fusion Inference
    with torch.no_grad():
        fused_logits, attn_w = fusion_model(mri_emb, sec_emb, return_weights=True)
        fused_probs = F.softmax(fused_logits, dim=1).squeeze().cpu().numpy()
    attn_w = attn_w.squeeze().cpu().numpy()

    return {
        'final_prediction' : UNIFIED_CLASSES[int(np.argmax(fused_probs))],
        'confidence'       : float(fused_probs.max()),
        'per_class_probs'  : dict(zip(UNIFIED_CLASSES, fused_probs.tolist())),
        'mri_prediction'   : mri_cls[mri_pred_idx],
        'mri_probs'        : dict(zip(mri_cls, mri_probs.tolist())),
        'secondary_prediction': sec_cls[sec_pred_idx],
        'secondary_probs'  : dict(zip(sec_cls, sec_probs.tolist())),
        'mri_weight'       : float(attn_w[0]),
        'secondary_weight' : float(attn_w[1]),
        'cam_image'        : cam_img,
        'orig_image'       : orig_img.resize((224, 224)),
        'spec_cam_image'   : spec_cam_img,  # Spectrogram CAM (Parkinson's only)
        'spec_orig_image'  : spec_img,      # Original spectrogram (Parkinson's only)
        'shap_features'    : top_features,
        'shap_importance'  : top_importance,
        'secondary_type'   : sec_type,
    }


def generate_report(result, disease, patient_id='P-001'):
    """Generate clinical report with LLM or template fallback."""
    api_key = os.environ.get('GROQ_API_KEY','')
    sec_label = 'Clinical' if disease == 'alzheimer' else 'Voice Recording'
    pred, conf = result['final_prediction'], result['confidence']
    mri_w, sec_w = result['mri_weight'], result['secondary_weight']

    if api_key:
        try:
            from groq import Groq
            client = Groq(api_key=api_key)
            prompt = f"""You are a senior neurologist reviewing an AI-assisted multimodal diagnostic report.

Patient ID: {patient_id} | Disease Focus: {disease.capitalize()}

AI Model Outputs:
- Final Diagnosis: {pred} (confidence {conf:.1%})
- MRI Sub-model: {result['mri_prediction']} | Probs: {json.dumps({k:f'{v:.1%}' for k,v in result['mri_probs'].items()})}
- {sec_label} Sub-model: {result['secondary_prediction']} | Probs: {json.dumps({k:f'{v:.1%}' for k,v in result['secondary_probs'].items()})}
- Fusion Probs: {json.dumps({k:f'{v:.1%}' for k,v in result['per_class_probs'].items()})}
- Attention: MRI {mri_w:.1%} | {sec_label} {sec_w:.1%}

Write a concise structured clinical report with sections:
1. Primary Diagnosis & Summary
2. MRI Findings
3. {sec_label} Biomarker Analysis
4. Fusion Rationale
5. Clinical Recommendations
6. Disclaimer

Be medically precise. Flag this is AI-assisted."""

            resp = client.chat.completions.create(
                model    = 'llama-3.3-70b-versatile',
                messages = [
                    {'role':'system','content':'You are an expert neurologist.'},
                    {'role':'user',  'content': prompt}
                ],
                max_tokens=1500, temperature=0.3,
            )
            return resp.choices[0].message.content
        except Exception as e:
            st.warning(f"Groq API failed: {e}. Using template instead.")

    # Template fallback
    rec = ('Routine screening annually.' if pred == 'Normal' else
           'Urgent specialist referral recommended.')
    return f"""## NeuroAI Clinical Report
**Patient**: {patient_id} | **Date**: {date.today()} | **Diagnosis**: {pred}

### 1. Primary Diagnosis
**{pred}** with {conf:.1%} confidence.

### 2. MRI Findings
MRI sub-model predicted **{result['mri_prediction']}**.
Grad-CAM highlights the brain regions most influential in this prediction.

### 3. {sec_label} Biomarker Analysis
{sec_label} sub-model predicted **{result['secondary_prediction']}**.

### 4. Fusion Rationale
Attention gate assigned **{mri_w:.1%}** weight to MRI and **{sec_w:.1%}** to {sec_label} data.

### 5. Clinical Recommendations
{rec}

### 6. Disclaimer
⚠️ This is an experimental AI system. NOT validated for clinical use.
All findings must be reviewed by a licensed neurologist."""


# ═══════════════════════════════════════════════════════════════════════════════
# STREAMLIT UI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    st.set_page_config(page_title="NeuroAI Diagnosis", layout="wide", initial_sidebar_state="expanded")
    
    # Header
    st.markdown("# 🧠 NeuroAI — Neurological Diagnosis")
    st.markdown("Multimodal AI-assisted diagnosis using MRI + clinical/voice biomarkers")
    st.divider()

    # Load models
    models_dict = load_models()
    ad_encoder, pd_spec_encoder, ad_mri_encoder, pd_mri_encoder, fusion_model, ad_scaler, ad_feat_cols = models_dict

    # Sidebar parameters
    with st.sidebar:
        st.header("⚙️ Patient & Configuration")
        disease = st.selectbox("Disease", ["alzheimer", "parkinson"], format_func=lambda x: "Alzheimer's Disease" if x == "alzheimer" else "Parkinson's Disease")
        patient_id = st.text_input("Patient ID", value="P-001")
        
        if disease == "alzheimer":
            feat_cols = ad_feat_cols
            tab_label = "Clinical"
            st.write(f"**{tab_label} Features**: {len(feat_cols)}")
        else:
            tab_label = "Voice Recording"

    # Main content
    col1, col2 = st.columns([1, 1.5], gap="large")

    with col1:
        st.subheader("📤 Upload & Inputs")
        
        # MRI image upload
        mri_file = st.file_uploader("MRI Brain Scan (PNG/JPG)", type=["png", "jpg", "jpeg"])
        
        if mri_file:
            mri_img = Image.open(mri_file).convert('RGB')
            st.image(mri_img, caption="Uploaded MRI Scan")
        

    with col2:
        if disease == "alzheimer":
            st.subheader("📊 Clinical Features")
            
            # Feature input method selection
            input_method = st.radio(
                "Input method",
                ["CSV Upload", "Demo Data", "Manual Input"],
                horizontal=True,
                label_visibility="collapsed"
            )
            
            feature_values = {}
            
            if input_method == "CSV Upload":
                csv_file = st.file_uploader(
                    f"Upload CSV with {len(feat_cols)} {tab_label} features",
                    type="csv",
                    key="feature_csv"
                )
                if csv_file:
                    try:
                        df = pd.read_csv(csv_file)
                        st.success(f"✅ Loaded {len(df)} row(s)")
                        
                        # Use first row if multiple
                        selected_row = 0
                        if len(df) > 1:
                            selected_row = st.selectbox("Select patient row", range(len(df)), key="row_select")
                        
                        # Extract features in correct order
                        for feat in feat_cols:
                            if feat in df.columns:
                                feature_values[feat] = float(df.iloc[selected_row][feat])
                            else:
                                st.warning(f"⚠️ Missing column: {feat}")
                        
                        st.info(f"✨ Loaded {len(feature_values)}/{len(feat_cols)} features from CSV")
                    except Exception as e:
                        st.error(f"❌ CSV error: {e}")
            
            elif input_method == "Demo Data":
                # Generate realistic synthetic data
                np.random.seed(42)
                # Clinical features - reasonable ranges
                for feat in feat_cols:
                    min_val, max_val = 0.0, 100.0
                    if "age" in feat.lower():
                        feature_values[feat] = np.random.uniform(50, 85)
                    elif "mmse" in feat.lower() or "moca" in feat.lower():
                        feature_values[feat] = np.random.uniform(15, 30)
                    elif "adl" in feat.lower():
                        feature_values[feat] = np.random.uniform(15, 26)
                    elif "apoe" in feat.lower():
                        feature_values[feat] = np.random.choice([0, 1, 2])
                    else:
                        feature_values[feat] = np.random.uniform(min_val, max_val)
                
                st.success(f"✅ Generated {len(feature_values)} demo features")
                
                # Show demo values in expandable section
                with st.expander(f"👀 View generated values ({len(feature_values)} features)"):
                    demo_df = pd.DataFrame({
                        'Feature': list(feature_values.keys()),
                        'Value': list(feature_values.values())
                    })
                    st.dataframe(demo_df, hide_index=True)
            
            else:  # Manual Input
                st.info(f"📝 Enter {len(feat_cols)} {tab_label} feature values")
                cols = st.columns(3)
                for idx, feat in enumerate(feat_cols):
                    col = cols[idx % 3]
                    with col:
                        feature_values[feat] = st.number_input(
                            label=feat,
                            value=0.0,
                            format="%.3f",
                            key=f"feat_{feat}"
                        )
        
        else:  # Parkinson's
            st.subheader("🎙️ Voice Recording")
            
            wav_file = st.file_uploader(
                "Upload voice recording (WAV)",
                type=["wav"],
                key="wav_upload"
            )
            
            feature_values = wav_file  # For PD, this is the WAV file
            
            if wav_file:
                if librosa is not None:
                    # Show a preview of the spectrogram
                    with st.spinner("🔄 Generating mel-spectrogram..."):
                        spec_img = wav_to_melspec(wav_file)
                        st.image(spec_img, caption="Mel-Spectrogram Preview", width=300)
                else:
                    st.warning("⚠️ librosa not available for spectrogram preview")

    st.divider()

    # Run diagnosis button
    if st.button("🔍 Run Diagnosis", type="primary"):
        if not mri_file:
            st.error("❌ Please upload an MRI image first")
        elif disease == 'alzheimer' and not feature_values:
            st.error("❌ Please provide clinical features")
        elif disease == 'parkinson' and not feature_values:
            st.error("❌ Please upload a voice recording (WAV file)")
        else:
            with st.spinner("🔄 Running inference... (MRI + Secondary Modality + Fusion)"):
                result = run_inference(disease, mri_file, feature_values, models_dict)
            
            st.success("✅ Diagnosis complete!")
            st.divider()

            # Results display
            st.subheader("📋 Diagnosis Results")

            # Key metrics
            res_col1, res_col2 = st.columns(2)
            with res_col1:
                st.metric("🎯 Final Diagnosis", result['final_prediction'])
            with res_col2:
                confidence = result['confidence']
                if confidence < 0.60:
                    st.metric("⚠️ Confidence", f"{confidence:.1%}", delta="LOW - Verify with specialist")
                else:
                    st.metric("📈 Confidence", f"{confidence:.1%}")

            st.divider()

            # Visualizations
            if disease == 'alzheimer':
                # Alzheimer's: MRI and MRI Grad-CAM
                viz1, viz2, viz3 = st.columns(3)

                with viz1:
                    st.subheader("Original MRI")
                    st.image(result['orig_image'])

                with viz2:
                    st.subheader("MRI Grad-CAM")
                    st.image(result['cam_image'])

                with viz3:
                    st.subheader("Fusion Probabilities")
                    fig, ax = plt.subplots(figsize=(6, 4))
                    probs = result['per_class_probs']
                    colors = ['#00e5a0', '#ff4d6d', '#ff9f43']
                    bars = ax.barh(list(probs.keys()), list(probs.values()), color=colors[:len(probs)])
                    ax.set_xlim(0, 1)
                    ax.set_xlabel("Probability")
                    ax.set_title("Final Prediction Probabilities")
                    for i, v in enumerate(probs.values()):
                        ax.text(v + 0.02, i, f'{v:.1%}', va='center')
                    st.pyplot(fig)
            else:
                # Parkinson's: Show MRI Grad-CAM, Spectrogram Grad-CAM, and Fusion Probabilities in one row
                viz1, viz2, viz3 = st.columns(3)

                with viz1:
                    st.subheader("MRI Grad-CAM")
                    st.image(result['cam_image'])

                with viz2:
                    st.subheader("Spectrogram Grad-CAM")
                    if result['spec_cam_image'] is not None:
                        st.image(result['spec_cam_image'])
                    else:
                        st.warning("⚠️ Unavailable")

                with viz3:
                    st.subheader("Fusion Probabilities")
                    fig, ax = plt.subplots(figsize=(6, 4))
                    probs = result['per_class_probs']
                    colors = ['#00e5a0', '#ff4d6d', '#ff9f43']
                    bars = ax.barh(list(probs.keys()), list(probs.values()), color=colors[:len(probs)])
                    ax.set_xlim(0, 1)
                    ax.set_xlabel("Probability")
                    ax.set_title("Final Prediction Probabilities")
                    for i, v in enumerate(probs.values()):
                        ax.text(v + 0.02, i, f'{v:.1%}', va='center')
                    st.pyplot(fig)

            st.divider()

            # Debug Information (for domain shift diagnosis)
            with st.expander("🔍 Debug Info - Sub-model Predictions"):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.write("**MRI Sub-model**")
                    st.json(result['mri_probs'])
                
                with col2:
                    sec_label = 'Clinical' if disease == 'alzheimer' else 'Voice Recording'
                    st.write(f"**{sec_label} Sub-model**")
                    st.json(result['secondary_probs'])
                
                with col3:
                    st.write("**Fusion (Final)**")
                    st.json(result['per_class_probs'])
                
                st.info("""
                💡 **Interpretation:**
                - If one sub-model strongly disagrees → domain shift detected
                - If both agree but wrong → model bias or training data issue
                - Low confidence across all → data is very different from training
                """)

            st.divider()
            
            # Feature importance (only for Alzheimer's clinical features)
            if disease == 'alzheimer' and result['shap_features']:
                st.subheader("🔬 Top 10 Most Important Features (SHAP)")
                fig, ax = plt.subplots(figsize=(8, 5))
                shap_features = result['shap_features']
                shap_importance = result['shap_importance']
                colors_shap = plt.cm.RdYlGn(np.linspace(0.3, 0.7, len(shap_features)))
                bars = ax.barh(range(len(shap_features)), shap_importance, color=colors_shap)
                ax.set_yticks(range(len(shap_features)))
                ax.set_yticklabels(shap_features, fontsize=10)
                ax.set_xlabel("Feature Importance (SHAP)", fontsize=11)
                ax.set_title(f"Clinical Feature Importance for Diagnosis", fontsize=12, fontweight='bold')
                ax.invert_yaxis()
                for i, v in enumerate(shap_importance):
                    ax.text(v + 0.002, i, f'{v:.3f}', va='center', fontsize=9)
                plt.tight_layout()
                st.pyplot(fig)
                st.divider()

            st.divider()

            # Clinical Report
            st.subheader("📑 Clinical Report")
            report = generate_report(result, disease, patient_id)
            st.markdown(report)

            # Download report
            st.download_button(
                label="📥 Download Report as Text",
                data=report,
                file_name=f"neuroai_report_{patient_id}_{date.today()}.txt",
                mime="text/plain"
            )

    # Info section
    with st.expander("ℹ️ About NeuroAI"):
        st.markdown("""
        **NeuroAI** is a multimodal deep learning system for neurological diagnosis:
        
        - **Alzheimer's**: MRI brain scans + clinical blood biomarkers
        - **Parkinson's**: MRI brain scans + voice spectrogram (mel-spectrograms from speech)
        
        ### Architecture
        - **MRI Encoder**: ResNet18 (grayscale) → 128-dim embedding
        - **Clinical Encoder**: Dense MLP network → 128-dim embedding
        - **Voice Encoder**: ResNet18 (spectrogram images) → 128-dim embedding
        - **Fusion Gate**: Attention-weighted fusion → final diagnosis
        - **Explainability**: Grad-CAM for MRI & spectrograms, SHAP for clinical features
        
        ### Important
        ⚠️ **Research use only.** Not a certified medical device.
        All results must be reviewed by a licensed neurologist.
        """)

    with st.expander("⚙️ Device & Performance"):
        st.write(f"**Compute Device**: {DEVICE}")
        st.write(f"**Embed Dimension**: {EMBED_DIM}")
        st.write(f"**Models Directory**: {MODELS_DIR}")


if __name__ == "__main__":
    main()
