# 🧠 NeuroAI — Multimodal Neurological Diagnosis System

A Streamlit-based AI system for multimodal diagnosis of **Alzheimer's Disease** and **Parkinson's Disease** using MRI brain scans combined with clinical biomarkers or voice spectrograms.

---

## 📋 Features

### Alzheimer's Disease Diagnosis
- **MRI Analysis**: ResNet18-based encoder with Grad-CAM explainability
- **Clinical Biomarkers**: Tabular clinical features with SHAP feature importance
- **Multimodal Fusion**: Attention-weighted fusion of MRI and clinical modalities
- **Interpretability**: Grad-CAM heatmaps + SHAP values for top 10 clinical features

### Parkinson's Disease Diagnosis
- **MRI Analysis**: ResNet18-based encoder with Grad-CAM explainability
- **Voice Analysis**: Mel-spectrogram encoder with Grad-CAM visualization
- **Multimodal Fusion**: Attention-weighted fusion of MRI and voice modalities
- **Interpretability**: Dual Grad-CAM visualizations for both modalities

### Additional Capabilities
- **Real-time Inference**: Fast GPU-accelerated predictions
- **AI-Generated Reports**: LLM-powered clinical reports (via Groq API)
- **Multi-modal Analysis**: Side-by-side visualization of all modalities
- **Debug Information**: Sub-model predictions & attention weights

---

## 🚀 Installation

### Prerequisites
- Python 3.8+
- CUDA 11.0+ (optional, for GPU acceleration)

### Setup

1. **Clone or download** the project directory

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download pre-trained models** into the `models/` directory:
   ```
   models/
   ├── ad_encoder_final.pth
   ├── ad_mri_encoder_final.pth
   ├── pd_mri_encoder_final.pth
   ├── pd_spec_encoder_final.pth
   ├── fusion_model_final.pth
   ├── encoders_config.json
   ├── ad_scaler.pkl
   └── ad_feat_cols.pkl
   ```

4. **Set environment variables** (optional):
   ```bash
   export MODELS_DIR=./models
   export GROQ_API_KEY=your_groq_api_key_here
   ```

---

## 📖 Usage

### Run the Streamlit App
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### Workflow

#### For Alzheimer's Disease:
1. Select **"Alzheimer's Disease"** from the sidebar
2. **Upload MRI Scan** (PNG/JPG)
3. **Provide Clinical Features** via:
   - CSV upload (must contain required clinical feature columns)
   - Demo data (auto-generated realistic values)
   - Manual input (enter values in form)
4. Click **"Run Diagnosis"** to get predictions

#### For Parkinson's Disease:
1. Select **"Parkinson's Disease"** from the sidebar
2. **Upload MRI Scan** (PNG/JPG)
3. **Upload Voice Recording** (WAV file)
4. Click **"Run Diagnosis"** to get predictions

---

## 📊 Data Formats

### MRI Input
- **Format**: PNG, JPG, JPEG
- **Size**: Any size (will be resized to 224×224)
- **Type**: Grayscale brain MRI scans

### Alzheimer's Clinical Features
- **Format**: CSV or manual input
- **Required**: All clinical feature columns specified in `ad_feat_cols.pkl`
- **Examples**: Age, MMSE score, MOCA score, ADL score, APOE status, etc.

### Parkinson's Voice Recording
- **Format**: WAV
- **Sample Rate**: Any (resampled to 8000 Hz internally)
- **Duration**: Minimum 1 second (up to 3 seconds captured)
- **Processing**: Converted to mel-spectrogram (128 bins, 4 kHz max frequency)

---

## 🏗️ Model Architecture

```
Alzheimer's Pipeline:
  MRI → ResNet18 → 128-dim embedding ─┐
                                       ├─ Attention Gate ─ Fusion MLPi → Diagnosis
  Clinical → Dense MLP → 128-dim embedding ─┘
                         ↓
                    SHAP Analysis (top 10 features)

Parkinson's Pipeline:
  MRI → ResNet18 → 128-dim embedding ─┐
                                       ├─ Attention Gate ─ Fusion MLP → Diagnosis
  Spectrogram → ResNet18 → 128-dim embedding ─┘
                ↓                         ↓
              Grad-CAM                 Grad-CAM
```

### Key Components
- **MRI Encoder**: ResNet18 (1-channel input) with Grad-CAM hooks
- **Voice Encoder**: ResNet18 (mel-spectrogram images) with Grad-CAM
- **Clinical Encoder**: 3-layer MLP with batch normalization
- **Fusion Gate**: Attention-weighted multimodal fusion with 2 sub-models
- **Explainability**: Grad-CAM (visual), SHAP (tabular)

---

## 🔍 Interpretability Features

### Grad-CAM Visualization
- Highlights brain regions (MRI) or frequency bands (spectrograms) most influential in diagnosis
- Available for both Alzheimer's and Parkinson's modalities
- Red = high influence, Blue = low influence

### SHAP Feature Importance (Alzheimer's Only)
- Shows which clinical features drove the prediction
- Displays top 10 most important features
- Based on gradient-based SHAP approximation

### Attention Weights
- Shows how much the fusion model weighted MRI vs. secondary modality
- Useful for understanding disagreement between modalities

---

## ⚠️ Important Disclaimers

🚨 **This is a research prototype, NOT a certified medical device.**

- ❌ **NOT validated for clinical use**
- ❌ **NOT approved by FDA or regulatory bodies**
- ❌ **NOT a replacement for professional medical evaluation**
- ✅ **All results MUST be reviewed by a licensed neurologist**

**Use only for:**
- Research purposes
- Educational demonstrations
- Development and testing

---

## 📦 Dependencies

See `requirements.txt` for all packages. Key dependencies:
- **PyTorch**: Model inference & Grad-CAM computation
- **Streamlit**: Web interface
- **librosa**: Audio processing & mel-spectrogram generation
- **OpenCV**: Image manipulation
- **Groq**: LLM-powered clinical report generation
- **Matplotlib**: Visualization

---

## 🔧 Configuration

### Custom Models Directory
```bash
export MODELS_DIR=/path/to/your/models
```

### Disable Groq Reports (offline mode)
If `GROQ_API_KEY` is not set, the app will fall back to template-based reports.

### Device Selection
- Automatically uses GPU if CUDA is available
- Falls back to CPU otherwise
- Check "Device & Performance" section in app for current device

---

## 📁 Project Structure

```
Total/
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── models/                   # Pre-trained model files
│   ├── ad_encoder_final.pth
│   ├── ad_mri_encoder_final.pth
│   ├── pd_mri_encoder_final.pth
│   ├── pd_spec_encoder_final.pth
│   ├── fusion_model_final.pth
│   ├── encoders_config.json
│   ├── ad_scaler.pkl
│   └── ad_feat_cols.pkl

```
---

