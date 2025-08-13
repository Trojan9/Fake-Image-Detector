# ===== GOOGLE COLAB DEPLOYMENT SCRIPT - WORKING VERSIONS =====
# Run this in Google Colab to deploy to Hugging Face Spaces

# 2. Setup authentication and variables
from huggingface_hub import login, upload_file, create_repo
import os
import shutil

# REPLACE THIS WITH YOUR ACTUAL TOKEN FROM https://huggingface.co/settings/tokens
HF_TOKEN = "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"  # Replace with your actual token starting with "hf_"
HF_USERNAME = "Trojan9"
SPACE_NAME = "fake-media-detector"
REPO_ID = f"{HF_USERNAME}/{SPACE_NAME}"

# Login to HF using token
print("🔐 Logging in to Hugging Face...")
login(token=HF_TOKEN)
print("✅ Logged in successfully!")

# 3. Define your model path
MODEL_PATH = "/content/drive/MyDrive/fakeImageDetect/models/efficientnet_b0_final_20250706_215431.pth"

# 4. Create deployment files
print("📝 Creating deployment files with latest versions...")

# Note: Using Gradio 5.42.0 and Python 3.12.0 for latest features and performance

# Create app.py - FIXED VERSION WITHOUT CONFIDENCE DISPLAY
app_code = '''import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import gradio as gr
import cv2
import numpy as np
from typing import Tuple
import traceback

# Initialize device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def create_model(model_name='efficientnet_b0', num_classes=2, pretrained=False):
    """Create a model for fake image detection"""
    if model_name == 'efficientnet_b0':
        model = models.efficientnet_b0(pretrained=pretrained)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model

def load_model():
    """Load the trained model"""
    try:
        print("🔄 Loading model...")
        model = create_model('efficientnet_b0', num_classes=2, pretrained=False)

        # Load your model weights
        model_path = 'efficientnet_b0_final_20250706_215431.pth'
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=DEVICE)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            print("✅ Model loaded successfully")
        else:
            print("❌ Model file not found")
            raise FileNotFoundError(f"Model file {model_path} not found")

        model.to(DEVICE)
        model.eval()
        return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        raise e

# Load model and transform
model = load_model()
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict_image(image: Image.Image, progress=None) -> Tuple[str, dict]:
    """Predict if an image is real or fake"""
    try:
        def safe_progress(value, desc=""):
            try:
                if progress is not None and hasattr(progress, '__call__'):
                    progress(value, desc=desc)
            except:
                pass

        safe_progress(0.1, "🔄 Preprocessing image...")

        if image.mode != 'RGB':
            image = image.convert('RGB')

        input_tensor = transform(image).unsqueeze(0).to(DEVICE)

        safe_progress(0.5, "🧠 Running AI analysis...")

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_class].item()

        safe_progress(0.9, "📊 Analyzing results...")

        label = "REAL" if predicted_class == 0 else "FAKE"
        prob_real = probabilities[0][0].item()
        prob_fake = probabilities[0][1].item()

        # Modified result text without confidence percentage
        if label == "FAKE":
            result_text = f"🚨 **FAKE IMAGE DETECTED**\\n⚠️ This image appears to be AI-generated or manipulated"
        else:
            result_text = f"✅ **REAL IMAGE**\\n👍 This image appears to be authentic"

        result_dict = {"Real": prob_real, "Fake": prob_fake}
        safe_progress(1.0, "✅ Analysis complete!")

        return result_text, result_dict
    except Exception as e:
        error_msg = f"❌ Prediction error: {str(e)}"
        print(f"Error details: {e}")
        return error_msg, {"Error": 1.0}

def process_video(video_path: str, max_size_mb: int = 50, progress=None) -> Tuple[str, dict]:
    """Process video and return predictions"""
    def safe_progress(value, desc=""):
        try:
            if progress is not None and hasattr(progress, '__call__'):
                progress(value, desc=desc)
        except:
            pass

    try:
        safe_progress(0.05, "📁 Checking video file...")

        # Check file size
        file_size_mb = os.path.getsize(video_path) / (1024 * 1024)
        if file_size_mb > max_size_mb:
            return f"❌ Video too large ({file_size_mb:.1f}MB). Maximum allowed: {max_size_mb}MB", {"Error": 1.0}

        safe_progress(0.1, "🎬 Opening video...")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return "❌ Could not open video file", {"Error": 1.0}

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = frame_count / fps if fps > 0 else 0

        # Sample frames
        max_frames = min(30, frame_count)
        frame_indices = np.linspace(0, frame_count - 1, max_frames, dtype=int)

        safe_progress(0.15, f"🔍 Analyzing {max_frames} frames...")

        results = []
        fake_count = 0

        for i, frame_idx in enumerate(frame_indices):
            frame_progress = 0.15 + (i / max_frames) * 0.75
            safe_progress(frame_progress, f"🎯 Analyzing frame {i+1}/{max_frames}...")

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()

            if not ret:
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)

            _, probs = predict_image(pil_image)
            if 'Error' in probs:
                continue

            predicted_class = 0 if probs['Real'] > probs['Fake'] else 1
            label = "REAL" if predicted_class == 0 else "FAKE"

            results.append(label)
            if label == "FAKE":
                fake_count += 1

        cap.release()

        safe_progress(0.95, "📊 Calculating final results...")

        total_frames = len(results)
        fake_percentage = (fake_count / total_frames) * 100 if total_frames > 0 else 0
        real_percentage = 100 - fake_percentage

        # Modified result text without confidence percentage
        if fake_percentage > 50:
            overall = f"🚨 **FAKE VIDEO DETECTED**\\n⚠️ This video appears to contain AI-generated or manipulated content"
        elif fake_percentage > 20:
            overall = f"⚠️ **SUSPICIOUS VIDEO**\\n🔍 This video contains some potentially manipulated frames"
        else:
            overall = f"✅ **REAL VIDEO**\\n👍 This video appears to be authentic"

        summary = f"📊 Analyzed {total_frames} frames from {duration:.1f}s video\\n\\n{overall}"
        result_dict = {"Real": real_percentage / 100, "Fake": fake_percentage / 100}

        safe_progress(1.0, "✅ Video analysis complete!")
        return summary, result_dict

    except Exception as e:
        error_msg = f"❌ Error processing video: {str(e)}"
        print(f"Video error: {e}")
        return error_msg, {"Error": 1.0}

def detect_and_analyze_file(file, progress=gr.Progress()):
    """Automatically detect file type and analyze"""
    try:
        if file is None:
            return "❌ Please upload a file", {"Error": 1.0}

        file_path = file.name if hasattr(file, 'name') else file
        file_ext = os.path.splitext(file_path)[1].lower()

        image_exts = ['.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp', '.tiff']
        video_exts = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm']

        if file_ext in image_exts:
            progress(0.1, desc="🖼️ Detected image file, analyzing...")
            image = Image.open(file_path)
            return predict_image(image, progress=progress)
        elif file_ext in video_exts:
            progress(0.1, desc="🎬 Detected video file, analyzing...")
            return process_video(file_path, max_size_mb=50, progress=progress)
        else:
            supported = ", ".join(image_exts + video_exts)
            return f"❌ Unsupported format: {file_ext}\\n\\nSupported: {supported}", {"Error": 1.0}

    except Exception as e:
        error_msg = f"❌ Error: {str(e)}"
        print(f"File analysis error: {e}")
        traceback.print_exc()
        return error_msg, {"Error": 1.0}

def update_preview(file):
    """Update preview when file is uploaded"""
    if file is None:
        return gr.update(visible=False), gr.update(visible=False)

    try:
        file_path = file.name if hasattr(file, 'name') else file
        file_ext = os.path.splitext(file_path)[1].lower()

        image_exts = ['.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp', '.tiff']
        video_exts = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm']

        if file_ext in image_exts:
            return gr.update(value=file_path, visible=True), gr.update(visible=False)
        elif file_ext in video_exts:
            return gr.update(visible=False), gr.update(value=file_path, visible=True)
        else:
            return gr.update(visible=False), gr.update(visible=False)

    except Exception as e:
        print(f"Preview error: {e}")
        return gr.update(visible=False), gr.update(visible=False)

# Create Gradio interface
with gr.Blocks(title="🔍 Fake Media Detector", theme=gr.themes.Soft()) as app:
    gr.Markdown("""
    # 🔍 AI-Powered Fake Media Detector

    **High-Performance Model:** 94.62% Accuracy | EfficientNet-B0 Architecture

    **Trained on 100GB of images:** 110,946 real and fake images for robust detection

    Upload any image or video to automatically detect if it's real or AI-generated/manipulated.

    **Supported formats:**
    - **Images:** JPG, PNG, GIF, WebP, BMP, TIFF
    - **Videos:** MP4, AVI, MOV, MKV, WMV, FLV, WebM (max 50MB)
    """)

    with gr.Row():
        with gr.Column():
            file_input = gr.File(
                label="📁 Upload Image or Video for Analysis",
                file_types=["image", "video"],
                height=200
            )

            image_preview = gr.Image(
                label="📸 Image Preview",
                height=300,
                visible=False
            )
            video_preview = gr.Video(
                label="🎬 Video Preview",
                height=300,
                visible=False
            )

            analyze_button = gr.Button("🔍 Analyze Media", variant="primary", size="lg")

            gr.Markdown("""
            ### 🎯 Model Performance:
            - **Accuracy:** 94.62%
            - **Precision:** 95.24%
            - **Recall:** 93.09%
            - **F1-Score:** 94.15%

            ### 📊 Training Dataset:
            - **Total:** 110,946 images (100GB)
            - **Real images:** 59,513
            - **Fake images:** 51,433
            - **Balanced** for robust detection

            ### 🚀 Smart Detection:
            - **Auto-detects** file type
            - **Images:** Instant analysis
            - **Videos:** Frame sampling (up to 30 frames)
            - **Progress tracking** for all files
            """)

        with gr.Column():
            result_output = gr.Markdown(label="Analysis Results")
            confidence_scores = gr.Label(label="Confidence Scores", num_top_classes=2)

            gr.Markdown("""
            ### 📋 How to Interpret:
            - **✅ REAL:** Likely authentic content
            - **🚨 FAKE:** Likely AI-generated/manipulated
            - **⚠️ SUSPICIOUS:** Mixed signals detected
            - **Confidence Scores:** Model certainty levels
            """)

    # Event handlers
    file_input.change(
        update_preview,
        inputs=[file_input],
        outputs=[image_preview, video_preview]
    )

    analyze_button.click(
        detect_and_analyze_file,
        inputs=[file_input],
        outputs=[result_output, confidence_scores],
        show_progress="full"
    )

    gr.Markdown("""
    ### ⚠️ Important Notes:
    - Model trained on 110,946 diverse images - covers many fake generation techniques
    - May not detect the very latest AI generation methods
    - Always verify important content through multiple sources
    - This tool is for research and educational purposes
    """)

if __name__ == "__main__":
    app.launch()
'''

# Save app.py
with open('/content/app.py', 'w') as f:
    f.write(app_code)

# Create requirements.txt - LATEST VERSIONS FOR PYTHON 3.12
requirements = '''torch>=2.0.0
torchvision>=0.15.0
gradio==5.42.0
pillow>=10.0.0
opencv-python-headless>=4.8.0
numpy>=1.24.0'''

with open('/content/requirements.txt', 'w') as f:
    f.write(requirements)

# Create README.md - LATEST VERSIONS
readme = '''---
title: Fake Media Detector - 94.6% Accuracy
emoji: 🔍
colorFrom: red
colorTo: blue
sdk: gradio
sdk_version: 5.42.0
python_version: 3.12.0
app_file: app.py
pinned: false
license: mit
---

# 🔍 High-Performance Fake Media Detector

Detect AI-generated images and videos with **94.62% accuracy** using EfficientNet-B0 architecture.

## 🎯 Performance Metrics
- **Accuracy:** 94.62%
- **Precision:** 95.24%
- **Recall:** 93.09%
- **F1-Score:** 94.15%

## 📊 Massive Training Dataset
- **Total:** 110,946 images (100GB of data)
- **Real images:** 59,513 authentic images
- **Fake images:** 51,433 AI-generated/manipulated images
- **Balanced dataset** for robust and unbiased detection

## ✨ Features
- **Smart file detection** - Automatically identifies images vs videos
- **Real-time progress tracking** during analysis
- **High accuracy detection** using state-of-the-art deep learning
- **User-friendly interface** with instant preview
- **Fast inference** optimized for production use
- **Massive scale training** on 100GB of diverse media

## 🚀 Supported Formats

### Images
- JPG, JPEG, PNG, GIF, WebP, BMP, TIFF

### Videos
- MP4, AVI, MOV, MKV, WMV, FLV, WebM (max 50MB)
- Analyzes up to 30 frames for comprehensive detection

## 🧠 How It Works

1. **Upload** any image or video file
2. **Preview** your content instantly
3. **Analyze** with one click using AI detection
4. **Get results** with confidence scores and clear explanations

## 🔬 Technical Details

- **Architecture:** EfficientNet-B0
- **Framework:** PyTorch + Gradio
- **Training Data:** 100GB of carefully curated real and fake media
- **Processing:** Frame sampling for videos, direct analysis for images
- **Deployment:** Hugging Face Spaces

## ⚠️ Important Notes

- Model trained on 110,946 diverse images - covers many fake generation techniques
- May not detect the very latest AI generation methods
- Always verify important content through multiple sources
- This tool is for research and educational purposes

Upload any media file to test the detector trained on 100GB of data!'''

with open('/content/README.md', 'w') as f:
    f.write(readme)

# 5. Copy and rename model file
print("📦 Copying model file...")
shutil.copy2(MODEL_PATH, '/content/efficientnet_b0_final_20250706_215431.pth')

# 6. Upload files to HF Space
print("🚀 Uploading files to Hugging Face Space...")

# Create the space repo if it doesn't exist
try:
    create_repo(
        repo_id=REPO_ID,
        repo_type="space",
        space_sdk="gradio",
        exist_ok=True
    )
    print("✅ Space repository created/verified")
except Exception as e:
    print(f"Space repo: {e}")

# Upload each file with correct repo_id format
files_to_upload = [
    ('/content/app.py', 'app.py'),
    ('/content/requirements.txt', 'requirements.txt'),
    ('/content/README.md', 'README.md'),
    ('/content/efficientnet_b0_final_20250706_215431.pth', 'efficientnet_b0_final_20250706_215431.pth')
]

for local_path, repo_path in files_to_upload:
    try:
        upload_file(
            path_or_fileobj=local_path,
            path_in_repo=repo_path,
            repo_id=REPO_ID,
            repo_type="space",
            token=HF_TOKEN
        )
        print(f"✅ Uploaded {repo_path}")
    except Exception as e:
        print(f"❌ Error uploading {repo_path}: {e}")

print("🎉 Deployment complete!")
print(f"🌐 Your space will be available at: https://huggingface.co/spaces/{REPO_ID}")
print("⏳ Build time: 2-5 minutes")
print("📊 Check the 'Logs' tab in your space for build progress")