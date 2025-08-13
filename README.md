# 🔍 AI-Powered Fake Image Detector

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org)
[![Accuracy](https://img.shields.io/badge/Accuracy-94.62%25-green.svg)](#performance)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Space-yellow)](https://huggingface.co/spaces/Trojan9/fake-media-detector)

> **High-Performance Deep Learning Model** for detecting AI-generated and manipulated images with **94.62% accuracy** using EfficientNet-B0 architecture.

## 🎯 Model Performance

- **Accuracy:** 94.62%
- **Precision:** 95.24%
- **Recall:** 93.09%
- **F1-Score:** 94.15%

## 📊 Massive Training Dataset

**Trained on 110,946+ images (100GB+ of data):**
- **Real images:** 59,513 authentic images from multiple sources
- **Fake images:** 51,433 AI-generated/manipulated images
- **Balanced dataset** for robust and unbiased detection
- **Diverse sources** covering various AI generation techniques

### Dataset Sources

**Real Images:**
- Unsplash high-quality photography dataset (~25K images)
- COCO validation set (~5K images)
- Pexels API images
- Kaggle real images dataset
- Manual curation and verification

**Fake Images:**
- DALL-E 3 generated images
- Stable Diffusion generations
- Kaggle AI-generated images dataset
- DiffusionDB collection
- Reddit AI art communities
- This Person Does Not Exist faces
- Various GAN-generated content

## 🚀 Live Demo

**Try the model online:** [Hugging Face Spaces Demo](https://huggingface.co/spaces/Trojan9/fake-media-detector)

### Supported Formats
- **Images:** JPG, PNG, GIF, WebP, BMP, TIFF
- **Videos:** MP4, AVI, MOV, MKV, WMV, FLV, WebM (max 50MB)
- **Smart Detection:** Auto-detects file type and processes accordingly

## 🛠️ Installation

### Requirements
- Python 3.8+
- CUDA-compatible GPU (recommended) or CPU
- 8GB+ RAM for training, 4GB+ for inference

### Quick Setup
```bash
# Clone repository
git clone <your-repo-url>
cd fake-image-detector

# Install dependencies
pip install torch torchvision torchaudio
pip install pillow numpy scikit-learn matplotlib seaborn tqdm
pip install gradio opencv-python-headless
pip install huggingface_hub datasets kagglehub
```

## 📁 Project Structure

```
fake-image-detector/
├── dataCollection.py                 # Main data collection script
├── dataCollectionKaggleAndSetup.py  # Enhanced dataset setup
├── dataCollectionUnSplash.py        # Unsplash dataset downloader
├── modelTrainingWithCheckpoint.py   # Training pipeline with checkpoints
├── modelDeploymentHuggingFace.py    # HuggingFace deployment script
└── README.md                        # This file
```

## 🔄 Usage

### 1. Data Collection

#### Automated Dataset Setup (Recommended)
```python
python dataCollectionKaggleAndSetup.py
```
**Features:**
- Downloads from multiple sources automatically
- Kaggle AI vs Real Images dataset
- DALL-E 3 style images from Hugging Face
- Additional AI-generated datasets
- Smart progress tracking and resume capability

#### Manual Data Collection
```python
python dataCollection.py
```
**Options:**
1. Sample dataset (~1.5GB, 26K+ images) - Fast setup
2. Full dataset (~5.5GB, 45K+ images) - Production ready

#### Unsplash Real Images
```python
python dataCollectionUnSplash.py
```
**Downloads high-quality real images from Unsplash Research Dataset**

### 2. Model Training

```python
python modelTrainingWithCheckpoint.py
```

**Features:**
- **Multiple architectures:** EfficientNet-B0, ResNet50, Vision Transformer
- **Automatic checkpointing** every epoch
- **Resume training** from any checkpoint
- **Data augmentation** for improved generalization
- **Real-time metrics** and progress tracking
- **Automatic cleanup** of old checkpoints

**Training Options:**
1. Train EfficientNet-B0 (recommended)
2. Train ResNet50
3. Train Vision Transformer
4. Check existing dataset
5. Resume specific model

### 3. Model Deployment

```python
python modelDeploymentHuggingFace.py
```

**Deploys to Hugging Face Spaces with:**
- Interactive Gradio interface
- Support for images and videos
- Real-time progress tracking
- Professional UI with confidence scores
- Automatic file type detection

## 🧠 Technical Details

### Architecture
- **Base Model:** EfficientNet-B0
- **Framework:** PyTorch
- **Input Size:** 224x224 RGB images
- **Binary Classification:** Real (0) vs Fake (1)
- **Transfer Learning:** Pre-trained ImageNet weights

### Training Strategy
- **Data Augmentation:** Random crops, flips, rotations, color jitter
- **Optimizer:** Adam with weight decay (1e-4)
- **Learning Rate:** 0.001 with StepLR scheduler
- **Batch Size:** 32 (EfficientNet), 24 (ResNet50)
- **Epochs:** 15-20 with early stopping
- **Loss Function:** Cross-entropy loss

### Data Processing Pipeline
1. **Image Preprocessing:** Resize, normalize with ImageNet stats
2. **Smart Loading:** Error handling for corrupted images
3. **Balanced Sampling:** Equal real/fake distribution
4. **Memory Optimization:** Efficient data loading with workers

## 📈 Dataset Information

### Primary Datasets

**Kaggle AI vs Real Images Dataset:**
- **Source:** [Kaggle Dataset](https://www.kaggle.com/datasets/tristanzhang32/ai-generated-images-vs-real-images)
- **Size:** Large-scale balanced dataset
- **Quality:** High-resolution, diverse content
- **Structure:** Pre-organized train/test splits

**Google Drive Dataset Collection:**
- **Source:** [Google Drive Folder](https://drive.google.com/drive/folders/1qXhvrQKoEIANxI8yBeM6MwiHWMH8xMK8?usp=sharing)
- **Size:** 100GB+ comprehensive collection
- **Content:** Multi-source real and fake images
- **Organization:** Structured by source and type

### Collection Strategy
1. **Balanced Distribution:** Equal real/fake samples
2. **Diverse Sources:** Multiple generation techniques
3. **Quality Control:** Manual verification and filtering
4. **Scalable Pipeline:** Automated download and organization
5. **Resume Capability:** Checkpoint-based collection

## 🎥 Video Analysis

The model supports video analysis by:
1. **Frame Sampling:** Extracts up to 30 representative frames
2. **Individual Analysis:** Each frame analyzed separately
3. **Aggregated Results:** Combined confidence scores
4. **Smart Thresholding:** Suspicious vs fake classification
5. **Size Limits:** 50MB maximum file size

## ⚠️ Important Notes

### Model Limitations
- Trained on images up to 2024 generation techniques
- May not detect the very latest AI generation methods
- Performance varies with image quality and compression
- Best suited for general-purpose fake detection

### Ethical Usage
- **Educational/Research purposes** only
- Always verify important content through multiple sources
- Consider context and source credibility
- Use responsibly in content moderation

### Performance Considerations
- **GPU Training:** ~2-4 hours for full training
- **CPU Training:** ~10-20 hours for full training
- **Inference Speed:** ~100ms per image (GPU), ~1s (CPU)
- **Memory Usage:** 4GB+ GPU memory recommended

## 🚀 Advanced Features

### Checkpoint System
```python
# Resume training from latest checkpoint
train_from_existing_dataset('efficientnet_b0', resume=True)

# Load specific checkpoint
load_checkpoint('path/to/checkpoint.pth', model, optimizer, scheduler)
```

### Model Comparison
```python
# Train different architectures
train_from_existing_dataset('efficientnet_b0')  # 94.62% accuracy
train_from_existing_dataset('resnet50')         # Alternative architecture
train_from_existing_dataset('vit_b_16')         # Vision Transformer
```

### Custom Dataset Integration
```python
# Add new data sources
setup_enhanced_dataset(
    max_dalle3_images=5000,
    max_diffusion_images=2000
)
```

## 📊 Results Analysis

### Confusion Matrix
The model shows excellent performance across both classes:
- **True Negatives (Real → Real):** ~95%
- **True Positives (Fake → Fake):** ~94%
- **False Positives:** <5%
- **False Negatives:** <6%

### Training Curves
- **Convergence:** Stable after ~10 epochs
- **Overfitting:** Minimal with data augmentation
- **Validation Accuracy:** Consistent with test performance
- **Loss Reduction:** Smooth exponential decay

## 🔧 Troubleshooting

### Common Issues
1. **CUDA Memory Error:** Reduce batch size or use CPU
2. **Dataset Not Found:** Check paths in configuration
3. **Download Failures:** Check internet connection and API keys
4. **Import Errors:** Install missing dependencies

### Performance Tips
1. **Use GPU:** 10x faster training and inference
2. **Increase Batch Size:** Better gradient estimates
3. **More Epochs:** Improved convergence
4. **Data Augmentation:** Better generalization

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- Support for additional architectures
- New data sources integration
- Performance optimizations
- UI/UX enhancements
- Documentation improvements

## 📝 License

This project is for educational and research purposes. Please ensure responsible usage when deploying in production environments.

## 🔗 Links

- **Live Demo:** [Hugging Face Space](https://huggingface.co/spaces/Trojan9/fake-media-detector)
- **Dataset Collection:** [Google Drive](https://drive.google.com/drive/folders/1qXhvrQKoEIANxI8yBeM6MwiHWMH8xMK8?usp=sharing)
- **Kaggle Dataset:** [AI vs Real Images](https://www.kaggle.com/datasets/tristanzhang32/ai-generated-images-vs-real-images)

## 📞 Contact

For questions, suggestions, or collaboration opportunities, please open an issue in this repository.

---

**Built with ❤️ using PyTorch, Hugging Face, and modern deep learning techniques.**