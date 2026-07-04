# RoViT-Detect: Multimodal Social Media Fake News Detection Using RoBERTa and Vision Transformer Encoders with Reliability Aware Adaptive Fusion

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Venue: Discover Computing](https://img.shields.io/badge/Springer-Discover_Computing-blue)](https://link.springer.com/journal/10791)

Official repository for **RoViT-Detect**, a multimodal late-fusion framework designed for state-of-the-art fake news detection on social media platforms. 

This repository contains the complete training, evaluation, and ablation pipeline (`rovit_detect_complete.py`) evaluated across three major benchmark datasets: **Twitter**, **Weibo**, and **Fakeddit**.

---

## 📖 Overview & Methodology

In social media fake news detection, unimodal methods (text-only or image-only) often fail to capture the complex relationships between text claims and visual content. **RoViT-Detect** addresses this by employing a dual-stream architecture leveraging pre-trained **RoBERTa** (for text representation) and **Vision Transformer (ViT)** (for visual feature extraction) backbones, combined with reliability-aware late fusion.

### Core Architecture
The framework processes text and images via separate state-of-the-art encoders, extracts their global semantic descriptors (`[CLS]` tokens), and fuses them using one of several customizable fusion layers.

![RoViT-Detect Methodology](Ro-ViT.png)

### The "Strong Backbone" Hypothesis
Our findings empirically validate the **Strong Backbone Hypothesis**: *when unimodal encoders are sufficiently pre-trained, their CLS representations are already semantically aligned, making complex cross-modal attention layers redundant.* 
As shown in our experiments, a simple concatenation (`concat`) of features outperforms complex cross-attention by **Δ = 0.001** in accuracy, while saving ~2.1M parameters and accelerating convergence speed by 1.75×.

---

## ✨ Code Attraction & Highlights

The implementation in [`rovit_detect_complete.py`](rovit_detect_complete.py) features a clean, highly modular design engineered for scalability and ease of academic reuse:

1. **Unified Classifier (`RoViTClassifier`)**: A single, parameterized model class handling 6 fusion modalities (`concat`, `cross_attn`, `co_attn`, `gated`, `text_only`, `image_only`).
2. **Graceful Modality Degradation**: The dataset loader automatically falls back to zero-filled tensors for missing modalities, allowing the model to degrade gracefully (achieving 85.14% accuracy on Fakeddit even in the absence of original images).
3. **Hardware Agnostic**: Seamlessly detects and routes computation to Dual-GPU (via PyTorch `DataParallel`) or TPU hardware (via PyTorch-XLA).
4. **Robust Noise Injection**: Includes built-in evaluators to measure model robustness under Gaussian image corruption or textual masking (Ablation D).

### Quick Start Code Snippet
```python
from rovit_detect_complete import RoViTClassifier
import torch

# Instantiate the unified model
model = RoViTClassifier(
    n_classes=2,
    text_model_name="roberta-large",
    vision_model_name="vit_base_patch16_224.augreg_in21k",
    fusion_type="concat",  # Options: "concat", "cross_attn", "co_attn", "gated"
    freeze_text=False,
    freeze_vision=False,
    dropout=0.3
)

# Forward pass with dummy multimodal inputs
batch_size = 2
text_ids = torch.randint(0, 1000, (batch_size, 128))
attn_mask = torch.ones((batch_size, 128))
images = torch.randn((batch_size, 3, 224, 224))

logits = model(input_ids=text_ids, attention_mask=attn_mask, image=images)
print("Logits shape:", logits.shape)  # Expected: [2, 2]
```

---

## 📊 Experimental Results & Evaluations

### 1. Main Benchmark Results
Our model sets high baselines across English, Chinese, and cross-domain Reddit datasets:

| Dataset | Language | Base Encoders | Accuracy | Precision | Recall | F1-Macro | AUC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Twitter** | English | RoBERTa-large + ViT-Base | **99.69%** | 99.70% | 99.69% | 99.69% | 1.0000 |
| **Weibo** | Chinese | Chinese-RoBERTa + ViT-Base | **98.93%** | 99.00% | 98.90% | 98.93% | 0.9971 |
| **Fakeddit** | English | RoBERTa-base + ViT-Base | **85.14%** | 85.50% | 85.00% | 85.20% | 0.9262 |

#### Performance Visualizations (ROC Curves & Metrics)
Below are key evaluations showing convergence, ROC curves, and ablation dynamics.

| Weibo Multimodal Analysis | Combined ROC Curves |
|:---:|:---:|
| ![Weibo Analysis](weibo_analysis.png) | ![Combined ROC](combined_roc.png) |

---

### 2. Ablation Studies (Twitter Dataset)

#### Ablation A: Modality Contribution
Evaluating whether multimodal representations offer a statistical boost over unimodal baselines:
* **Text-only**: 92.75% Accuracy (AUC: 0.9775)
* **Image-only**: 99.54% Accuracy (AUC: 0.9999)
* **Multimodal (RoViT-Detect)**: **99.88% Accuracy** (AUC: 1.0000)

#### Ablation B: Fusion Strategy Comparison
Comparing different late-fusion layers. Concat delivers the best performance with zero added parameters:

| Strategy | Accuracy | AUC | Extra Parameters | Epochs to Converge |
| :--- | :---: | :---: | :---: | :---: |
| **Concat (Ours)** | **99.82%** | **0.9999** | **0** | **4** |
| Cross-Attention | 99.72% | 1.0000 | +2.1M | 7 |
| Co-Attention | 99.72% | 1.0000 | +2.6M | 6 |
| Gated Fusion | 99.51% | 1.0000 | +1.6M | 4 |

![Ablation B Fusion Strategy Dashboard](twitter_ablation_B_dashboard.png)

#### Ablation C: Encoder Fine-Tuning Strategy
Evaluating the necessity of end-to-end backpropagation versus frozen features:
* **Full Fine-Tuning**: **99.82% Accuracy** (Baseline)
* **Frozen ViT (RoBERTa fine-tuned)**: 97.68% Accuracy (-2.14%)
* **Frozen RoBERTa (ViT fine-tuned)**: 96.54% Accuracy (-3.28%)
* **Both Frozen (Feature Extractor only)**: 88.74% Accuracy (-11.08%)

#### Ablation D: Modality Noise Robustness
Evaluating the model's performance degradation when evaluating on noisy/missing modalities:
* **No Noise**: 99.82% Accuracy
* **Gaussian Image Noise ($\sigma=0.5$)**: 99.34% Accuracy (-0.48%)
* **Gaussian Image Noise ($\sigma=1.0$)**: 98.71% Accuracy (-1.11%)
* **Zeroed (Missing) Images**: 93.87% Accuracy (-5.95%)
* **Text Masked (50% tokens)**: 96.23% Accuracy (-3.59%)

---

## 🚀 Running the Pipeline

### Step 1: Requirements & Installation
Install the necessary packages:
```bash
pip install torch torchvision transformers timm accelerate scikit-learn pillow tqdm
```

### Step 2: Running on Kaggle (Recommended)
This script is fully optimized for **Kaggle GPU T4 × 2** accelerators.
1. Create a Kaggle notebook and enable **GPU T4 × 2**.
2. Add the following datasets to your Kaggle environment:
   * `ayushshukla07/twitter-zip`
   * `ayushshukla07/weibo-zip`
   * `ayushshukla07/fakeddit`
3. Execute the script:
   ```bash
   python rovit_detect_complete.py
   ```

---

## 👥 Contributing Authors & Affiliations

*   **Ramesh K. Bhukya** (Corresponding Author ✉️: [rkbhukya@iiita.ac.in](mailto:rkbhukya@iiita.ac.in))
    *   <sup>1</sup> Department of Electronics and Communication Engineering, Indian Institute of Information Technology Allahabad, Deoghat, Jhalwa, Prayagraj, Uttar Pradesh 211015, India
    *   <sup>2</sup> Department of Computer Science and Engineering, United College of Engineering and Research, Prayagraj, Uttar Pradesh 211010, India
    *   <sup>3</sup> Department of Electronics and Communication Engineering, Guru Ghasidas Vishwavidyalaya, Bilaspur, Bilaspur, Chhattisgarh 495009, India
*   **Ayush Shukla**
    *   Department of Computer Science and Engineering, United College of Engineering and Research, Prayagraj, Uttar Pradesh 211010, India  
    *   *Email:* [shuklaayush0704@gmail.com](mailto:shuklaayush0704@gmail.com)
*   **Nirbhay Singh**
    *   Department of Computer Science and Engineering, United College of Engineering and Research, Prayagraj, Uttar Pradesh 211010, India  

---

## 📄 Citation
If you use this code or model in your research, please cite our paper:
```bibtex
@article{bhukya2026rovit,
  title={Multimodal Social Media Fake News Detection Using RoBERTa and Vision Transformer Encoders with Reliability Aware Adaptive Fusion},
  author={Bhukya, Ramesh K. and Shukla, Ayush and Singh, Nirbhay},
  journal={Discover Computing},
  year={2026},
  publisher={Springer Nature},
  note={Submission ID: b0ad0220-446b-47ad-92ff-6ce6e47ebe87}
}
```
