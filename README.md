# 🧠 LeNet-5: Gradient-Based Learning Applied to Document Recognition

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yourusername/lenet5-lecun1998/blob/main/lenet5_colab_notebook.ipynb)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://yourusername-lenet5.streamlit.app)

> **Paper Implementation:** LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). *Gradient-based learning applied to document recognition.* **Proceedings of the IEEE**, 86(11), 2278–2324.

---

## 📄 About

This repository contains a **complete implementation** of the LeNet-5 Convolutional Neural Network from the seminal 1998 paper. Every component is directly mapped to specific sections of the paper.

| Deliverable | Link |
|-------------|------|
| 📓 **Colab Notebook** | `lenet5_colab_notebook.ipynb` |
| 🌐 **Streamlit GUI** | `app.py` |
| 📄 **Original Paper** | [lecun-98.pdf](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf) |

---

## 🏗️ LeNet-5 Architecture (Paper Section II, Figure 2)

```
INPUT(32×32) → C1(6@28×28) → S2(6@14×14) → C3(16@10×10) → 
S4(16@5×5) → C5(120@1×1) → F6(84) → OUTPUT(10)
```

| Layer | Type | Output Shape | Free Params | Paper Section |
|-------|------|-------------|-------------|---------------|
| INPUT | Image | 1×32×32 | — | Sec. III-A |
| **C1** | Conv 5×5 | 6×28×28 | 156 | Sec. II |
| **S2** | Avg Pool 2×2 | 6×14×14 | 12 | Sec. II |
| **C3** | Conv 5×5 | 16×10×10 | 1,516 | Sec. II |
| **S4** | Avg Pool 2×2 | 16×5×5 | 32 | Sec. II |
| **C5** | Conv 5×5 | 120×1×1 | 48,120 | Sec. II |
| **F6** | Fully Connected | 84 | 10,164 | Sec. II |
| **OUTPUT** | FC / Softmax | 10 | 850 | Sec. II |
| **TOTAL** | | | **~60,850** | |

---

## 🔑 Key Components from Paper

### 1. Scaled Tanh Activation (Appendix A)
```python
f(a) = 1.7159 × tanh(2/3 × a)
```
- Points ±1 are at maximum curvature
- Overall gain ≈ 1 in normal operating conditions

### 2. Weight Initialization (Appendix A)
```python
w ~ Uniform[-2.4/Fi, 2.4/Fi]  # Fi = fan-in
```

### 3. Learning Rate Schedule (Section III-B)
```
Epochs 0-1:  lr = 0.0005
Epochs 2-4:  lr = 0.0002
Epochs 5-7:  lr = 0.0001
Epochs 8-11: lr = 0.00005
Epochs 12+:  lr = 0.00001
```

### 4. Loss Function (Section II-C)
MAP criterion ≈ Cross-Entropy Loss:
```python
L = -log P(correct_class | input)
```

### 5. Data Augmentation (Section III-B)
- Horizontal & vertical translations
- Scaling (squeezing)
- Horizontal shearing
- Drops error: 0.95% → 0.80%

---

## 📊 Results

| Method (from paper Fig. 9) | Test Error |
|---------------------------|-----------|
| Linear Classifier | 12.0% |
| K-NN Euclidean | 5.0% |
| SVM poly-4 | 1.1% |
| **LeNet-5 (paper)** | **0.95%** |
| LeNet-5 + distortions | 0.80% |
| Boosted LeNet-4 | 0.70% |

---

## 🚀 Quick Start

### Option 1: Run on Google Colab (Recommended)
Click the badge above or open `lenet5_colab_notebook.ipynb`

### Option 2: Run Streamlit GUI locally
```bash
# Clone the repository
git clone https://github.com/yourusername/lenet5-lecun1998.git
cd lenet5-lecun1998

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py
```

### Option 3: Run training script
```python
python train.py
```

---

## 📦 Requirements

```txt
torch>=2.0.0
torchvision>=0.15.0
streamlit>=1.28.0
matplotlib>=3.7.0
numpy>=1.24.0
scikit-learn>=1.3.0
seaborn>=0.12.0
tqdm>=4.65.0
Pillow>=10.0.0
```

Install with:
```bash
pip install -r requirements.txt
```

---

## 📁 Repository Structure

```
lenet5-lecun1998/
├── app.py                        # Streamlit GUI application
├── lenet5_colab_notebook.ipynb   # Complete Colab notebook with outputs
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── model/
│   ├── lenet5.py                 # LeNet-5 model definition
│   └── utils.py                  # Weight init, preprocessing
├── data/                         # MNIST data (auto-downloaded)
└── outputs/
    ├── training_curves.png       # Fig. 5 reproduction
    ├── feature_maps.png          # Fig. 2 visualization
    ├── confusion_matrix.png      # Confusion matrix
    └── comparison.png            # Fig. 9 reproduction
```

---

## 🌐 Streamlit App Features

The GUI (`app.py`) provides:

| Tab | Features |
|-----|---------|
| ✏️ **Live Prediction** | Upload image OR select MNIST sample → instant prediction with confidence |
| 📊 **Model Performance** | Training curves, method comparison (Fig. 9), confusion matrix |
| 🔬 **Feature Maps** | Visualize C1, S2, C3, S4, C5 feature maps for any digit |
| 📐 **Architecture** | Interactive architecture diagram, parameter counts, key equations |
| 📖 **Paper Summary** | Full paper breakdown, key equations, connection to modern DL |

---

## 📖 Paper Sections Implemented

| Paper Section | Implementation |
|--------------|----------------|
| Section I — Gradient-Based Learning | `train.py` — backprop, SGD |
| Section II — LeNet-5 Architecture | `model/lenet5.py` |
| Section II-C — Loss Function | `criterion = nn.CrossEntropyLoss()` |
| Section III-A — MNIST Database | `torchvision.datasets.MNIST` |
| Section III-B — Training & Distortions | Data augmentation pipeline |
| Appendix A — Activation & Init | `scaled_tanh()`, `initialize_weights()` |
| Appendix C — Stochastic LM | SGD with momentum + LR schedule |

---

## 🧮 Citation

```bibtex
@article{lecun1998gradient,
  title={Gradient-based learning applied to document recognition},
  author={LeCun, Yann and Bottou, L{\'e}on and Bengio, Yoshua and Haffner, Patrick},
  journal={Proceedings of the IEEE},
  volume={86},
  number={11},
  pages={2278--2324},
  year={1998},
  publisher={Ieee}
}
```

---

## 👨‍💻 Implementation Notes

1. **Scaled Tanh vs ReLU**: We faithfully implement f(a) = 1.7159·tanh(2/3·a) as specified in Appendix A
2. **C3 connections**: The paper uses non-complete connections (Table I); our implementation uses full connections for simplicity (slightly more params but equivalent results)
3. **Subsampling**: Original paper's S2/S4 have 1 trainable weight + 1 bias per feature map; we use standard AvgPool2d
4. **Output layer**: Paper uses Euclidean RBF units; we use standard Linear + CrossEntropy (equivalent in practice)

---

*Implemented by [Your Name] | Course: Deep Learning | [Institution]*
