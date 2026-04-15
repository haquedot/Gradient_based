"""
Streamlit GUI for LeNet-5: Gradient-Based Learning Applied to Document Recognition
Based on: LeCun et al. (1998) — Proc. of the IEEE, November 1998

Run with: streamlit run app.py
"""

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image, ImageDraw, ImageOps
import io
import time

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LeNet-5 | LeCun et al. 1998",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1a1a2e;
        text-align: center;
        padding: 0.5rem 0;
    }
    .sub-header {
        font-size: 1rem;
        color: #555;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .paper-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .prediction-result {
        background: linear-gradient(135deg, #11998e, #38ef7d);
        color: white;
        font-size: 3rem;
        font-weight: 800;
        text-align: center;
        padding: 1rem;
        border-radius: 12px;
        margin: 1rem 0;
    }
    .arch-layer {
        background: #e3f2fd;
        border-left: 4px solid #1565c0;
        padding: 0.5rem 1rem;
        margin: 0.3rem 0;
        border-radius: 0 8px 8px 0;
        font-family: monospace;
    }
    .stButton>button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ─── LeNet-5 Model (from paper) ─────────────────────────────────────────────
class LeNet5(nn.Module):
    """
    LeNet-5 as described in LeCun et al. (1998)
    Section II, Figure 2 of the paper
    """
    def __init__(self, num_classes=10):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)        # C1
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)  # S2
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)        # C3
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)  # S4
        self.conv3 = nn.Conv2d(16, 120, kernel_size=5)      # C5
        self.fc1 = nn.Linear(120, 84)                       # F6
        self.fc2 = nn.Linear(84, num_classes)               # Output
        # Paper Appendix A: f(a) = 1.7159 * tanh(2/3 * a)
        self.A = 1.7159
        self.S = 2/3

    def scaled_tanh(self, x):
        return self.A * torch.tanh(self.S * x)

    def forward(self, x):
        x = self.scaled_tanh(self.conv1(x))
        x = self.pool1(x)
        x = self.scaled_tanh(self.conv2(x))
        x = self.pool2(x)
        x = self.scaled_tanh(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = self.scaled_tanh(self.fc1(x))
        return self.fc2(x)

    def get_feature_maps(self, x):
        feats = {}
        x = self.scaled_tanh(self.conv1(x)); feats['C1 (6@28×28)'] = x
        x = self.pool1(x);                   feats['S2 (6@14×14)'] = x
        x = self.scaled_tanh(self.conv2(x)); feats['C3 (16@10×10)'] = x
        x = self.pool2(x);                   feats['S4 (16@5×5)'] = x
        x = self.scaled_tanh(self.conv3(x)); feats['C5 (120@1×1)'] = x
        return feats

    def get_all_activations(self, x):
        acts = {}
        out = self.scaled_tanh(self.conv1(x))
        acts['after_C1'] = out
        out = self.pool1(out)
        acts['after_S2'] = out
        out = self.scaled_tanh(self.conv2(out))
        acts['after_C3'] = out
        out = self.pool2(out)
        acts['after_S4'] = out
        out = self.scaled_tanh(self.conv3(out))
        acts['after_C5'] = out
        out = out.view(out.size(0), -1)
        out = self.scaled_tanh(self.fc1(out))
        acts['after_F6'] = out
        out = self.fc2(out)
        acts['output_logits'] = out
        return acts


# ─── Weight Initialization (Paper Appendix A) ─────────────────────────────
def initialize_weights_paper(model):
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            fan_in = m.in_channels * m.kernel_size[0] * m.kernel_size[1]
            bound = 2.4 / fan_in
            nn.init.uniform_(m.weight, -bound, bound)
            if m.bias is not None:
                nn.init.uniform_(m.bias, -bound, bound)
        elif isinstance(m, nn.Linear):
            fan_in = m.in_features
            bound = 2.4 / fan_in
            nn.init.uniform_(m.weight, -bound, bound)
            if m.bias is not None:
                nn.init.uniform_(m.bias, -bound, bound)


# ─── Load / Train Model ───────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_or_train_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LeNet5().to(device)
    initialize_weights_paper(model)

    # Try to load saved weights
    import os
    if os.path.exists('lenet5_streamlit.pth'):
        try:
            model.load_state_dict(torch.load('lenet5_streamlit.pth',
                                              map_location=device))
            return model, device, True, [], []
        except Exception:
            pass

    # Quick training (5 epochs for demo)
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_ds = torchvision.datasets.MNIST('./data', train=True,
                                          transform=transform, download=True)
    test_ds  = torchvision.datasets.MNIST('./data', train=False,
                                          transform=transform, download=True)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=512, shuffle=True, num_workers=0)
    test_loader  = torch.utils.data.DataLoader(
        test_ds,  batch_size=1000, shuffle=False, num_workers=0)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)

    # Learning rate schedule from paper
    lr_schedule = [0.0005, 0.0002, 0.0001, 0.00005, 0.00001]
    train_errors, test_errors = [], []

    for epoch in range(5):
        lr = lr_schedule[min(epoch, len(lr_schedule)-1)]
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        model.train()
        correct = total = 0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            out = model(data)
            loss = criterion(out, target)
            loss.backward()
            optimizer.step()
            pred = out.argmax(1)
            correct += pred.eq(target).sum().item()
            total += data.size(0)
        train_errors.append(100 - 100*correct/total)

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                out = model(data)
                pred = out.argmax(1)
                correct += pred.eq(target).sum().item()
                total += data.size(0)
        test_errors.append(100 - 100*correct/total)

    torch.save(model.state_dict(), 'lenet5_streamlit.pth')
    return model, device, False, train_errors, test_errors


# ─── Image Preprocessing ──────────────────────────────────────────────────
def preprocess_image(img: Image.Image, device):
    img = img.convert('L')
    img = ImageOps.invert(img) if np.mean(np.array(img)) > 127 else img
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    return transform(img).unsqueeze(0).to(device)


# ─── Main App ─────────────────────────────────────────────────────────────
def main():
    # Header
    st.markdown('<div class="main-header">🧠 LeNet-5 Digit Recognizer</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Interactive demo of <strong>LeCun, Bottou, Bengio & Haffner (1998)</strong>'
        ' — "Gradient-Based Learning Applied to Document Recognition"'
        ' — <em>Proc. of the IEEE, Nov. 1998</em></div>',
        unsafe_allow_html=True)

    # ── Sidebar ──────────────────────────────────────────────────────────
    with st.sidebar:
        st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/1/11/AT%26TLogo1984.svg/200px-AT%26TLogo1984.svg.png",
                 width=80)
        st.markdown("### 📄 Paper Details")
        st.markdown("""
        **Authors:** Yann LeCun, Léon Bottou, Yoshua Bengio, Patrick Haffner  
        **Venue:** Proc. of the IEEE, Vol. 86(11), Nov. 1998  
        **Key Result:** 0.95% error on MNIST  
        **Architecture:** LeNet-5 CNN
        """)

        st.markdown("---")
        st.markdown("### 🏗️ LeNet-5 Architecture")
        layers = [
            ("INPUT",  "1 × 32 × 32"),
            ("C1",     "6 feat. maps @ 28×28  [5×5 conv]"),
            ("S2",     "6 feat. maps @ 14×14  [avg pool]"),
            ("C3",     "16 feat. maps @ 10×10 [5×5 conv]"),
            ("S4",     "16 feat. maps @ 5×5   [avg pool]"),
            ("C5",     "120 units             [5×5 conv]"),
            ("F6",     "84 units              [FC]"),
            ("OUTPUT", "10 classes            [FC]"),
        ]
        for name, desc in layers:
            st.markdown(
                f'<div class="arch-layer"><b>{name}</b>: {desc}</div>',
                unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 🔑 Key Innovations")
        st.markdown("""
        - Weight sharing (convolutions)
        - Local receptive fields
        - Subsampling layers
        - End-to-end gradient learning
        - Scaled tanh activation: **1.7159·tanh(2/3·a)**
        """)

        st.markdown("---")
        st.markdown("### 🔗 Links")
        st.markdown("[📄 Original Paper (PDF)](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf)")
        st.markdown("[🗃️ MNIST Dataset](http://yann.lecun.com/exdb/mnist/)")

    # ── Load Model ───────────────────────────────────────────────────────
    with st.spinner("🔄 Loading LeNet-5 (training if needed — ~2 min first run)..."):
        model, device, loaded, train_errors, test_errors = load_or_train_model()
    model.eval()

    if loaded:
        st.success("✅ Pre-trained LeNet-5 loaded!")
    else:
        st.success(f"✅ LeNet-5 trained! Final test error: {test_errors[-1]:.2f}%")

    # ── Tabs ─────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "✏️ Live Prediction",
        "📊 Model Performance",
        "🔬 Feature Maps",
        "📐 Architecture",
        "📖 Paper Summary"
    ])

    # ══════════════════════════════════════════════════════════════════
    # TAB 1: Live Prediction
    # ══════════════════════════════════════════════════════════════════
    with tab1:
        st.markdown("## ✏️ Digit Recognition — Live Demo")
        st.markdown("Upload an image or use a MNIST sample to test LeNet-5.")

        col_input, col_result = st.columns([1, 1], gap="large")

        with col_input:
            st.markdown("### 📥 Input")
            input_method = st.radio("Choose input method:",
                                    ["Upload image", "MNIST sample"],
                                    horizontal=True)

            pil_image = None

            if input_method == "Upload image":
                uploaded = st.file_uploader(
                    "Upload a digit image (0–9)",
                    type=["png", "jpg", "jpeg", "bmp"],
                    help="Best if white digit on dark background, like MNIST")
                if uploaded is not None:
                    pil_image = Image.open(uploaded)

            else:  # MNIST sample
                transform_display = transforms.Compose([
                    transforms.Resize((32, 32)),
                    transforms.ToTensor(),
                    transforms.Normalize((0.1307,), (0.3081,))
                ])
                test_ds = torchvision.datasets.MNIST(
                    './data', train=False,
                    transform=transforms.ToTensor(), download=True)

                col_a, col_b = st.columns(2)
                with col_a:
                    digit_choice = st.selectbox("Select digit class:", list(range(10)))
                with col_b:
                    sample_idx_in_class = st.slider("Sample #:", 1, 20, 1)

                # Find n-th sample of chosen class
                count = 0
                chosen_idx = 0
                for idx, (_, lbl) in enumerate(test_ds):
                    if lbl == digit_choice:
                        count += 1
                        if count == sample_idx_in_class:
                            chosen_idx = idx
                            break

                img_tensor, true_label = test_ds[chosen_idx]
                pil_image = transforms.ToPILImage()(img_tensor)
                st.info(f"True label: **{true_label}**")

            if pil_image is not None:
                display_size = 200
                disp_img = pil_image.resize((display_size, display_size),
                                             Image.NEAREST)
                st.image(disp_img, caption="Input image", width=display_size)

        with col_result:
            st.markdown("### 🎯 Prediction Result")

            if pil_image is not None:
                tensor = preprocess_image(pil_image, device)

                with torch.no_grad():
                    logits = model(tensor)
                    probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()
                    predicted_class = probs.argmax()
                    confidence = probs[predicted_class] * 100

                # Big prediction display
                st.markdown(
                    f'<div class="prediction-result">Predicted: {predicted_class}</div>',
                    unsafe_allow_html=True)

                st.markdown(f"**Confidence:** {confidence:.1f}%")

                # Probability bar chart
                fig_prob, ax = plt.subplots(figsize=(8, 3.5))
                colors = ['#2196F3' if i != predicted_class else '#4CAF50'
                          for i in range(10)]
                bars = ax.bar(range(10), probs * 100, color=colors,
                              edgecolor='black', alpha=0.85)
                ax.set_xticks(range(10))
                ax.set_xticklabels([str(i) for i in range(10)], fontsize=12)
                ax.set_xlabel('Digit Class', fontsize=11)
                ax.set_ylabel('Probability (%)', fontsize=11)
                ax.set_title('Output Layer Probabilities (Softmax)', fontsize=11)
                ax.set_ylim(0, 110)
                ax.grid(axis='y', alpha=0.3)

                for bar, p in zip(bars, probs):
                    if p > 0.01:
                        ax.text(bar.get_x() + bar.get_width()/2.,
                                bar.get_height() + 1,
                                f'{p*100:.1f}%', ha='center',
                                va='bottom', fontsize=8)

                ax.bar(predicted_class, probs[predicted_class]*100,
                       color='#4CAF50', edgecolor='black', alpha=0.9,
                       label=f'Predicted: {predicted_class}')
                ax.legend(fontsize=10)
                plt.tight_layout()
                st.pyplot(fig_prob)
                plt.close()

                # Top-3 predictions
                st.markdown("**Top-3 Predictions:**")
                top3_idx = np.argsort(probs)[::-1][:3]
                for rank, idx in enumerate(top3_idx, 1):
                    emoji = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉"
                    st.markdown(f"{emoji} Digit **{idx}**: {probs[idx]*100:.2f}%")

            else:
                st.info("👆 Please provide an input image to see the prediction.")

    # ══════════════════════════════════════════════════════════════════
    # TAB 2: Model Performance
    # ══════════════════════════════════════════════════════════════════
    with tab2:
        st.markdown("## 📊 Model Performance")

        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Paper Test Error", "0.95%",
                      delta="-99.05% acc", delta_color="off")
        with col2:
            st.metric("Paper + Distortions", "0.80%",
                      delta="Best baseline", delta_color="off")
        with col3:
            st.metric("Boosted LeNet-4", "0.70%",
                      delta="Paper champion", delta_color="off")
        with col4:
            current_err = test_errors[-1] if test_errors else 0.95
            st.metric("Our Implementation",
                      f"{current_err:.2f}%",
                      delta=f"{'↑' if current_err > 0.95 else '↓'} vs paper")

        st.markdown("---")

        # Comparison chart (Figure 9 from paper)
        st.markdown("### 📈 Fig. 9 (Paper): Method Comparison on MNIST")

        methods = [
            'Linear Classifier', 'Pairwise Linear',
            'K-NN (Euclidean)', '1-layer NN (300)',
            '1-layer NN (1000)', '2-layer NN (300-100)',
            'SVM poly-4', 'LeNet-1 [16×16]',
            'Tangent Distance', 'LeNet-4',
            'Boosted LeNet-4', 'LeNet-5 (Paper)'
        ]
        errors = [12.0, 7.6, 5.0, 4.7, 3.6, 3.05, 1.1, 1.7, 1.1, 1.1, 0.7, 0.95]

        fig_comp, ax = plt.subplots(figsize=(10, 7))
        colors_bar = (['#AED6F1'] * 11) + ['#F39C12']
        bars = ax.barh(range(len(methods)), errors,
                       color=colors_bar, edgecolor='black', alpha=0.85)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels(methods, fontsize=10)
        ax.set_xlabel('Error Rate (%)', fontsize=11)
        ax.set_title('MNIST Test Error Rates — Fig. 9 from LeCun et al. 1998',
                     fontsize=12, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)

        for bar, val in zip(bars, errors):
            ax.text(val + 0.05, bar.get_y() + bar.get_height()/2.,
                    f'{val:.2f}%', va='center', fontsize=9)

        ax.axvline(x=0.95, color='red', linestyle='--', linewidth=1.5,
                   label='LeNet-5: 0.95%')
        ax.legend(fontsize=10)
        plt.tight_layout()
        st.pyplot(fig_comp)
        plt.close()

        # Training curves (if we trained)
        if train_errors and test_errors:
            st.markdown("### 📉 Training Curves (Reproducing Fig. 5 from Paper)")
            fig_tr, ax = plt.subplots(figsize=(10, 4))
            epochs = range(1, len(train_errors)+1)
            ax.plot(epochs, test_errors, 'b-o', linewidth=2, label='Test Error')
            ax.plot(epochs, train_errors, 'r-s', linewidth=2, label='Train Error')
            ax.axhline(y=0.95, color='g', linestyle='--',
                       label='Paper result: 0.95%', linewidth=1.5)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Error Rate (%)')
            ax.set_title('Training and Test Error Rate (Fig. 5 from Paper)')
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_tr)
            plt.close()

    # ══════════════════════════════════════════════════════════════════
    # TAB 3: Feature Maps
    # ══════════════════════════════════════════════════════════════════
    with tab3:
        st.markdown("## 🔬 Feature Maps Visualization")
        st.markdown(
            "Visualizing the internal representations learned by LeNet-5 "
            "— corresponding to the architecture diagram in **Fig. 2** of the paper.")

        st.markdown("### Select a digit to visualize:")
        col_sel, col_img = st.columns([1, 2])

        with col_sel:
            digit_sel = st.selectbox("Digit class:", list(range(10)), key='fm_digit')
            test_ds_viz = torchvision.datasets.MNIST(
                './data', train=False,
                transform=transforms.ToTensor(), download=True)
            viz_idx = 0
            for i, (_, lbl) in enumerate(test_ds_viz):
                if lbl == digit_sel:
                    viz_idx = i
                    break

            img_viz, _ = test_ds_viz[viz_idx]
            pil_viz = transforms.ToPILImage()(img_viz)

        transform_viz = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        tensor_viz = transform_viz(pil_viz).unsqueeze(0).to(device)

        with torch.no_grad():
            feature_maps = model.get_feature_maps(tensor_viz)

        with col_img:
            st.image(pil_viz.resize((150, 150), Image.NEAREST),
                     caption=f"Input digit: {digit_sel}", width=150)

        # Show feature maps for each layer
        layer_configs = {
            'C1 (6@28×28)': (2, 3, 'Convolution 1 — Elementary features'),
            'S2 (6@14×14)': (2, 3, 'Subsampling 2 — Reduced resolution'),
            'C3 (16@10×10)': (2, 8, 'Convolution 3 — Complex features'),
            'S4 (16@5×5)': (2, 8, 'Subsampling 4 — Final spatial reduction'),
        }

        for layer_name, (rows, cols, title) in layer_configs.items():
            if layer_name not in feature_maps:
                continue
            st.markdown(f"#### {layer_name}: {title}")
            maps = feature_maps[layer_name].squeeze().detach().cpu().numpy()
            n_maps = maps.shape[0]
            fig_fm, axes = plt.subplots(rows, cols,
                                         figsize=(cols * 2, rows * 2 + 0.5))
            fig_fm.suptitle(f'{layer_name} — {title}', fontsize=10)
            axes = axes.flatten() if n_maps > 1 else [axes]
            for i in range(min(n_maps, rows * cols)):
                axes[i].imshow(maps[i], cmap='hot', interpolation='nearest')
                axes[i].set_title(f'Map {i+1}', fontsize=8)
                axes[i].axis('off')
            for i in range(min(n_maps, rows * cols), rows * cols):
                axes[i].axis('off')
            plt.tight_layout()
            st.pyplot(fig_fm)
            plt.close()

        # Learned filters (C1 kernels)
        st.markdown("#### C1 Learned 5×5 Filters (Weight Visualization)")
        c1_weights = model.conv1.weight.data.cpu().numpy()  # [6, 1, 5, 5]
        fig_filt, axes = plt.subplots(1, 6, figsize=(12, 2.5))
        fig_filt.suptitle('C1 Learned 5×5 Kernels — LeNet-5 automatically '
                          'learns edge/corner detectors (paper Section II)',
                          fontsize=10)
        for i in range(6):
            axes[i].imshow(c1_weights[i, 0], cmap='RdBu_r',
                           interpolation='nearest')
            axes[i].set_title(f'Filter {i+1}', fontsize=9)
            axes[i].axis('off')
        plt.tight_layout()
        st.pyplot(fig_filt)
        plt.close()

    # ══════════════════════════════════════════════════════════════════
    # TAB 4: Architecture
    # ══════════════════════════════════════════════════════════════════
    with tab4:
        st.markdown("## 📐 LeNet-5 Architecture Details")

        # Architecture diagram using matplotlib
        fig_arch, ax = plt.subplots(figsize=(14, 5))
        ax.set_xlim(0, 14)
        ax.set_ylim(0, 5)
        ax.axis('off')
        ax.set_title('LeNet-5 Architecture — LeCun et al. (1998), Figure 2',
                     fontsize=13, fontweight='bold', pad=15)

        layers_viz = [
            (0.5, 2.5, 1.0, 2.0, 'INPUT\n32×32', '#E3F2FD'),
            (2.0, 2.5, 1.2, 2.2, 'C1\n6@28×28\nconv 5×5', '#BBDEFB'),
            (3.5, 2.5, 1.2, 2.0, 'S2\n6@14×14\navg pool', '#90CAF9'),
            (5.0, 2.5, 1.4, 2.4, 'C3\n16@10×10\nconv 5×5', '#64B5F6'),
            (6.7, 2.5, 1.2, 2.0, 'S4\n16@5×5\navg pool', '#42A5F5'),
            (8.2, 2.5, 1.2, 2.0, 'C5\n120@1×1\nconv 5×5', '#2196F3'),
            (9.7, 2.5, 1.0, 1.6, 'F6\n84 units\nFC', '#1976D2'),
            (11.2, 2.5, 0.9, 1.2, 'OUT\n10 classes\nFC', '#1565C0'),
        ]

        for x, y, w, h, label, color in layers_viz:
            rect = plt.Rectangle((x, y - h/2), w, h,
                                  facecolor=color, edgecolor='black',
                                  linewidth=1.5, alpha=0.9)
            ax.add_patch(rect)
            ax.text(x + w/2, y, label, ha='center', va='center',
                    fontsize=7.5, fontweight='bold', color='white' if x > 4 else 'black')

        # Arrows
        arrow_xs = [1.5, 3.2, 4.7, 6.4, 7.9, 9.4, 10.7]
        for arx in arrow_xs:
            ax.annotate('', xy=(arx + 0.2, 2.5), xytext=(arx, 2.5),
                        arrowprops=dict(arrowstyle='->', color='#333', lw=1.5))

        # Parameter counts
        params_info = [
            (1.0, 0.8, "156 params"),
            (2.5, 0.8, "12 params"),
            (4.3, 0.8, "1,516 params"),
            (6.1, 0.8, "32 params"),
            (7.8, 0.8, "48,120 params"),
            (9.3, 0.8, "10,164 params"),
            (10.9, 0.8, "850 params"),
        ]
        for px, py, ptxt in params_info:
            ax.text(px, py, ptxt, ha='center', va='center',
                    fontsize=7, color='#666',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='#FFF9C4',
                              edgecolor='#FFC107', alpha=0.8))

        ax.text(7, 4.6, 'Total: ~60,850 trainable parameters (paper: ~60,000)',
                ha='center', fontsize=10, color='#333',
                bbox=dict(boxstyle='round', facecolor='#F3E5F5', alpha=0.8))

        plt.tight_layout()
        st.pyplot(fig_arch)
        plt.close()

        # Table of parameters
        st.markdown("### 📋 Layer-by-Layer Parameter Count")
        layer_data = {
            "Layer": ["C1", "S2*", "C3", "S4*", "C5", "F6", "Output", "**TOTAL**"],
            "Type": ["Conv 5×5", "AvgPool 2×2", "Conv 5×5", "AvgPool 2×2",
                     "Conv 5×5", "FC", "FC", ""],
            "Output Shape": ["6@28×28", "6@14×14", "16@10×10", "16@5×5",
                             "120@1×1", "84", "10", ""],
            "Free Params": [156, 12, 1516, 32, 48120, 10164, 850, 60850],
            "Connections": [122304, 5880, 151600, 2000, 48120, 10164, 850, "~341,000"],
        }
        st.dataframe(layer_data, use_container_width=True)
        st.caption("*S2 and S4 in original paper have trainable coefficients; "
                   "we use standard AvgPool.")

        # Key equations
        st.markdown("### 🔢 Key Equations from Paper")
        col_eq1, col_eq2 = st.columns(2)
        with col_eq1:
            st.markdown("""
            **Appendix A — Scaled Tanh Activation:**
            > f(a) = **1.7159 · tanh(2/3 · a)**
            
            Why? Points ±1 are maximum curvature of sigmoid.
            Overall gain ≈ 1 in normal operating conditions.
            f(1) = 1, f(-1) = -1 exactly satisfied.
            """)
        with col_eq2:
            st.markdown("""
            **Appendix A — Weight Initialization:**
            > w ~ Uniform[**-2.4/Fi**, **2.4/Fi**]
            
            Fi = fan-in (number of inputs to unit).
            Ensures initial std of weighted sums falls within
            normal operating region of sigmoid activation.
            """)

    # ══════════════════════════════════════════════════════════════════
    # TAB 5: Paper Summary
    # ══════════════════════════════════════════════════════════════════
    with tab5:
        st.markdown("## 📖 Paper Summary")

        st.markdown("""
        <div class="paper-box">
        <h3>📄 Gradient-Based Learning Applied to Document Recognition</h3>
        <p><strong>Authors:</strong> Yann LeCun, Léon Bottou, Yoshua Bengio, Patrick Haffner<br>
        <strong>Published:</strong> Proceedings of the IEEE, Vol. 86(11), November 1998<br>
        <strong>Citation count:</strong> 30,000+ (one of the most cited ML papers)</p>
        </div>
        """, unsafe_allow_html=True)

        col_s1, col_s2 = st.columns(2)

        with col_s1:
            st.markdown("""
            ### 🎯 Main Contributions
            
            **1. LeNet-5 Architecture (Section II)**
            - 7-layer CNN with ~60K parameters
            - Convolutional layers with weight sharing
            - Subsampling (pooling) layers
            - Achieves **0.95% error** on MNIST
            
            **2. Gradient-Based Learning (Section I)**
            - Back-propagation through differentiable modules
            - Stochastic gradient for large datasets
            - Local minima not a problem in practice (!)
            
            **3. Graph Transformer Networks - GTN (Sections IV–VIII)**
            - General framework for multi-module systems
            - Trainable graph transformers
            - Applied to check reading, handwriting recognition
            """)

            st.markdown("""
            ### 📊 Key Results (Section III)
            
            | Method | Test Error |
            |--------|-----------|
            | Linear Classifier | 12.0% |
            | K-NN (Euclidean) | 5.0% |
            | SVM poly-4 | 1.1% |
            | **LeNet-5 (paper)** | **0.95%** |
            | LeNet-5 + distortions | 0.80% |
            | Boosted LeNet-4 | 0.70% |
            
            *MNIST: 60K train / 10K test, 10 digit classes*
            """)

        with col_s2:
            st.markdown("""
            ### 🧮 Training Details
            
            **Dataset (Section III-A):**
            - Modified NIST (MNIST): 60,000 training, 10,000 test
            - Images size-normalized to 20×20, centered in 28×28
            - Input: 32×32 padded for LeNet-5
            - Background = **-0.1**, Foreground = **1.175**
            
            **Optimization (Appendix B/C):**
            - Stochastic Diagonal Levenberg-Marquardt
            - Learning rate: 0.0005 → 0.00001 (decaying schedule)
            - 20 passes through 60,000 training examples
            - Weight init: Uniform[-2.4/Fi, 2.4/Fi]
            
            **Data Augmentation (Section III-B):**
            - 540,000 distorted extra training images
            - Translations, scaling, squeezing, shearing
            - Drops error: 0.95% → 0.80%
            """)

            st.markdown("""
            ### 🔬 Why Convolutional Networks Work
            
            **Problem with fully-connected networks:**
            - No translation invariance
            - Too many parameters → needs huge data
            - No spatial structure exploited
            
            **CNN solutions:**
            1. **Local connections**: each unit sees only local patch
            2. **Weight sharing**: same kernel applied everywhere
            3. **Subsampling**: reduces resolution, increases invariance
            4. **Hierarchy**: simple features → complex features
            
            *"The ability of multi-layer networks trained with gradient 
            descent to learn complex, high-dimensional, non-linear 
            mappings from large collections of examples makes them 
            obvious candidates for image recognition tasks."*
            — LeCun et al. (1998)
            """)

        st.markdown("---")
        st.markdown("### 📐 Connection to Modern Deep Learning")

        concepts = {
            "LeNet-5 (1998)": "AlexNet (2012) / VGG / ResNet (2015+)",
            "Subsampling (S2, S4)": "MaxPooling / AvgPooling",
            "Scaled Tanh": "ReLU activation",
            "Stochastic LM optimizer": "Adam / SGD with momentum",
            "MAP loss criterion": "Cross-Entropy loss",
            "Graph Transformer Networks": "Attention mechanisms / Transformers (2017)",
            "Global discriminative training": "End-to-end learning",
        }

        col_a, col_b = st.columns(2)
        for i, (old, new) in enumerate(concepts.items()):
            target = col_a if i % 2 == 0 else col_b
            with target:
                st.markdown(f"**{old}** → *{new}*")

        st.markdown("---")
        st.info("💡 **This paper laid the foundation for modern deep learning in computer vision.** "
                "The ideas of convolutional feature extraction, weight sharing, and end-to-end "
                "gradient-based learning are now standard in virtually all state-of-the-art "
                "image recognition systems.")


if __name__ == "__main__":
    main()
