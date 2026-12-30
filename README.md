# Grad-CAM++ Implementation using PyTorch

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red)
![Computer Vision](https://img.shields.io/badge/Domain-Computer%20Vision-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 📌 Overview

This project implements **Gradient-weighted Class Activation Mapping Plus Plus (Grad-CAM++)**, a visual explainability technique for Convolutional Neural Networks (CNNs).

The primary objective of this project is to understand and visualize how a deep learning model makes image classification decisions by highlighting the important regions of an input image.

The implementation uses a pretrained **VGG16 model** from PyTorch's Torchvision library and generates class activation heatmaps using Grad-CAM++.

Unlike traditional classification models that only provide predicted labels, this project provides visual explanations that help interpret the model's decision-making process.

## 🎯 Objectives

- Implement the Grad-CAM++ algorithm using PyTorch.
- Load and utilize a pretrained VGG16 image classification model.
- Generate class activation heatmaps using gradients and feature maps.
- Visualize important image regions contributing to predictions.
- Understand the interpretability of deep learning models.
- Evaluate and test the implementation using dedicated testing and diagnostic scripts.

## ✨ Features

- **Grad-CAM++ Implementation:** Generates class-discriminative localization maps using gradient-based techniques.
- **Pretrained VGG16:** Uses a pretrained VGG16 architecture with ImageNet weights.
- **Image Classification:** Predicts image categories using the pretrained model.
- **Heatmap Visualization:** Highlights regions that contribute to the model's predictions.
- **Top-5 Predictions:** Displays the five most probable classification results.
- **Model Evaluation:** Includes scripts for evaluating classification and Grad-CAM performance.
- **Testing Utilities:** Provides scripts for testing model loading, data handling, hooks, and Grad-CAM functionality.
- **Dataset Inspection:** Includes utilities for inspecting and verifying dataset structure.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning framework |
| Torchvision | Pretrained models and image transformations |
| NumPy | Numerical computations |
| Matplotlib | Heatmap visualization |
| OpenCV | Image processing |
| Pillow | Image loading and manipulation |

## 📂 Project Structure

```text
GradCam_plus_plus_Implementation/
│
├── src/
│   ├── model.py
│   ├── gradcam_plus_plus.py
│   └── visualize.py
│
├── data/
│   └── sample.jpg
│
├── main.py
│
├── diagnose_gradcam.py
├── evaluate_classifier.py
├── evaluate_gradcam.py
│
├── inspect_cv.py
├── inspect_dataset.py
├── inspect_gradcam.py
├── inspect_pair.py
│
├── test_dataloader.py
├── test_dataset.py
├── test_gradcam.py
├── test_hooks.py
├── test_model.py
├── test_splits.py
│
├── verify_dataset.py
│
├── requirements.txt
├── run_demo.ps1
├── .gitignore
└── LICENSE
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Mandeep-pro/GradCam_plus_plus_Implementation.git
```

### 2. Navigate to the project directory

```bash
cd GradCam_plus_plus_Implementation
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**

```powershell
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

The project dependencies include:

```text
torch
torchvision
numpy
matplotlib
opencv-python
Pillow
```

## 🚀 Running the Project

### Step 1: Add an input image

Place your input image inside the `data/` directory.

The default image path configured in `main.py` is:

```text
data/sample.jpg
```

Make sure the image exists before executing the program.

### Step 2: Execute the main script

```bash
python main.py
```

### Step 3: View the results

The program performs the following operations:

1. Loads the pretrained VGG16 model.
2. Loads and preprocesses the input image.
3. Initializes the Grad-CAM++ implementation.
4. Generates the class activation heatmap.
5. Identifies the predicted ImageNet category.
6. Displays the heatmap visualization.
7. Calculates and displays the top-5 classification predictions.

## 🧠 Understanding Grad-CAM++

Grad-CAM++ is an explainable AI (XAI) technique designed to understand the predictions of convolutional neural networks.

It uses the gradients of the target class score with respect to convolutional feature maps to calculate the importance of different spatial locations.

The resulting activation map highlights the image regions that contribute most strongly to the selected class prediction.

### Working Pipeline

```text
       Input Image
            |
            v
     Image Preprocessing
            |
            v
      Pretrained VGG16
            |
            v
    Convolutional Feature Maps
            |
            v
       Gradient Calculation
            |
            v
       Grad-CAM++ Algorithm
            |
            v
      Activation Heatmap
            |
            v
     Heatmap Visualization
            |
            v
    Explainable Prediction
```

### Mathematical Formulation

Grad-CAM++ calculates the importance weights using higher-order gradient information.

The class-specific localization map can be expressed as:

\[
L^c_{\text{Grad-CAM++}}
=
\operatorname{ReLU}
\left(
\sum_k \alpha_k^c A^k
\right)
\]

Where:

- \(L^c\) represents the localization map for class \(c\).
- \(A^k\) represents the \(k\)-th feature map.
- \(\alpha_k^c\) represents the importance weight of feature map \(k\).
- ReLU retains positive contributions relevant to the target class.

The resulting heatmap is used to identify regions that influence the model's prediction.

## 🧪 Testing and Evaluation

The repository contains multiple scripts for testing and evaluating different components.

| Script | Purpose |
|---|---|
| `test_model.py` | Tests model loading and functionality |
| `test_gradcam.py` | Tests Grad-CAM++ implementation |
| `test_hooks.py` | Tests model hooks |
| `test_dataloader.py` | Tests data loading |
| `test_dataset.py` | Tests dataset functionality |
| `test_splits.py` | Tests dataset splits |
| `verify_dataset.py` | Verifies dataset structure |
| `evaluate_classifier.py` | Evaluates classifier performance |
| `evaluate_gradcam.py` | Evaluates Grad-CAM results |
| `diagnose_gradcam.py` | Diagnoses Grad-CAM behavior |
| `inspect_gradcam.py` | Inspects Grad-CAM outputs |
| `inspect_dataset.py` | Inspects dataset information |
| `inspect_cv.py` | Inspects computer vision components |
| `inspect_pair.py` | Inspects image pairs |

Run an individual script using:

```bash
python test_gradcam.py
```

Replace the filename with the script you want to execute.

## 📊 Expected Output

After successfully executing the project, the expected outputs include:

- Predicted image classification label.
- Top-5 predicted ImageNet categories.
- Class activation heatmap.
- Visualization of the important image regions.

The heatmap helps explain which spatial regions contribute to the model's classification decision.

*Note: Actual output depends on the input image and the pretrained model.*

## 🔍 Applications

Grad-CAM++ can be useful in several domains:

- Medical image analysis.
- Object recognition.
- Image classification.
- Computer vision research.
- Explainable Artificial Intelligence.
- Deep learning model interpretability.

## ⚠️ Limitations

- The current main implementation uses pretrained VGG16.
- Predictions depend on the ImageNet classes supported by the pretrained model.
- Heatmaps provide visual explanations rather than definitive proof of model reasoning.
- The quality of explanations depends on the selected target layer and model architecture.
- The default demonstration requires an input image at the configured path.

## 🔮 Future Improvements

Potential extensions of this project include:

- Support for additional CNN architectures such as ResNet and EfficientNet.
- Comparison between Grad-CAM, Grad-CAM++, and other explainability techniques.
- Improved heatmap normalization and visualization.
- Support for custom-trained classification models.
- Quantitative evaluation of localization performance.
- Development of an interactive visualization interface.

## 📚 References

1. Chattopadhay, A., Sarkar, A., Howlader, P., and Balasubramanian, V. N. (2018). **Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional Networks.** IEEE Winter Conference on Applications of Computer Vision (WACV).

   Paper: https://arxiv.org/abs/1710.11063

2. PyTorch Documentation: https://pytorch.org/docs/stable/index.html

3. Torchvision Documentation: https://pytorch.org/vision/stable/index.html

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.


---

⭐ If you find this project useful, consider giving the repository a star!

**Developed for learning, experimentation, and research in Explainable Artificial Intelligence (XAI) and Computer Vision.**
