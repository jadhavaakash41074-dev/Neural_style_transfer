# 🎨 StyleForge AI – Neural Style Transfer

**Transform ordinary photos into artistic masterpieces using Deep Learning!**

StyleForge AI is a web-based Neural Style Transfer application built with **PyTorch** and **Adaptive Instance Normalization (AdaIN)**. It combines the content of one image with the artistic style of another while preserving the original image structure.

🌐 **Live Demo:** https://neural-style-transfer-dfyl.onrender.com/

🐙 **GitHub Repository:** https://github.com/jadhava41074-dev/Neural_style_transfer

> **Note:** The application is hosted on Render's free tier. The initial load may take approximately 30–50 seconds.

---

## ✨ Features

- **Arbitrary Style Transfer:** Apply different artistic styles to any content image.
- **Fast Style Transformation:** Uses AdaIN to transfer artistic styles without retraining the model for each image.
- **Style Strength Control:** Adjust style intensity using an interactive slider (0.0–1.0).
- **Content Preservation:** Maintains the structure and important details of the original image.
- **Web-Based Interface:** Upload content and style images through a user-friendly interface.
- **Live Deployment:** Access the application online without setting up the project locally.

---

## 🧠 Model Architecture

The project implements a Neural Style Transfer model based on **Adaptive Instance Normalization (AdaIN)**.

**Architecture:** VGG-based Encoder-Decoder Network

**How it works:**

1. The VGG encoder extracts feature representations from the content and style images.
2. AdaIN aligns the channel-wise mean and variance of content features with those of style features.
3. The decoder reconstructs the stylized image from the transformed features.
4. A style strength parameter controls the balance between the original content and transferred style.

### Training Details

| Parameter | Details |
|---|---|
| Framework | PyTorch |
| Architecture | VGG-based Encoder-Decoder |
| Core Technique | Adaptive Instance Normalization (AdaIN) |
| Content Images | 3,000 |
| Style Images | 2,983 |
| Total Training Images | 5,983 |
| Training Epochs | 100 |

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Model Architecture | AdaIN, VGG |
| Image Processing | Torchvision, Pillow (PIL) |
| Backend | Flask |
| Frontend | HTML5, CSS3, JavaScript |
| Deployment | Render |
| Version Control | Git, GitHub |

---

## 🏗️ Project Structure

```text
Neural_style_transfer/
│
├── Utils/                   # Utility scripts and model helpers
├── examples/                # Sample content and style images
├── static/
│   └── uploads/              # Temporarily stored uploaded images
├── templates/                # HTML templates
│
├── app.py                    # Flask application
├── train.py                  # AdaIN model training
├── prep_data.py              # Dataset preparation
├── pick_best.py              # Model checkpoint evaluation
├── requirements.txt          # Project dependencies
├── Procfile                  # Deployment configuration
└── README.md
```

---

## 🚀 Getting Started

Follow these steps to run StyleForge AI locally.

### 1. Clone the Repository

```bash
git clone https://github.com/jadhava41074-dev/Neural_style_transfer.git

cd Neural_style_transfer
```

### 2. Create a Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add Trained Model Weights

Make sure the trained `.pth` model weights are available in the directory expected by the application.

### 5. Run the Application

```bash
python app.py
```

### 6. Open in Browser

Visit:

```text
http://localhost:5000
```

---

## 📸 Application Preview

<!-- Add your project screenshots here -->

You can add screenshots of:
- Main application interface
- Content and style image uploads
- Style strength slider
- Generated stylized image

Example:

```markdown
![StyleForge AI Preview](screenshots/homepage.png)
```

---

## 🎯 Key Learnings

- Implementing Neural Style Transfer using PyTorch.
- Understanding Adaptive Instance Normalization (AdaIN).
- Building and training a VGG-based Encoder-Decoder architecture.
- Working with image datasets and preprocessing pipelines.
- Integrating deep learning models with Flask applications.
- Deploying a machine learning application using Render.

---

## 🤝 Contributing

Contributions, suggestions, and bug reports are welcome!

Feel free to open an issue or submit a pull request.

---

## 📬 Connect With Me

**Akash Jadhav**

- **GitHub:** https://github.com/jadhava41074-dev
- **LinkedIn:** https://www.linkedin.com/in/aakash-jadhav-supadu/

---

⭐ If you find this project interesting, consider giving it a star!
