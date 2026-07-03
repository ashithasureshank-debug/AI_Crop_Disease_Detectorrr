# AI-Powered Crop Disease Detection using Image Processing

This project uses deep learning to detect plant diseases from leaf images. It implements a Convolutional Neural Network (CNN) with transfer learning to classify multiple plant diseases and provides a Flask web interface for easy interaction.

## 🌱 Project Overview

The system can identify various plant diseases affecting crops like tomatoes, potatoes, and peppers. It uses computer vision techniques to analyze leaf images and provide instant diagnosis with treatment recommendations.

## 📁 Dataset

The model is trained on the PlantVillage dataset which contains images of healthy and diseased plants. The dataset is organized in separate folders for each disease class.

Dataset structure:

```
dataset/PlantVillage/
├── Tomato_Bacterial_spot/
├── Tomato_Early_blight/
├── Tomato_Late_blight/
├── Tomato_Leaf_Mold/
├── Tomato_Septoria_leaf_spot/
├── Tomato_Spider_mites_Two_spotted_spider_mite/
├── Tomato__Target_Spot/
├── Tomato__Tomato_YellowLeaf__Curl_Virus/
├── Tomato__Tomato_mosaic_virus/
├── Tomato_healthy/
├── Potato___Early_blight/
├── Potato___Late_blight/
├── Potato___healthy/
├── Pepper__bell___Bacterial_spot/
└── Pepper__bell___healthy/
```

## 🚀 Features

- **Deep Learning Model**: Uses MobileNetV2 with transfer learning for high accuracy
- **Real-time Prediction**: Instant disease detection from uploaded images
- **Treatment Recommendations**: Provides detailed treatment suggestions for each disease
- **Web Interface**: User-friendly Flask application for easy interaction
- **Image Preprocessing**: Automatic resizing, normalization, and augmentation

## 📦 Installation

1. Clone the repository:

   ```bash
   git clone <repository-url>
   cd AI_Crop_Disease_Detector
   ```

2. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

## ▶️ Usage

### 1. Train the Model

Run the training script to train the CNN model:

```bash
python train_model.py
```

This will:

- Load images from the dataset/PlantVillage directory
- Apply data augmentation
- Train the MobileNetV2 model
- Save the trained model as `model/universal_model.h5`
- Generate training history plots

### 2. Run the Web Application

Start the Flask web server:

```bash
cd app
python app.py
```

Then open your browser and go to `http://localhost:5000`

### 3. Using the Web Interface

1. Open the home page
2. Upload an image of a plant leaf
3. Click "Detect Disease"
4. View the prediction results including:
   - Disease name
   - Confidence percentage
   - Disease type (fungal, bacterial, viral, etc.)
   - Symptoms
   - Cause
   - Treatment recommendation

## 🏗️ Project Structure

```
AI_Crop_Disease_Detector/
├── app/
│   ├── app.py                 # Flask backend
│   ├── static/
│   │   ├── style.css          # Styling
│   │   └── uploads/           # Uploaded images
│   └── templates/
│       ├── index.html         # Upload page
│       └── result.html        # Prediction result
├── model/
│   └── universal_model.h5     # Trained model (generated after training)
├── utils/
│   ├── preprocess.py          # Image preprocessing functions
│   └── disease_info.json      # Disease information database
├── train_model.py             # Model training script
├── requirements.txt           # Dependencies
└── README.md                  # This file
```

## ⚙️ Technical Details

### Model Architecture

- **Base Model**: MobileNetV2 (pre-trained on ImageNet)
- **Transfer Learning**: Custom classification head added
- **Input Size**: 224x224 RGB images
- **Output**: Probability distribution over disease classes

### Training Process

- **Data Augmentation**: Rotation, shifting, flipping, zooming
- **Validation Split**: 80/20 train/validation split
- **Optimizer**: Adam with learning rate scheduling
- **Loss Function**: Categorical Crossentropy
- **Callbacks**: Early stopping and learning rate reduction

### Image Preprocessing

- Resize to 224x224 pixels
- Normalize pixel values to [0, 1]
- Apply augmentation for training data

## 🧪 Requirements

- Python 3.7+
- TensorFlow 2.x
- Flask
- OpenCV
- Pillow
- NumPy
- Matplotlib

See [requirements.txt](requirements.txt) for detailed package versions.

## 🛡️ Disclaimer

This tool provides AI-based predictions and should not replace professional agricultural advice. For critical decisions, always consult with agricultural experts.

## 🤝 Contributing

Contributions are welcome! Feel free to submit issues or pull requests.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.
