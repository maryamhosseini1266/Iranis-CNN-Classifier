## 🇮🇷 Iranis Image Classification using CNN (PyTorch)

### 📌 Project Overview
This project implements a *Convolutional Neural Network (CNN) using PyTorch to classify images from the Iranis Dataset*.  
The model is trained on a subset of the dataset and evaluated using validation accuracy and loss metrics.

The goal of this project is to build a deep learning pipeline that:

- Loads and preprocesses image data  
- Splits dataset into training and validation sets  
- Defines and trains a CNN model  
- Evaluates performance using accuracy and loss  
- Uses GPU acceleration if available  

---

## ⚙️ Technologies & Libraries Used

- Python 3.x  
- PyTorch  
- Torchvision  
- NumPy  
- Matplotlib  
- Scikit-learn  
- Seaborn  
- PIL  

---

## 🗂️ Dataset

- *Dataset Path:

  Iranis-dataset-master1/DataSet_Images
  
- The dataset is loaded using `torchvision.datasets.ImageFolder`.
- Images are resized to 64×64.
- Only 20% of the dataset is used (for faster experimentation).
- The dataset is automatically split into:
  - 80% Training
  - 20% Validation

---

## 🔄 Data Preprocessing

### ✅ Training Transformations
- Resize to 64×64  
- Random Rotation (±5 degrees)  
- Convert to Tensor  
- Normalize using ImageNet mean & std  

### ✅ Validation Transformations
- Resize to 64×64  
- Convert to Tensor  
- Normalize  

---

## 🧠 Model Architecture

### 🔹 CNN Structure (IranisCNN)

The network consists of:

#### Convolutional Layers:
- 4 Convolution blocks:
  - Conv2D
  - Batch Normalization
  - ReLU Activation
  - MaxPooling
  - Dropout (for regularization)
- Final Adaptive Average Pooling

#### Fully Connected Layers:
- Linear (256 → 512)
- ReLU + Dropout
- Linear (512 → 256)
- ReLU + Dropout
- Output Layer (256 → num_classes)

---

### 🏗️ Model Summary

Input Shape:

3 × 64 × 64

Output:

Number of dataset classes

Loss Function:

CrossEntropyLoss

Optimizer:

Adam (learning rate = 0.001)

Epochs:

5

Batch Size:

128

---

## 🚀 Training Process

During training:

1. Model is set to `train()` mode.
2. Forward pass is computed.
3. Loss is calculated.
4. Backpropagation is applied.
5. Parameters are updated using Adam optimizer.
6. Training loss is recorded.

---

## ✅ Validation Process

During validation:

- Model runs in `eval()` mode.
- No gradient computation (`torch.no_grad()`).
- Validation loss is calculated.
- Accuracy is computed using:

\[
Accuracy = \frac{Correct Predictions}{Total Samples} \times 100
\]

---

## 📊 Metrics Collected

- Training Loss (per epoch)
- Validation Loss (per epoch)
- Validation Accuracy (per epoch)

These metrics help evaluate model performance and detect overfitting.

---

## 💻 Device Configuration

The model automatically selects:

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

✅ Uses GPU if available  
✅ Falls back to CPU otherwise  

---

## 🎯 Key Features of This Project

- Clean and modular PyTorch implementation  
- Proper train/validation split  
- Data augmentation  
- Batch normalization and dropout  
- GPU support  
- Performance tracking  

---

## 📈 Possible Improvements

- Train on 100% of the dataset  
- Increase number of epochs  
- Add learning rate scheduler  
- Implement Early Stopping  
- Save best model weights  
- Add confusion matrix visualization  
- Use pretrained models (Transfer Learning)  

---

## 📌 How to Run

1. Install dependencies:
   pip install torch torchvision matplotlib seaborn scikit-learn
   

2. Set the correct dataset path in:
   data_dir = "YOUR_DATASET_PATH"
   

3. Run the script:
   python train.py
   

---

## ✅ Project Status

🎉 Project completed successfully!*

The CNN model was trained and validated on the Iranis dataset using PyTorch, demonstrating a complete deep learning workflow from preprocessing to evaluation.

---