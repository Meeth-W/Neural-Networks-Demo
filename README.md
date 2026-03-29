# Neural Network Number Recognition

A handwritten digit recognition system powered by a Convolutional Neural Network (CNN) trained on the MNIST dataset. Draw a digit on the web canvas and the model predicts it in real-time.

Inspired by Erkaman/regl-cnn, this implementation is designed for educational purposes using Python, PyTorch, and Flask.

<img width="1906" height="1036" alt="image" src="https://github.com/user-attachments/assets/c329cab5-aac1-48b5-8a97-cdc866aa98b4" />

---

## Architecture

This project follows a client-server architecture where the frontend handles user interaction (drawing) and the backend handles image processing and neural network inference.

```mermaid
graph TD
    A[Web Frontend] -->|POST /predict | B(Flask Backend)
    B --> C{CNN Model}
    C -->|Output Scores| B
    B -->|JSON Result| A

    subgraph "Inference Pipeline"
    D[Canvas Image 280x280] --> E[Grayscale & Resize 28x28]
    E --> F[Normalize 0-1]
    F --> G[CNN Forward Pass]
    G --> H[Softmax Probabilities]
    end
```

---

## Theory and Implementation

### How the Neural Network Works

The core of this project is a Convolutional Neural Network (CNN). Unlike traditional neural networks that treat images as flat vectors, CNNs preserve the spatial structure of pixels by using filtering operations.

#### 1. Convolutional Layers
Convolutional layers use small kernels (filters) that slide across the image. Each filter learns to detect specific features like edges, curves, or textures. In our implementation, we use 16 filters of size 5x5. This allows the network to automatically extract high-level representations of the handwritten digits.

#### 2. Activation Functions (ReLU)
We use the Rectified Linear Unit (ReLU) activation function: f(x) = max(0, x). This introduces non-linearity into the model, allowing it to learn complex patterns. Without non-linearity, multiple layers would simply collapse into a single linear transformation.

#### 3. Pooling Layers
Max Pooling layers reduce the spatial dimensions of the feature maps. By taking the maximum value in a 2x2 window, the network becomes more robust to small translations in the input image—meaning a digit doesn't have to be perfectly centered to be recognized.

#### 4. Fully Connected Layers
After feature extraction through convolution and pooling, the 3D feature maps are flattened into a 1D vector. This vector is passed through dense (fully connected) layers which act as a classifier, mapping the learned features to one of the 10 possible digit classes (0-9).

#### 5. Dropout
During training, we randomly "drop out" (zero) 50% of the neurons in the dense layer. This forces the network to learn redundant representations and prevented it from over-relying on any single path, significantly reducing overfitting.

```mermaid
graph LR
    Input[Input 1x28x28] --> Conv[Conv 5x5, 16 filters]
    Conv --> ReLU1[ReLU]
    ReLU1 --> Pool[Max Pool 2x2]
    Pool --> Flat[Flatten 3136]
    Flat --> FC1[FC 64]
    FC1 --> ReLU2[ReLU]
    ReLU2 --> Drop[Dropout 50%]
    Drop --> FC2[FC 10]
    FC2 --> Softmax[Softmax]
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Training Data

To train the model, you must manually download the MNIST dataset in CSV format. 

1. Visit the [MNIST in CSV (Kaggle)](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv) page.
2. Download the `mnist_train.csv` and `mnist_test.csv` files.
3. Create a `dataset/` directory in the project root.
4. Place both CSV files inside the `dataset/` directory.

### 3. Train the Model

```bash
python train.py
```

The training script will load the CSV data, normalize it, and train the CNN. The final weights will be saved to `model/mnist_cnn.pth`.

### 4. Run the Web App

```bash
python app.py
```

Access the UI at http://localhost:5000.

---

## Project Structure

```text
Neural Networks Demo/
├── dataset/                  # MNIST data (manually installed)
├── model/                    # Saved model weights
├── static/                   # Web frontend assets
│   ├── index.html            # UI Structure
│   ├── css/styles.css        # Styling (Tailwind)
│   └── js/app.js             # Canvas logic
├── train.py                  # Training pipeline
├── model_definition.py       # CNN architecture
├── app.py                    # Flask server
├── requirements.txt          # Python dependencies
└── README.md                 # Documentation
```

---

## Educational Value

Every source file in this project is heavily documented to explain the mathematical intuition and implementation details of modern deep learning. This repository serves as a bridge between high-level theory and a practical, interactive application.
