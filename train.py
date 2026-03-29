"""
==============================================================================
CNN Training Script for Handwritten Digit Recognition
==============================================================================

This script trains a Convolutional Neural Network (CNN) on the MNIST dataset
to recognize handwritten digits (0-9).

Training Process Overview:
  1. Load MNIST data from CSV files
  2. Preprocess: normalize pixel values from [0, 255] to [0, 1]
  3. Create PyTorch DataLoaders for batched training
  4. Train the CNN using Adam optimizer and NLL loss
  5. Evaluate on test set
  6. Save the trained model weights

What You'll Learn:
  - How to load and preprocess image data for neural networks
  - How training works: forward pass → loss → backward pass → weight update
  - How to evaluate model performance on unseen test data
  - How to save/load model weights for later use

Usage:
  python train.py

Reference:
  Based on https://github.com/Erkaman/regl-cnn/blob/gh-pages/scripts/create_cnn.py
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Import our CNN model definition
from model_definition import DigitRecognitionCNN


# ==============================================================================
# Configuration
# ==============================================================================
# These hyperparameters control how the network trains.
# Feel free to experiment with different values!

BATCH_SIZE = 50        # Number of samples processed before updating weights
                       # (Matching the reference repo's batch size of 50)

EPOCHS = 10            # Number of complete passes through the training data
                       # More epochs = more learning, but risk of overfitting

LEARNING_RATE = 1e-4   # How much to adjust weights on each update (0.0001)
                       # Too high → unstable training
                       # Too low → very slow learning
                       # Adam optimizer adapts this per-parameter

LOG_INTERVAL = 100     # Print training progress every N batches


# ==============================================================================
# Device Selection
# ==============================================================================
def get_device():
    """
    Select the best available computing device.

    Priority: CUDA GPU → CPU

    Using a GPU dramatically speeds up training because:
    - Matrix multiplications in neural networks are highly parallelizable
    - GPUs have thousands of cores optimized for parallel math
    - A GPU can be 10-50x faster than CPU for deep learning

    Returns:
        torch.device: The selected computing device
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("💻 Using CPU (training will be slower)")
    return device


# ==============================================================================
# Data Loading
# ==============================================================================
def load_mnist_csv(filepath):
    """
    Load MNIST data from a CSV file.

    CSV Format:
      - Column 0: Label (digit 0-9)
      - Columns 1-784: Pixel values (0-255) for each of the 28×28 = 784 pixels

    Preprocessing Steps:
      1. Read CSV into a pandas DataFrame
      2. Separate labels (column 0) from pixel data (columns 1-784)
      3. Normalize pixel values: divide by 255 to get range [0, 1]
         - Neural networks work better with small input values
         - Keeps gradients in a reasonable range during training
      4. Reshape flat pixel array (784,) into image format (1, 28, 28)
         - 1 = single channel (grayscale)
         - 28×28 = image dimensions
      5. Convert to PyTorch tensors

    Args:
        filepath (str): Path to the CSV file

    Returns:
        tuple: (images_tensor, labels_tensor)
            - images: FloatTensor of shape (N, 1, 28, 28), values in [0, 1]
            - labels: LongTensor of shape (N,), values in {0, 1, ..., 9}
    """
    print(f"📂 Loading data from: {filepath}")

    # Step 1: Read CSV
    # Some MNIST CSV files have a header row (e.g., "label,1x1,1x2,..."),
    # while others don't. We detect this by checking if the first cell is numeric.
    with open(filepath, 'r') as f:
        first_line = f.readline().strip()

    # If the first value is not a digit, it's a header row
    first_value = first_line.split(',')[0]
    has_header = not first_value.isdigit()

    df = pd.read_csv(filepath, header=0 if has_header else None)
    print(f"   Loaded {len(df)} samples (header {'detected and skipped' if has_header else 'not present'})")

    # Step 2: Separate labels and pixel data
    labels = df.iloc[:, 0].values                  # First column = digit label
    pixels = df.iloc[:, 1:].values.astype(np.float32)  # Remaining = pixel values

    # Step 3: Normalize pixel values from [0, 255] to [0, 1]
    # This is crucial for training stability!
    # Raw pixel values (0-255) would cause very large activations and gradients
    pixels = pixels / 255.0

    # Step 4: Reshape from flat (784,) to image format (1, 28, 28)
    # The "1" is the channel dimension (grayscale = 1 channel, RGB = 3 channels)
    images = pixels.reshape(-1, 1, 28, 28)

    # Step 5: Convert numpy arrays to PyTorch tensors
    images_tensor = torch.FloatTensor(images)
    labels_tensor = torch.LongTensor(labels)

    print(f"   Image tensor shape: {images_tensor.shape}")
    print(f"   Labels tensor shape: {labels_tensor.shape}")
    print(f"   Label distribution: {np.bincount(labels)}")

    return images_tensor, labels_tensor


# ==============================================================================
# Training Loop
# ==============================================================================
def train(model, device, train_loader, optimizer, epoch):
    """
    Train the model for one epoch (one complete pass through the training data).

    Training Steps (repeated for each batch):
    ┌─────────────────────────────────────────────────────────────┐
    │ 1. FORWARD PASS: Feed images through the network           │
    │    → Get predicted probabilities for each digit class       │
    │                                                             │
    │ 2. COMPUTE LOSS: Compare predictions with true labels       │
    │    → NLL Loss measures how wrong the predictions are        │
    │                                                             │
    │ 3. BACKWARD PASS (Backpropagation): Compute gradients       │
    │    → Calculate how each weight contributed to the error     │
    │                                                             │
    │ 4. UPDATE WEIGHTS: Adjust weights to reduce the error       │
    │    → Adam optimizer applies smart learning rate per param   │
    └─────────────────────────────────────────────────────────────┘

    Args:
        model: The CNN model
        device: Computing device (CPU or GPU)
        train_loader: DataLoader providing batches of training data
        optimizer: Adam optimizer instance
        epoch: Current epoch number (for logging)
    """
    # Set model to training mode
    # This enables dropout and batch normalization updates
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        # Move data to the selected device (CPU or GPU)
        data, target = data.to(device), target.to(device)

        # --- Step 0: Zero the gradients ---
        # Gradients accumulate by default in PyTorch, so we must reset them
        # before each batch. Otherwise, gradients from previous batches would
        # be added to the current gradients, leading to incorrect updates.
        optimizer.zero_grad()

        # --- Step 1: Forward pass ---
        # Feed the batch of images through the network
        # output shape: (batch_size, 10) — log-probabilities for each class
        output = model(data)

        # --- Step 2: Compute loss ---
        # Negative Log-Likelihood (NLL) Loss:
        #   loss = -log(predicted_probability_of_correct_class)
        # If the model is confident and correct, loss is small (~0)
        # If the model is wrong or uncertain, loss is large
        loss = nn.functional.nll_loss(output, target)

        # --- Step 3: Backward pass (backpropagation) ---
        # Compute gradients: how much each weight contributed to the loss
        # This uses the chain rule of calculus to propagate error backwards
        # through all layers of the network
        loss.backward()

        # --- Step 4: Update weights ---
        # Adam optimizer adjusts each weight based on its gradient
        # It also maintains momentum and adaptive learning rates per parameter
        optimizer.step()

        # --- Tracking metrics ---
        total_loss += loss.item()
        pred = output.argmax(dim=1)  # Get the predicted digit (highest probability)
        correct += pred.eq(target).sum().item()
        total += target.size(0)

        # --- Progress logging (every LOG_INTERVAL batches) ---
        if batch_idx % LOG_INTERVAL == 0:
            accuracy = 100. * correct / total
            print(
                f"  Epoch {epoch} [{batch_idx * len(data):>5d}/{len(train_loader.dataset)}] "
                f"Loss: {loss.item():.4f}  Accuracy: {accuracy:.1f}%"
            )

    # Epoch summary
    epoch_accuracy = 100. * correct / total
    avg_loss = total_loss / len(train_loader)
    print(f"  ── Epoch {epoch} Summary: Avg Loss: {avg_loss:.4f}, Accuracy: {epoch_accuracy:.1f}%")


# ==============================================================================
# Evaluation
# ==============================================================================
def evaluate(model, device, test_loader):
    """
    Evaluate the model on the test set.

    During evaluation:
    - Dropout is disabled (model.eval())
    - No gradients are computed (torch.no_grad())
    - We measure accuracy and loss on unseen test data

    The test accuracy tells us how well the model generalizes to new data
    it has never seen during training. A large gap between training and test
    accuracy indicates overfitting.

    Args:
        model: The trained CNN model
        device: Computing device
        test_loader: DataLoader providing batches of test data

    Returns:
        float: Test accuracy as a percentage (0-100)
    """
    # Set model to evaluation mode (disables dropout)
    model.eval()

    test_loss = 0
    correct = 0

    # Disable gradient computation for efficiency
    # We don't need gradients during evaluation (no weight updates)
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)

            # Forward pass only (no backward pass needed for evaluation)
            output = model(data)

            # Accumulate loss
            test_loss += nn.functional.nll_loss(output, target, reduction='sum').item()

            # Count correct predictions
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()

    # Calculate final metrics
    test_loss /= len(test_loader.dataset)
    accuracy = 100. * correct / len(test_loader.dataset)

    print(f"\n{'='*60}")
    print(f"  TEST RESULTS")
    print(f"{'='*60}")
    print(f"  Average Loss: {test_loss:.4f}")
    print(f"  Accuracy: {correct}/{len(test_loader.dataset)} ({accuracy:.2f}%)")
    print(f"{'='*60}\n")

    return accuracy


# ==============================================================================
# Main Training Pipeline
# ==============================================================================
def main():
    """
    Main function that orchestrates the complete training pipeline:

    1. Setup device (GPU or CPU)
    2. Load and preprocess MNIST data
    3. Create data loaders for batched training
    4. Initialize the CNN model
    5. Train for multiple epochs
    6. Evaluate on test set
    7. Save trained model weights
    """
    print("=" * 60)
    print("  🧠 Neural Network Training — Digit Recognition")
    print("=" * 60)
    print()

    # --- Step 1: Device setup ---
    device = get_device()
    print()

    # --- Step 2: Load data ---
    base_dir = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(base_dir, "dataset", "mnist_train.csv")
    test_path = os.path.join(base_dir, "dataset", "mnist_test.csv")

    # Check that data files exist
    if not os.path.exists(train_path):
        print(f"❌ Training data not found at: {train_path}")
        print("   Please run 'python download_data.py' first!")
        return

    if not os.path.exists(test_path):
        print(f"❌ Test data not found at: {test_path}")
        print("   Please run 'python download_data.py' first!")
        return

    print("Loading training data...")
    train_images, train_labels = load_mnist_csv(train_path)
    print()
    print("Loading test data...")
    test_images, test_labels = load_mnist_csv(test_path)
    print()

    # --- Step 3: Create DataLoaders ---
    # DataLoaders handle:
    #   - Batching: group samples into mini-batches
    #   - Shuffling: randomize order each epoch (important for training!)
    #   - Efficient data loading
    train_dataset = TensorDataset(train_images, train_labels)
    test_dataset = TensorDataset(test_images, test_labels)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True    # Shuffle training data each epoch to prevent
                        # the model from learning the order of samples
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1000,   # Larger batch for evaluation (no memory needed for gradients)
        shuffle=False      # No need to shuffle test data
    )

    print(f"Training batches: {len(train_loader)} (batch size: {BATCH_SIZE})")
    print(f"Test batches: {len(test_loader)}")
    print()

    # --- Step 4: Initialize model ---
    model = DigitRecognitionCNN().to(device)
    print(f"Model architecture:\n{model}")
    print()

    # Count total trainable parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params:,}")
    print(f"  conv1 weights: {16 * 1 * 5 * 5:,} + {16:,} bias = {16 * 1 * 5 * 5 + 16:,}")
    print(f"  fc1 weights:   {14 * 14 * 16 * 64:,} + {64:,} bias = {14 * 14 * 16 * 64 + 64:,}")
    print(f"  fc2 weights:   {64 * 10:,} + {10:,} bias = {64 * 10 + 10:,}")
    print()

    # --- Step 5: Set up optimizer ---
    # Adam (Adaptive Moment Estimation) optimizer:
    #   - Maintains per-parameter learning rates
    #   - Uses momentum (running average of gradients) for stability
    #   - Generally works well with default settings
    #   - Learning rate of 1e-4 matches the reference implementation
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- Step 6: Training loop ---
    print("=" * 60)
    print("  Starting Training")
    print("=" * 60)
    print()

    best_accuracy = 0
    for epoch in range(1, EPOCHS + 1):
        print(f"{'─'*60}")
        print(f"  EPOCH {epoch}/{EPOCHS}")
        print(f"{'─'*60}")

        # Train for one epoch
        train(model, device, train_loader, optimizer, epoch)

        # Evaluate on test set
        accuracy = evaluate(model, device, test_loader)

        # Track best accuracy
        if accuracy > best_accuracy:
            best_accuracy = accuracy

    # --- Step 7: Save the trained model ---
    model_dir = os.path.join(base_dir, "model")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "mnist_cnn.pth")

    # Save model weights (state_dict) — this is the recommended way in PyTorch
    # It saves only the learned parameters, not the model architecture
    # This makes the file smaller and more portable
    torch.save(model.state_dict(), model_path)

    print(f"💾 Model saved to: {model_path}")
    print(f"   File size: {os.path.getsize(model_path) / 1024:.1f} KB")
    print(f"   Best test accuracy: {best_accuracy:.2f}%")
    print()
    print("🎉 Training complete! You can now run 'python app.py' to start the web app.")


if __name__ == "__main__":
    main()
