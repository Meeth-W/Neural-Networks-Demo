"""
==============================================================================
CNN Model Definition for Handwritten Digit Recognition
==============================================================================

This module defines the Convolutional Neural Network (CNN) architecture used
to recognize handwritten digits (0-9) from 28×28 grayscale images.

Architecture Overview (inspired by https://github.com/Erkaman/regl-cnn):
  Input (1×28×28) grayscale image
    → Conv2D (5×5 kernel, 16 filters, padding='same') + ReLU
    → MaxPool2D (2×2, stride=2)   →  output: 16×14×14
    → Flatten                      →  output: 3136
    → Fully Connected (3136 → 64) + ReLU
    → Dropout (50% during training)
    → Fully Connected (64 → 10)
    → Softmax (applied during inference)

This is a relatively simple CNN that achieves ~97-98% accuracy on MNIST,
making it ideal for educational purposes while still being practical.

Key Concepts Demonstrated:
  - Convolutional layers: Learn spatial patterns (edges, curves, shapes)
  - Pooling layers: Reduce spatial dimensions, add translation invariance
  - Fully connected layers: Map learned features to class predictions
  - Dropout: Regularization technique to prevent overfitting
  - Softmax: Convert raw scores to probability distribution
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DigitRecognitionCNN(nn.Module):
    """
    A Convolutional Neural Network for recognizing handwritten digits.

    This network takes a 28×28 grayscale image as input and outputs
    probabilities for each digit class (0-9).

    The architecture follows the classic pattern:
      CONVOLUTION → ACTIVATION → POOLING → FLATTEN → DENSE → OUTPUT

    Attributes:
        conv1 (nn.Conv2d): First convolutional layer (1→16 channels, 5×5 kernel)
        fc1 (nn.Linear): First fully connected layer (3136→64 neurons)
        fc2 (nn.Linear): Output layer (64→10 neurons, one per digit)
        dropout (nn.Dropout): Dropout layer for regularization (50%)
    """

    def __init__(self):
        """
        Initialize the CNN layers.

        Layer-by-layer breakdown:

        1. conv1: Convolutional layer
           - Input channels: 1 (grayscale image)
           - Output channels: 16 (learn 16 different 5×5 filters)
           - Kernel size: 5×5 (each filter looks at a 5×5 patch)
           - Padding: 2 (keeps spatial dimensions the same: 28×28 → 28×28)

           Why 16 filters? Each filter learns to detect a different visual
           pattern. With 16 filters, the network can detect edges, curves,
           corners, and other basic shapes needed to distinguish digits.

        2. fc1: Fully connected layer
           - Input: 14×14×16 = 3136 (flattened feature maps after pooling)
           - Output: 64 neurons
           - This layer combines spatial features into higher-level concepts.

        3. fc2: Output layer
           - Input: 64 neurons
           - Output: 10 neurons (one score per digit class 0-9)

        4. dropout: Regularization
           - During training, randomly zeros 50% of neurons
           - This prevents the network from relying too heavily on any
             single neuron, improving generalization to new data
        """
        super(DigitRecognitionCNN, self).__init__()

        # --- Convolutional Layer ---
        # Learns 16 spatial filters of size 5×5
        # padding=2 ensures output is same size as input (28×28 → 28×28)
        # Formula: output_size = (input_size - kernel_size + 2*padding) / stride + 1
        #          output_size = (28 - 5 + 2*2) / 1 + 1 = 28
        self.conv1 = nn.Conv2d(
            in_channels=1,     # Grayscale image has 1 channel
            out_channels=16,   # Learn 16 different filters
            kernel_size=5,     # Each filter is 5×5 pixels
            padding=2          # Pad input to maintain spatial dimensions
        )

        # --- Fully Connected Layer 1 ---
        # After conv1 (28×28×16) and max_pool (14×14×16), we flatten to 3136
        # Then map down to 64 neurons (a compressed representation)
        self.fc1 = nn.Linear(
            in_features=14 * 14 * 16,  # 3136 = flattened pooled feature maps
            out_features=64            # Compressed representation
        )

        # --- Output Layer ---
        # Maps 64 features to 10 digit classes (0, 1, 2, ..., 9)
        self.fc2 = nn.Linear(
            in_features=64,
            out_features=10   # One output per digit class
        )

        # --- Dropout Layer ---
        # Randomly zeros 50% of inputs during training to prevent overfitting
        # During evaluation (model.eval()), dropout is automatically disabled
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        """
        Forward pass: process input image through the network.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 1, 28, 28)
                             Each value is a pixel intensity in range [0, 1]

        Returns:
            torch.Tensor: Log-softmax probabilities of shape (batch_size, 10)
                         Each position corresponds to a digit (0-9)

        Processing steps:
            1. Convolution: Apply 16 learned 5×5 filters
               → Detects edges, curves, and patterns in the image
               → Output shape: (batch, 16, 28, 28)

            2. ReLU activation: f(x) = max(0, x)
               → Introduces non-linearity (without it, stacking layers
                 would be equivalent to a single linear transformation)
               → Keeps positive values, zeros out negatives
               → Output shape: (batch, 16, 28, 28)

            3. Max Pooling (2×2): Take the maximum value in each 2×2 window
               → Reduces spatial dimensions by half (28→14)
               → Provides small translation invariance (slight shifts
                 in the digit position won't change the output much)
               → Output shape: (batch, 16, 14, 14)

            4. Flatten: Reshape 3D feature maps into 1D vector
               → Required to feed into fully connected layers
               → 16 × 14 × 14 = 3136 values

            5. FC1 + ReLU: Linear transformation + non-linearity
               → Combines spatial features into abstract concepts
               → "This pattern of edges looks like the digit 3"
               → Output: 64 values

            6. Dropout: Randomly zero 50% of values (training only)
               → Forces the network to learn redundant representations
               → Output: 64 values (fewer active during training)

            7. FC2: Final linear transformation to 10 class scores
               → Each output neuron represents confidence for one digit

            8. Log-Softmax: Convert scores to log-probabilities
               → log(softmax(x)) is numerically more stable than
                 computing softmax then taking log separately
               → Used with NLLLoss for training
        """
        # Step 1-2: Convolution + ReLU activation
        # x shape: (batch, 1, 28, 28) → (batch, 16, 28, 28)
        x = F.relu(self.conv1(x))

        # Step 3: Max pooling to reduce spatial dimensions
        # x shape: (batch, 16, 28, 28) → (batch, 16, 14, 14)
        x = F.max_pool2d(x, kernel_size=2, stride=2)

        # Step 4: Flatten the feature maps into a 1D vector
        # x shape: (batch, 16, 14, 14) → (batch, 3136)
        x = x.view(x.size(0), -1)

        # Step 5: First fully connected layer + ReLU
        # x shape: (batch, 3136) → (batch, 64)
        x = F.relu(self.fc1(x))

        # Step 6: Dropout (only active during training)
        # Randomly zeros ~50% of the 64 values
        x = self.dropout(x)

        # Step 7: Output layer
        # x shape: (batch, 64) → (batch, 10)
        x = self.fc2(x)

        # Step 8: Log-softmax to get log-probabilities
        # Used with nn.NLLLoss() during training
        # For inference, use torch.exp() to get actual probabilities
        return F.log_softmax(x, dim=1)
