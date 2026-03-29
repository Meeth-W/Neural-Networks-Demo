"""
==============================================================================
Flask Web Server for Digit Recognition
==============================================================================

This module provides the web backend for the digit recognition application.
It serves the frontend UI and exposes a REST API endpoint for predictions.

API Endpoints:
  GET  /              → Serves the main drawing UI (index.html)
  POST /predict       → Accepts a canvas image, returns digit prediction

How the Prediction Pipeline Works:
  1. Browser sends the canvas drawing as a base64-encoded PNG image
  2. Server decodes the base64 string into raw image bytes
  3. Image is converted to grayscale and resized to 28×28 pixels
  4. Pixel values are normalized to [0, 1] range
  5. Image is fed through the trained CNN model
  6. Model outputs probabilities for each digit (0-9)
  7. Server returns the predicted digit and all confidence scores as JSON

Usage:
  python app.py

  Then open http://localhost:5000 in your browser.
"""

import os
import io
import base64
import numpy as np
from PIL import Image, ImageOps
import torch
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# Import our CNN model definition
from model_definition import DigitRecognitionCNN


# ==============================================================================
# Flask App Setup
# ==============================================================================

# Create Flask application
# static_folder points to our frontend files (HTML, CSS, JS)
app = Flask(
    __name__,
    static_folder='static',
    static_url_path='/static'
)

# Enable Cross-Origin Resource Sharing (CORS)
# This allows the frontend to make API calls to our server
# In production, you'd want to restrict this to specific origins
CORS(app)


# ==============================================================================
# Model Loading
# ==============================================================================

def load_model():
    """
    Load the trained CNN model from disk.

    The model weights were saved during training (train.py) as a state_dict,
    which contains all learned parameters (conv filters, FC weights, biases).

    We load the model in evaluation mode (model.eval()) which:
    - Disables dropout (all neurons active during inference)
    - Disables batch normalization updates (if any)

    Returns:
        tuple: (model, device) — the loaded model and the computing device
    """
    # Select computing device (GPU if available, otherwise CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Using device: {device}")

    # Create a new model instance (empty weights)
    model = DigitRecognitionCNN()

    # Load the trained weights from the saved file
    model_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "model",
        "mnist_cnn.pth"
    )

    if not os.path.exists(model_path):
        print(f"⚠️  Model file not found at: {model_path}")
        print("   Please run 'python train.py' first to train the model!")
        return None, device

    # Load saved weights into the model
    # map_location ensures it works even if the model was trained on GPU
    # but we're now running on CPU (or vice versa)
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )

    # Set to evaluation mode (disables dropout)
    model.eval()

    # Move model to the computing device
    model = model.to(device)

    print(f"✅ Model loaded from: {model_path}")
    return model, device


# Load model at startup (runs once when server starts)
model, device = load_model()


# ==============================================================================
# Image Preprocessing
# ==============================================================================

def preprocess_canvas_image(image_data_base64):
    """
    Preprocess a base64-encoded canvas image for model prediction.

    The canvas in the browser is typically 280×280 pixels with a black background
    and white drawing. We need to convert this to the format the model expects:
    a 28×28 grayscale image with values in [0, 1].

    Processing steps:
    ┌─────────────────────────────────────────────────────┐
    │ 1. Decode base64 → raw image bytes                  │
    │ 2. Open as PIL Image                                │
    │ 3. Convert to grayscale (L mode — single channel)   │
    │ 4. Resize to 28×28 pixels (MNIST resolution)        │
    │ 5. Convert to numpy array                           │
    │ 6. Normalize pixel values: [0, 255] → [0, 1]       │
    │ 7. Reshape to (1, 1, 28, 28) — batch of 1 image    │
    │ 8. Convert to PyTorch tensor                        │
    └─────────────────────────────────────────────────────┘

    Args:
        image_data_base64 (str): Base64-encoded PNG image from the canvas

    Returns:
        torch.Tensor: Preprocessed image tensor of shape (1, 1, 28, 28)
    """
    # Step 1: Decode base64 string to bytes
    # The browser sends: "data:image/png;base64,iVBORw0KGgo..."
    # We only need the part after the comma
    if ',' in image_data_base64:
        image_data_base64 = image_data_base64.split(',')[1]

    image_bytes = base64.b64decode(image_data_base64)

    # Step 2: Open as PIL Image
    image = Image.open(io.BytesIO(image_bytes))

    # Step 3: Convert to grayscale
    # The canvas has: black background (0,0,0) and white drawing (255,255,255)
    # We handle transparency by compositing on a black background
    if image.mode == 'RGBA':
        # Create a black background to handle transparent pixels
        background = Image.new('RGBA', image.size, (0, 0, 0, 255))
        image = Image.alpha_composite(background, image)

    image = image.convert('L')  # Convert to grayscale (L = Luminance)

    # Step 4: Resize to 28×28 pixels
    # LANCZOS resampling gives the best quality for downscaling
    image = image.resize((28, 28), Image.LANCZOS)

    # Step 5: Convert to numpy array
    img_array = np.array(image, dtype=np.float32)

    # Step 6: Normalize pixel values from [0, 255] to [0, 1]
    img_array = img_array / 255.0

    # Step 7: Reshape to (1, 1, 28, 28)
    # Dimensions: (batch_size=1, channels=1, height=28, width=28)
    img_array = img_array.reshape(1, 1, 28, 28)

    # Step 8: Convert to PyTorch tensor
    tensor = torch.FloatTensor(img_array)

    return tensor


# ==============================================================================
# API Routes
# ==============================================================================

@app.route('/')
def index():
    """
    Serve the main drawing UI page.

    Returns the index.html file from the static directory.
    """
    return send_from_directory('static', 'index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict the digit drawn on the canvas.

    Request Body (JSON):
      {
        "image": "data:image/png;base64,..."  // Base64-encoded canvas image
      }

    Response (JSON):
      {
        "success": true,
        "prediction": 7,                      // Most likely digit
        "confidence": 0.98,                   // Confidence (0-1) for predicted digit
        "probabilities": {                    // Probability for each digit
          "0": 0.001, "1": 0.005, ..., "9": 0.002
        }
      }

    Error Response (JSON):
      {
        "success": false,
        "error": "Error message"
      }
    """
    try:
        # Check if model is loaded
        if model is None:
            return jsonify({
                "success": False,
                "error": "Model not loaded. Please train the model first (python train.py)"
            }), 500

        # Get the base64 image from the request
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({
                "success": False,
                "error": "No image data received. Please draw a digit first."
            }), 400

        # Preprocess the canvas image
        image_tensor = preprocess_canvas_image(data['image'])
        image_tensor = image_tensor.to(device)

        # Run inference (prediction) through the model
        # torch.no_grad() disables gradient computation for efficiency
        # We don't need gradients during inference (no training happening)
        with torch.no_grad():
            # Forward pass through the CNN
            # output shape: (1, 10) — log-probabilities for each digit
            output = model(image_tensor)

            # Convert log-probabilities to actual probabilities
            # exp(log(p)) = p
            probabilities = torch.exp(output)

        # Extract results
        probs = probabilities.cpu().numpy()[0]  # Shape: (10,)

        # Get the predicted digit (class with highest probability)
        predicted_digit = int(np.argmax(probs))
        confidence = float(probs[predicted_digit])

        # Build probability dictionary for all digits
        prob_dict = {str(i): round(float(probs[i]), 4) for i in range(10)}

        print(f"🔮 Prediction: {predicted_digit} (confidence: {confidence:.2%})")

        return jsonify({
            "success": True,
            "prediction": predicted_digit,
            "confidence": round(confidence, 4),
            "probabilities": prob_dict
        })

    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# ==============================================================================
# Server Startup
# ==============================================================================
if __name__ == '__main__':
    print()
    print("=" * 60)
    print("  🌐 Digit Recognition Web Server")
    print("=" * 60)
    print()
    print("  Open your browser to: http://localhost:5000")
    print("  Press Ctrl+C to stop the server")
    print()

    # Run the Flask development server
    # debug=True enables auto-reload when code changes (useful for development)
    # host='0.0.0.0' makes the server accessible from other devices on the network
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True
    )
