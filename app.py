import os
import numpy as np
from flask import Flask, render_template, request, jsonify
import tensorflow as tf
from preprocess import preprocess_image

app = Flask(__name__)

# Load trained model
MODEL_PATH = "model.keras"
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Loaded model from {MODEL_PATH}")
else:
    model = None
    print(f"Warning: {MODEL_PATH} not found. Please run train.py first.")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Run train.py first."}), 500

    try:
        data = request.get_json()
        if not data or "image" not in data:
            return jsonify({"error": "No image data provided"}), 400

        # Preprocess canvas image
        image_tensor = preprocess_image(data["image"])

        # Make prediction
        predictions = model.predict(image_tensor)[0]
        predicted_digit = int(np.argmax(predictions))
        confidence = float(predictions[predicted_digit])

        # Get top probabilities across all digits 0-9
        probabilities = {str(i): float(predictions[i]) for i in range(10)}

        return jsonify({
            "digit": predicted_digit,
            "confidence": round(confidence * 100, 2),
            "probabilities": probabilities
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)