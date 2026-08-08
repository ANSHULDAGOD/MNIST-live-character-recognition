import base64
import cv2
import numpy as np

def preprocess_image(base64_data):
    """
    Decodes base64 image from canvas, converts to grayscale,
    inverts colors to match MNIST (white digit on black background),
    resizes to 28x28, and normalizes pixel values.
    """
    # 1. Strip base64 header if present
    if "," in base64_data:
        base64_data = base64_data.split(",")[1]

    # 2. Decode base64 string to image bytes
    image_bytes = base64.b64decode(base64_data)
    np_array = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_array, cv2.IMREAD_UNCHANGED)

    # 3. If image has an Alpha channel (transparency), separate or convert it
    if img.shape[2] == 4:
        # Get alpha channel mask
        alpha_channel = img[:, :, 3]
        # Create a white background and blend
        rgb = img[:, :, :3]
        white_bg = np.ones_like(rgb, dtype=np.uint8) * 255
        alpha_factor = alpha_channel[:, :, np.newaxis] / 255.0
        img = (rgb * alpha_factor + white_bg * (1 - alpha_factor)).astype(np.uint8)

    # 4. Convert to Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 5. Invert colors (MNIST needs white digit on black background)
    # If the canvas background is light, invert it
    if np.mean(gray) > 127:
        gray = cv2.bitwise_not(gray)

    # 6. Apply Otsu's thresholding to remove noise and make lines crisp
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 7. Resize to 28x28
    resized = cv2.resize(thresh, (28, 28), interpolation=cv2.INTER_AREA)

    # 8. Normalize pixel values from [0, 255] to [0.0, 1.0]
    normalized = resized.astype('float32') / 255.0

    # 9. Reshape for CNN input: (batch_size, height, width, channels) -> (1, 28, 28, 1)
    processed_tensor = np.expand_dims(normalized, axis=(0, -1))

    return processed_tensor