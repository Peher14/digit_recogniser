from PIL import Image
import numpy as np
import base64
import io


def preprocess_image(image_data):

    # Remove the data URL prefix sent by JavaScript
    image_data = image_data.split(",")[1]

    # Decode the Base64 string into image bytes
    image_bytes = base64.b64decode(image_data)

    # Open the image from memory
    img = Image.open(io.BytesIO(image_bytes))

    # Convert to grayscale
    img = img.convert("L")

    # Find the rectangle containing the digit
    bbox = img.getbbox()

    # Check whether the canvas is empty
    if bbox is None:
        raise ValueError("Canvas is empty")

    # Remove unnecessary black space
    img = img.crop(bbox)

    # Resize the digit to fit within 20 x 20 pixels
    # while maintaining its original proportions
    img.thumbnail((20, 20), Image.Resampling.LANCZOS)

    # Create a new black image of size 28 x 28
    canvas = Image.new("L", (28, 28), 0)

    # Calculate the position to center the digit
    x = (28 - img.width) // 2
    y = (28 - img.height) // 2

    # Paste the digit onto the center of the canvas
    canvas.paste(img, (x, y))


    # Convert canvas into a NumPy array
    pixels = np.array(canvas, dtype=np.float32)

# Generate pixel coordinates
    rows, cols = np.indices(pixels.shape)

# Calculate center of mass
    total = pixels.sum()

    cy = (rows * pixels).sum() / total
    cx = (cols * pixels).sum() / total

# Calculate required shift
    shift_x = round(13.5 - cx)
    shift_y = round(13.5 - cy)

# Create a new black canvas
    centered = Image.new("L", (28, 28), 0)

# Shift the digit towards the center
    centered.paste(canvas, (shift_x, shift_y))

    canvas = centered

# Save processed image for debugging
    canvas.resize((280, 280), Image.Resampling.NEAREST).save("debug_digit.png")

    # Convert the image into a NumPy array
    arr = np.array(canvas, dtype=np.float32)

    # Normalize pixel values between 0 and 1
    arr = arr / 255.0

    # Reshape into the neural network's input format
    arr = arr.reshape(784, 1)

    return arr