from flask import Flask, render_template, request, jsonify
from neural_network import NeuralNetwork
from preprocess import preprocess_image

# Create the Flask application
app = Flask(__name__)

# Create the neural network architecture
model = NeuralNetwork(784, 100, 10, 0.1)

# Load previously trained weights and biases
model.load("model.npz")


# Display the frontend
@app.route("/")
def home():
    return render_template("index.html")


# Receive the drawing and predict the digit
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Receive JSON data from JavaScript
        data = request.get_json()

        # Extract the encoded canvas image
        image_data = data["image"]

        # Convert the image into a (784, 1) matrix
        X = preprocess_image(image_data)

        # Perform prediction using our neural network
        prediction = model.predict(X)

        # Convert NumPy integer into Python integer
        digit = int(prediction[0])

        # Send the predicted digit back to JavaScript
        return jsonify({"prediction": digit})

    except Exception as e:
        return jsonify({"error": str(e)}), 400


# Start the Flask server
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)