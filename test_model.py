from neural_network import NeuralNetwork

# Create the neural network architecture
model = NeuralNetwork(784, 100, 10, 0.1)

# Restore the trained weights and biases
model.load("model.npz")

# Verify the dimensions
print("W1:", model.w1.shape)
print("B1:", model.b1.shape)
print("W2:", model.w2.shape)
print("B2:", model.b2.shape)

print("Model loaded successfully!")