import os                  # Helps build file paths that work on Windows, Mac, and Linux
import urllib.request      # Built-in tool to download files from the internet
import numpy as np         # Math library for fast arrays and matrix multiplication
import matplotlib.pyplot as plt  # Library to draw and save graphs

# 1. Load MNIST (download mnist.npz once if missing)
script_dir = os.path.dirname(os.path.abspath(__file__))        # Folder where this script is saved
data_path = os.path.join(script_dir, "mnist.npz")              # Save mnist.npz in the same folder
if not os.path.exists(data_path):                              # Only download if we don't have the file yet
    url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
    urllib.request.urlretrieve(url, data_path)                 # Download the MNIST file

data = np.load(data_path)                                      # Open the downloaded dataset
X_train = data["x_train"][:10000].reshape(-1, 784) / 255.0     # Take 10k images, flatten 28x28 to 784, scale 0..1
Y_train = np.eye(10)[data["y_train"][:10000]]                  # Turn labels into 10-slot lists (e.g. 2 -> [0,0,1,0...])
X_test = data["x_test"][:2000].reshape(-1, 784) / 255.0        # Take 2k test images and scale pixels to 0..1
Y_test = np.eye(10)[data["y_test"][:2000]]                     # Turn test labels into 10-slot lists

# 2. Set up a 2-layer network: 784 inputs -> 128 hidden -> 10 digit outputs
rng = np.random.default_rng(42)                                # Fix random seed so results stay the same each run
W1 = rng.normal(0, np.sqrt(2 / 784), (784, 128))               # Small random Layer 1 weights (scaled for ReLU)
b1 = np.zeros((1, 128))                                        # Layer 1 biases start at 0
W2 = rng.normal(0, np.sqrt(2 / 128), (128, 10))                # Small random Layer 2 weights
b2 = np.zeros((1, 10))                                         # Layer 2 biases start at 0


def forward(X):
    Z1 = X @ W1 + b1                                           # Multiply inputs by Layer 1 weights and add bias
    A1 = np.maximum(0, Z1)                                     # ReLU: keep positive numbers, turn negatives to 0
    Z2 = A1 @ W2 + b2                                          # Multiply hidden layer by Layer 2 weights and add bias
    exp_z = np.exp(Z2 - np.max(Z2, axis=1, keepdims=True))     # Shift numbers first so exp() never overflows
    probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)       # Turn scores into probabilities that sum to 1
    return probs, Z1, A1                                       # Save Z1 and A1 because backward() needs them


def loss_fn(probs, Y):
    # Measure prediction error: clip stops log(0), then average error on the true digit
    return -np.mean(np.sum(Y * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))


def backward(X, Y, probs, Z1, A1):
    dZ2 = (probs - Y) / len(X)                                 # Output error: predicted prob minus true label
    dW2 = A1.T @ dZ2                                           # How much each W2 weight caused the error
    db2 = np.sum(dZ2, axis=0, keepdims=True)                   # How much each b2 bias caused the error
    dZ1 = (dZ2 @ W2.T) * (Z1 > 0)                              # Send error back to Layer 1 (skip where ReLU was 0)
    dW1 = X.T @ dZ1                                            # How much each W1 weight caused the error
    db1 = np.sum(dZ1, axis=0, keepdims=True)                   # How much each b1 bias caused the error
    return dW1, db1, dW2, db2                                  # Return all weight and bias updates


# 3. Check our backprop math by nudging a few weights slightly
eps = 1e-5                                                     # Very small nudge size
p, Z1, A1 = forward(X_train[:16])                              # Run forward pass on 16 images
grads = backward(X_train[:16], Y_train[:16], p, Z1, A1)        # Get gradients from our backward() function

for name, param, grad in zip(["W1", "b1", "W2", "b2"], [W1, b1, W2, b2], grads):
    max_err = 0.0                                              # Track the biggest mismatch we find
    for idx in map(tuple, np.argwhere(grad != 0)[:5]):         # Pick 5 active weights (skip empty border pixels)
        old = param[idx]                                       # Remember original weight value
        param[idx] = old + eps                                 # Nudge weight slightly up
        loss_plus = loss_fn(forward(X_train[:16])[0], Y_train[:16])
        param[idx] = old - eps                                 # Nudge weight slightly down
        loss_minus = loss_fn(forward(X_train[:16])[0], Y_train[:16])
        param[idx] = old                                       # Put original weight back
        num_grad = (loss_plus - loss_minus) / (2 * eps)        # Estimate slope from the two nudges
        err = abs(num_grad - grad[idx]) / max(abs(num_grad) + abs(grad[idx]), 1e-12)  # Compare with our math
        max_err = max(max_err, err)
    print(f"{name} gradient check error: {max_err:.2e}")         # Tiny error (like 1e-8) means backprop is right

# 4. Train using small batches (mini-batch gradient descent)
losses, accs = [], []                                          # Lists to save loss and accuracy after each pass
epochs, batch_size, lr = 25, 64, 0.1                           # 25 full passes, 64 images per step, step size 0.1

for epoch in range(1, epochs + 1):
    order = rng.permutation(len(X_train))                      # Shuffle image order so every pass sees fresh batches
    total_loss = 0.0                                           # Add up losses to get the epoch average

    for i in range(0, len(X_train), batch_size):               # Loop through images 64 at a time
        idx = order[i:i + batch_size]                          # Grab next 64 shuffled indices
        Xb, Yb = X_train[idx], Y_train[idx]                    # Get the batch images and labels
        probs, Z1, A1 = forward(Xb)                            # Step 1: Make predictions
        total_loss += loss_fn(probs, Yb) * len(Xb)             # Track batch error
        dW1, db1, dW2, db2 = backward(Xb, Yb, probs, Z1, A1)   # Step 2: Find which way to adjust weights
        W1 -= lr * dW1                                         # Step 3: Nudge weights to lower the error
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

    avg_loss = total_loss / len(X_train)                       # Average error across all 10k training images
    test_acc = np.mean(np.argmax(forward(X_test)[0], axis=1) == np.argmax(Y_test, axis=1))  # Check test accuracy
    losses.append(avg_loss)
    accs.append(test_acc * 100)
    print(f"Epoch {epoch:02d} | Loss: {avg_loss:.4f} | Test Acc: {test_acc * 100:.2f}%")

# 5. Draw and save the training loss and test accuracy graphs
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))          # Make 2 charts side by side
ax1.plot(range(1, epochs + 1), losses, marker="o")             # Plot loss going down
ax1.set(title="Training Loss", xlabel="Epoch", ylabel="Loss")
ax1.grid(True, alpha=0.3)

ax2.plot(range(1, epochs + 1), accs, marker="o", color="green")  # Plot test accuracy going up
ax2.set(title="Test Accuracy", xlabel="Epoch", ylabel="Accuracy (%)", ylim=(0, 100))
ax2.grid(True, alpha=0.3)

plt.tight_layout()                                             # Keep labels from bumping into each other
plt.savefig(os.path.join(script_dir, "training_curves.png"), dpi=150)  # Save chart as PNG
plt.show()                                                     # Show chart window on screen
