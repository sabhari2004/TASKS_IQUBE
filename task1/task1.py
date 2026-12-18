import os                  # For building file paths that work on any OS
import urllib.request      # Built-in library to download mnist.npz without TensorFlow
import numpy as np         # Core math library for arrays and matrix multiplication
import matplotlib.pyplot as plt  # For plotting training loss and test accuracy curves

# 1. Load MNIST (download mnist.npz once if missing)
script_dir = os.path.dirname(os.path.abspath(__file__))        # Folder where task1.py lives
data_path = os.path.join(script_dir, "mnist.npz")              # Save mnist.npz beside task1.py
if not os.path.exists(data_path):                              # Download only if not already cached
    url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"  # Official MNIST archive
    urllib.request.urlretrieve(url, data_path)                 # Fetch file to disk

data = np.load(data_path)                                      # Load arrays (x_train, y_train, x_test, y_test)
X_train = data["x_train"][:10000].reshape(-1, 784) / 255.0     # Use 10k train images, flatten 28x28->784, scale 0..1
Y_train = np.eye(10)[data["y_train"][:10000]]                  # One-hot encode labels (e.g. 3 -> [0,0,0,1,0,...])
X_test = data["x_test"][:2000].reshape(-1, 784) / 255.0        # Use 2k test images, flatten & scale 0..1
Y_test = np.eye(10)[data["y_test"][:2000]]                     # One-hot encode test labels for loss/accuracy

# 2. Initialize 2-layer network: 784 -> 128 (ReLU) -> 10 (Softmax)
rng = np.random.default_rng(42)                                # Fixed seed so weights are reproducible
W1 = rng.normal(0, np.sqrt(2 / 784), (784, 128))               # He init keeps ReLU gradients from vanishing/exploding
b1 = np.zeros((1, 128))                                        # Start hidden biases at 0
W2 = rng.normal(0, np.sqrt(2 / 128), (128, 10))                # He init for hidden->output weights
b2 = np.zeros((1, 10))                                         # Start output biases at 0


def forward(X):
    Z1 = X @ W1 + b1                                           # Linear step for Layer 1: (batch, 784)@(784, 128)
    A1 = np.maximum(0, Z1)                                     # ReLU activation: keeps positives, zeros negatives
    Z2 = A1 @ W2 + b2                                          # Linear step for Layer 2: raw class scores (logits)
    exp_z = np.exp(Z2 - np.max(Z2, axis=1, keepdims=True))     # Subtract row max so exp() never overflows
    probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)       # Softmax: turn scores into probabilities summing to 1
    return probs, Z1, A1                                       # Return cache (Z1, A1) needed later by backprop


def loss_fn(probs, Y):
    # Cross-entropy: penalizes low confidence on the true class; clip avoids log(0) = -inf
    return -np.mean(np.sum(Y * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))


def backward(X, Y, probs, Z1, A1):
    dZ2 = (probs - Y) / len(X)                                 # Derivative of Softmax + Cross-Entropy wrt Z2
    dW2 = A1.T @ dZ2                                           # Gradient for W2 via chain rule
    db2 = np.sum(dZ2, axis=0, keepdims=True)                   # Sum gradients across batch for bias b2
    dZ1 = (dZ2 @ W2.T) * (Z1 > 0)                              # Backprop through W2, then mask by ReLU slope (1 if Z1>0)
    dW1 = X.T @ dZ1                                            # Gradient for W1 via chain rule
    db1 = np.sum(dZ1, axis=0, keepdims=True)                   # Sum gradients across batch for bias b1
    return dW1, db1, dW2, db2                                  # Return gradients matching parameter shapes


# 3. Numerical gradient check on a few non-zero weights (verify backprop math)
eps = 1e-5                                                     # Tiny step size for central finite differences
p, Z1, A1 = forward(X_train[:16])                              # Run forward pass on 16 images
grads = backward(X_train[:16], Y_train[:16], p, Z1, A1)        # Compute analytical gradients from backprop

for name, param, grad in zip(["W1", "b1", "W2", "b2"], [W1, b1, W2, b2], grads):
    max_err = 0.0                                              # Track worst relative error for this tensor
    # Pick 5 non-zero gradient entries (avoids always-0 MNIST border pixels)
    for idx in map(tuple, np.argwhere(grad != 0)[:5]):
        old = param[idx]                                       # Save original weight so we can restore it
        param[idx] = old + eps                                 # Perturb weight slightly up
        loss_plus = loss_fn(forward(X_train[:16])[0], Y_train[:16])
        param[idx] = old - eps                                 # Perturb weight slightly down
        loss_minus = loss_fn(forward(X_train[:16])[0], Y_train[:16])
        param[idx] = old                                       # Restore exact original weight
        num_grad = (loss_plus - loss_minus) / (2 * eps)        # Finite-difference slope estimate
        # Relative error normalizes difference by gradient magnitude (safe near 0)
        err = abs(num_grad - grad[idx]) / max(abs(num_grad) + abs(grad[idx]), 1e-12)
        max_err = max(max_err, err)                            # Keep the largest error seen
    print(f"{name} gradient check error: {max_err:.2e}")         # Should be < 1e-6 if backprop is exact

# 4. Train with mini-batch gradient descent
losses, accs = [], []                                          # Lists to store metrics per epoch for plotting
epochs, batch_size, lr = 25, 64, 0.1                           # Hyperparameters: 25 passes, 64 imgs/step, step size 0.1

for epoch in range(1, epochs + 1):
    order = rng.permutation(len(X_train))                      # Shuffle indices each epoch so batches vary
    total_loss = 0.0                                           # Accumulate sample-weighted loss for epoch average

    for i in range(0, len(X_train), batch_size):               # Step through dataset in chunks of 64
        idx = order[i:i + batch_size]                          # Slice batch indices
        Xb, Yb = X_train[idx], Y_train[idx]                    # Gather mini-batch images and labels
        probs, Z1, A1 = forward(Xb)                            # 1) Forward pass
        total_loss += loss_fn(probs, Yb) * len(Xb)             # Add batch loss weighted by batch size
        dW1, db1, dW2, db2 = backward(Xb, Yb, probs, Z1, A1)   # 2) Backpropagation
        W1 -= lr * dW1                                         # 3) Update weights opposite the gradient
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

    avg_loss = total_loss / len(X_train)                       # Mean training loss over all 10k images
    # Compare predicted digit (highest probability) against true digit on test set
    test_acc = np.mean(np.argmax(forward(X_test)[0], axis=1) == np.argmax(Y_test, axis=1))
    losses.append(avg_loss)                                    # Record epoch loss
    accs.append(test_acc * 100)                                # Record epoch test accuracy (%)
    print(f"Epoch {epoch:02d} | Loss: {avg_loss:.4f} | Test Acc: {test_acc * 100:.2f}%")

# 5. Plot training loss and test accuracy
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))          # Create side-by-side subplots
ax1.plot(range(1, epochs + 1), losses, marker="o")             # Plot training loss curve
ax1.set(title="Training Loss", xlabel="Epoch", ylabel="Loss")  # Label axes clearly
ax1.grid(True, alpha=0.3)                                      # Light grid makes values easier to read

ax2.plot(range(1, epochs + 1), accs, marker="o", color="green")  # Plot test accuracy curve
ax2.set(title="Test Accuracy", xlabel="Epoch", ylabel="Accuracy (%)", ylim=(0, 100))
ax2.grid(True, alpha=0.3)

plt.tight_layout()                                             # Prevent titles/labels from overlapping
plt.savefig(os.path.join(script_dir, "training_curves.png"), dpi=150)  # Save plot image to disk
plt.show()                                                     # Display plot window when run interactively
