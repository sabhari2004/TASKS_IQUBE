import os
import urllib.request
import numpy as np
import matplotlib.pyplot as plt

# 1. Load MNIST (download mnist.npz once if missing)
script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, "mnist.npz")
if not os.path.exists(data_path):
    url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
    urllib.request.urlretrieve(url, data_path)

data = np.load(data_path)
X_train = data["x_train"][:10000].reshape(-1, 784) / 255.0
Y_train = np.eye(10)[data["y_train"][:10000]]
X_test = data["x_test"][:2000].reshape(-1, 784) / 255.0
Y_test = np.eye(10)[data["y_test"][:2000]]

# 2. Initialize 2-layer network: 784 -> 128 (ReLU) -> 10 (Softmax)
rng = np.random.default_rng(42)
W1 = rng.normal(0, np.sqrt(2 / 784), (784, 128))
b1 = np.zeros((1, 128))
W2 = rng.normal(0, np.sqrt(2 / 128), (128, 10))
b2 = np.zeros((1, 10))


def forward(X):
    Z1 = X @ W1 + b1
    A1 = np.maximum(0, Z1)                                   # ReLU
    Z2 = A1 @ W2 + b2
    exp_z = np.exp(Z2 - np.max(Z2, axis=1, keepdims=True))   # Stable Softmax
    probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)
    return probs, Z1, A1


def loss_fn(probs, Y):
    return -np.mean(np.sum(Y * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))


def backward(X, Y, probs, Z1, A1):
    dZ2 = (probs - Y) / len(X)
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)
    dZ1 = (dZ2 @ W2.T) * (Z1 > 0)                            # ReLU derivative
    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)
    return dW1, db1, dW2, db2


# 3. Numerical gradient check on a few non-zero weights
eps = 1e-5
p, Z1, A1 = forward(X_train[:16])
grads = backward(X_train[:16], Y_train[:16], p, Z1, A1)

for name, param, grad in zip(["W1", "b1", "W2", "b2"], [W1, b1, W2, b2], grads):
    max_err = 0.0
    for idx in map(tuple, np.argwhere(grad != 0)[:5]):
        old = param[idx]
        param[idx] = old + eps
        loss_plus = loss_fn(forward(X_train[:16])[0], Y_train[:16])
        param[idx] = old - eps
        loss_minus = loss_fn(forward(X_train[:16])[0], Y_train[:16])
        param[idx] = old
        num_grad = (loss_plus - loss_minus) / (2 * eps)
        err = abs(num_grad - grad[idx]) / max(abs(num_grad) + abs(grad[idx]), 1e-12)
        max_err = max(max_err, err)
    print(f"{name} gradient check error: {max_err:.2e}")

# 4. Train with mini-batch gradient descent
losses, accs = [], []
epochs, batch_size, lr = 25, 64, 0.1

for epoch in range(1, epochs + 1):
    order = rng.permutation(len(X_train))
    total_loss = 0.0

    for i in range(0, len(X_train), batch_size):
        idx = order[i:i + batch_size]
        Xb, Yb = X_train[idx], Y_train[idx]
        probs, Z1, A1 = forward(Xb)
        total_loss += loss_fn(probs, Yb) * len(Xb)
        dW1, db1, dW2, db2 = backward(Xb, Yb, probs, Z1, A1)
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

    avg_loss = total_loss / len(X_train)
    test_acc = np.mean(np.argmax(forward(X_test)[0], axis=1) == np.argmax(Y_test, axis=1))
    losses.append(avg_loss)
    accs.append(test_acc * 100)
    print(f"Epoch {epoch:02d} | Loss: {avg_loss:.4f} | Test Acc: {test_acc * 100:.2f}%")

# 5. Plot training loss and test accuracy
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.plot(range(1, epochs + 1), losses, marker="o")
ax1.set(title="Training Loss", xlabel="Epoch", ylabel="Loss")
ax1.grid(True, alpha=0.3)

ax2.plot(range(1, epochs + 1), accs, marker="o", color="green")
ax2.set(title="Test Accuracy", xlabel="Epoch", ylabel="Accuracy (%)", ylim=(0, 100))
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(script_dir, "training_curves.png"), dpi=150)
plt.show()
