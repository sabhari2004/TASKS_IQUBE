# Task 1: 2-Layer Neural Network from Scratch (NumPy Only)

## Architecture
The network is a 2-layer fully connected neural network implemented entirely with NumPy (using Python's `urllib.request` only to download `mnist.npz` when not already present):
- **Input Layer (784 features):** Each $28 \times 28$ grayscale MNIST image is flattened into a 784-element vector and scaled from `0..255` to `0.0..1.0`. Labels are one-hot encoded into 10-element vectors.
- **Hidden Layer (128 neurons, ReLU):** Computes $Z_1 = XW_1 + b_1$ followed by $A_1 = \max(0, Z_1)$. Weights $W_1 \in \mathbb{R}^{784 \times 128}$ use He initialization ($\mathcal{N}(0, \sqrt{2/784})$), which keeps activations and gradients well-scaled for ReLU.
- **Output Layer (10 neurons, Softmax):** Computes $Z_2 = A_1W_2 + b_2$ ($W_2 \in \mathbb{R}^{128 \times 10}$) and applies numerically stable Softmax (subtracting row-wise max before `exp`) to produce class probabilities for digits `0`–`9`.
- **Training Setup:** Cross-entropy loss and mini-batch gradient descent (`batch_size=64`, learning rate `0.1`, 25 epochs) on 10,000 training images and 2,000 test images.

## Results
- **Gradient Verification:** Numerical gradient checking (finite differences with $\epsilon = 10^{-5}$ on 16 samples) closely matched analytical backpropagation across all parameters:
  - `W1` max relative error: `3.31e-08`
  - `b1` max relative error: `7.58e-09`
  - `W2` max relative error: `4.11e-10`
  - `b2` max relative error: `3.13e-09`
- **Training & Accuracy:** Over 25 epochs, average training cross-entropy loss dropped steadily from `0.6955` (Epoch 1) to `0.0476` (Epoch 25). Test accuracy crossed 90% by Epoch 6 (`90.35%`) and finished at **`92.80%`** at Epoch 25 (peaking at `93.20%` at Epoch 24), exceeding the 90% target.
- **Curves:** Saved to `training_curves.png` showing smooth convergence of both training loss and test accuracy.

## What Didn't Work at First & How It Was Fixed
During the numerical gradient check, `W1` initially reported a `0.00e+00` relative error when checking weights starting at `(0, col)` and even at the middle index `784 // 2 = 392`. Because MNIST digits are centered, border pixels (both top row `0` and left-edge pixel `392`, since `392 % 28 == 0`) are always `0.0`, making both the analytical and numerical gradients for those weights identically zero—hiding whether `W1` backprop was actually correct. Fixing `check_gradients` to sample non-zero entries (`np.argwhere(grad != 0)[:5]`) ensured active input-to-hidden weights were tested, yielding a true relative error of `3.31e-08`.
