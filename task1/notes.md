# Task 1 Report: Handwritten Digit Recognizer from Scratch

## Goal
Teach a computer to recognize handwritten digits (0 through 9) using only basic math in `NumPy`, with no ready-made AI frameworks like PyTorch, TensorFlow, or scikit-learn.

## Pictorial Workflow

![Task 1 Workflow](workflow.png)

## How It Works (Step by Step)

1. **Turn each picture into numbers:**
   Each MNIST photo is a 28 by 28 grid of tiny squares (pixels), which flattens into 784 numbers. We divide every pixel by 255 so all numbers sit neatly between 0.0 (black) and 1.0 (white). Each true digit label (for example, 3) is stored as a 10-slot checklist with a 1 in slot 3 and 0 everywhere else (called one-hot encoding).

2. **Build a simple two-layer network:**
   - **Hidden Layer (128 neurons):** Looks at the 784 pixel values and learns 128 basic shapes such as curves, loops, and straight lines. It uses ReLU (`max(0, x)`), which keeps positive numbers and turns negative numbers into 0.
   - **Output Layer (10 neurons):** Combines those 128 patterns into 10 final scores, one for each digit 0 through 9. Softmax turns those scores into probabilities that add up to 100 percent.

3. **Learn from mistakes over 25 passes (epochs):**
   In every pass, we shuffle the 10,000 training images and process 64 images at a time:
   - **Forward pass:** Make a guess on the 64 images.
   - **Loss (Cross-Entropy):** Measure how far the guesses are from the true digits.
   - **Backpropagation:** Calculate how much each weight contributed to the error.
   - **Weight update:** Nudge every weight slightly (`learning_rate = 0.1`) to reduce the error.

4. **Verify our backpropagation math:**
   Before training, we nudge 5 active weights up and down by a tiny step (`0.00001`) to measure the true slope directly and check that it matches our backpropagation formulas.

## Results

- **Gradient check passed:** All four parameter sets matched the numerical check closely:
  - `W1` max error: `3.31e-08`
  - `b1` max error: `7.58e-09`
  - `W2` max error: `4.11e-10`
  - `b2` max error: `3.13e-09`
- **Training progress:** Training loss dropped steadily from `0.6955` in Epoch 1 to `0.0476` in Epoch 25.
- **Test accuracy:** On 2,000 unseen test images, accuracy crossed 90 percent by Epoch 6 (`90.35%`) and finished at **92.80 percent** at Epoch 25 (peaking at `93.20%` at Epoch 24), beating the 90 percent target.

![Training Loss and Test Accuracy](training_curves.png)

## One Thing That Did Not Work at First and How We Fixed It
When we first ran the gradient check on `W1` (the first layer weights), it printed `0.00e+00` error, which looked suspiciously perfect. Because handwritten digits sit in the center of each image, the outer border pixels (top row 0 and left-edge pixel 392) are always pure black (`0.0`). Zero inputs produce zero gradients, meaning those weights were never truly tested. Changing the check to pick 5 weights with **non-zero** gradients (`np.argwhere(grad != 0)[:5]`) tested active connections and gave the true error of `3.31e-08`.
