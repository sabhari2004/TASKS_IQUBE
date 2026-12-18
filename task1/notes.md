# Task 1 Report: Teaching a Computer to Read Handwritten Digits (From Scratch)

## What Is This Task About? (Zero Prior Knowledge Needed)
We built a tiny "brain" (a **neural network**) using **only basic math (`NumPy`)**—no ready-made AI libraries like PyTorch or TensorFlow—to look at black-and-white photos of handwritten numbers (`0` through `9`) and guess which digit is in each picture.

---

## Step-by-Step Workflow

```mermaid
flowchart LR
    A["1. Load MNIST<br/>(10k train, 2k test)"] --> B["2. Prepare Data<br/>(28x28 -> 784 numbers, 0..1)"]
    B --> C["3. Guess (Forward)<br/>(784 -> 128 -> 10 probs)"]
    C --> D["4. Measure Error (Loss)<br/>(How wrong was the guess?)"]
    D --> E["5. Find Blame (Backprop)<br/>(Verify math via gradient check)"]
    E --> F["6. Adjust Weights (Update)<br/>(Repeat 25 epochs, batches of 64)"]
    F --> G["7. Test & Plot<br/>(92.80% accuracy!)"]
```

---

## How It Works in Plain English

1. **Turning pictures into numbers (`784` inputs):**
   - Each image is a $28 \times 28$ grid of tiny squares (pixels), which gives $28 \times 28 = 784$ numbers.
   - We divide every pixel by `255` so all numbers sit neatly between `0.0` (black) and `1.0` (white).
   - Each correct answer (say, digit `3`) is written as a 10-slot checklist with a `1` at position `3` and `0` everywhere else (called **one-hot encoding**).

2. **The 2-Layer Brain (`784 → 128 → 10`):**
   - **Layer 1 (`128` hidden neurons):** Looks at the `784` pixels and learns `128` simple patterns (like curves, loops, or straight lines). It uses **ReLU** (`max(0, x)`), which simply turns negative numbers into `0`.
   - **Layer 2 (`10` output neurons):** Combines those `128` patterns into `10` final scores—one for each digit `0–9`—and uses **Softmax** to turn them into percentages that add up to `100%`.

3. **How the computer learns (Forward → Loss → Backprop → Update):**
   - **Forward pass:** Make a guess on a small batch of `64` images.
   - **Loss (Cross-Entropy):** Measure how wrong the guess was (a bigger number means a worse guess).
   - **Backpropagation:** Work backward from the error to see which weights pushed the guess in the wrong direction.
   - **Mini-batch update:** Nudge every weight slightly (`learning_rate = 0.1`) in the direction that lowers the error.
   - **Epoch:** One full pass through all `10,000` training images. We repeat this for `25` epochs.

4. **Double-checking our math (Gradient Check):**
   - Before training, we nudge a few weights up and down by a tiny amount (`0.00001`) to measure the true slope directly and verify it matches our backpropagation formula.

---

## Results
- **Math check passed:** Every parameter's backpropagation formula matched the tiny-nudge check within `< 3.31e-08` (virtually identical):
  - `W1`: `3.31e-08` | `b1`: `7.58e-09` | `W2`: `4.11e-10` | `b2`: `3.13e-09`
- **Training progress:** Error (**loss**) dropped smoothly from `0.6955` (Epoch 1) down to `0.0476` (Epoch 25).
- **Final score:** On `2,000` unseen test images, accuracy crossed `90%` by Epoch 6 (`90.35%`) and finished at **`92.80%`** at Epoch 25 (peaking at `93.20%` at Epoch 24)—beating the `90%` goal.
- **Visual proof:** See [training_curves.png](training_curves.png).

---

## One Mistake We Caught & Fixed
When we first ran our math double-check on `W1` (the first layer's weights), it printed `0.00e+00` error—which looked *too* good. Why? Because handwritten digits sit in the middle of the image, so the outer border pixels (`row 0` and left-edge pixel `392`) are always pure black (`0.0`). Zero inputs give zero gradients, which meant we hadn't actually tested `W1` at all! We fixed `task1.py` to pick `5` weights that have **non-zero** gradients (`np.argwhere(grad != 0)[:5]`), proving `W1`'s math truly matches (`3.31e-08`).
