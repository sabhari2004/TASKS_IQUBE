Task 1 Report: Teaching a Computer to Read Handwritten Digits

Goal
This project teaches a computer to look at a black-and-white photo of a handwritten number (from 0 to 9) and guess which number it is. Everything is built from scratch using only basic math in NumPy, without any ready-made AI toolkits.

Workflow Diagram

![Task 1 Workflow](workflow.png)

Basic Ideas for Complete Beginners

1. What is an image to a computer?
   A computer cannot see shapes the way human eyes do. It sees a grid of tiny brightness squares called pixels. Each MNIST digit photo is 28 squares wide and 28 squares tall (784 squares total). Black is 0, white is 255, and gray is in between. We divide every number by 255 so all values lie cleanly between 0.0 and 1.0.

2. What is a neural network?
   Think of it like a simple guessing machine made of adjustable dials called weights. We feed the 784 pixel numbers into the front, multiply and add them using the weights, and get 10 scores at the end, one for each digit 0 through 9.

3. How does it learn?
   At first, the dials (weights) are random, so the guesses are terrible. We show the machine examples where we already know the right digit, measure how wrong its guess was (called the loss), trace backward to see which dials caused the mistake (called backpropagation), and nudge those dials slightly in the better direction. Repeating this many times makes the guesses accurate.

How Our System Works Step by Step

1. Load and prepare 10,000 training photos and 2,000 test photos from MNIST.
2. Flatten each 28 by 28 photo into a list of 784 numbers between 0 and 1.
3. Convert each true answer (for example, 3) into a 10-slot checklist with 1 at slot 3 and 0 everywhere else.
4. Pass 64 photos at a time through Layer 1 (128 pattern detectors using ReLU, which turns negative numbers into 0) and Layer 2 (10 digit probabilities using Softmax so they add up to 100 percent).
5. Measure the mistake with cross-entropy loss, then compute weight updates with backpropagation.
6. Before full training, double-check our backpropagation formulas by nudging 5 active weights by 0.00001 and confirming both methods give the same slope.
7. Repeat training for 25 full passes (epochs) with step size 0.1, then test on the 2,000 unseen photos.

Why We Chose This Method Instead of Alternatives

1. Two-layer network (784 to 128 to 10) instead of a 1-layer linear model or a 5-layer deep network:
   A 1-layer model can only draw straight dividing lines and struggles with curved digits like 2, 3, or 8. A 5-layer network is much slower and harder to tune for a beginner. Two layers hit 92.80 percent accuracy quickly and stay easy to understand.

2. ReLU activation instead of Sigmoid:
   Older functions like Sigmoid squash big numbers flat, which makes learning stall early. ReLU simply keeps positive numbers and zeroes out negatives, so learning stays fast.

3. Scaled random starting weights (He initialization) instead of all-zero weights:
   If every dial starts at 0, every neuron makes the exact same update and never learns different shapes. Small scaled random weights break the tie safely.

4. Mini-batches of 64 photos instead of 1 photo at a time or all 10,000 at once:
   Updating after 1 photo is jumpy and slow. Updating after all 10,000 is smooth but takes very few learning steps. Batches of 64 give fast, steady learning.

Results

1. Math check passed: Our backpropagation formulas matched the tiny-nudge check closely on all four parameter sets (W1 error 3.31e-08, b1 error 7.58e-09, W2 error 4.11e-10, b2 error 3.13e-09).
2. Training error dropped steadily from 0.6955 in Epoch 1 to 0.0476 in Epoch 25.
3. On the 2,000 unseen test digits, accuracy crossed 90 percent by Epoch 6 (90.35 percent) and finished at 92.80 percent in Epoch 25 (peaking at 93.20 percent in Epoch 24), beating the 90 percent goal.

![Training Loss and Test Accuracy](training_curves.png)

One Thing That Failed at First and How We Fixed It

When we first checked the math for W1 (the Layer 1 weights), the error printed as 0.00e+00, which looked unrealistically perfect. Because handwritten digits sit in the center of each photo, the outer border pixels (like row 0 and left-edge pixel 392) are always pure black (0.0). Multiplying by 0 gives 0 gradients, so those weights were never actually tested. Changing the check to pick 5 weights that have non-zero gradients tested real connections and confirmed the true error of 3.31e-08.
