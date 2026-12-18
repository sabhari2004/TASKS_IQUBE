Task 1 Report: Handwritten Digit Recognizer from Scratch
=======================================================

1. Executive Summary
--------------------
This project builds and trains a 2-layer neural network from scratch using only NumPy (no PyTorch, TensorFlow, or scikit-learn models) to recognize handwritten digits from 0 to 9 on the MNIST dataset. Using 10,000 training images and 2,000 test images, our model achieved 92.80 percent test accuracy (exceeding the 90 percent target) and passed numerical gradient verification with a maximum relative error of 3.31e-08.

2. Visual Workflow
------------------

![Task 1 Workflow](workflow.png)

Summary Flow (Plain View):
  Step 1: Load 10,000 training images and 2,000 test images from MNIST
     |
     v
  Step 2: Flatten each 28 by 28 image into 784 numbers scaled from 0.0 to 1.0
     |
     v
  Step 3: Forward Pass (784 inputs -> 128 ReLU hidden neurons -> 10 Softmax probabilities)
     |
     v
  Step 4: Measure prediction error using Cross-Entropy Loss
     |
     v
  Step 5: Compute gradients via Backpropagation and verify math with numerical checks
     |
     v
  Step 6: Update weights in mini-batches of 64 images across 25 passes (epochs)
     |
     v
  Step 7: Evaluate on 2,000 unseen test images (92.80 percent accuracy)

3. Beginner Concepts Explained Simply
-------------------------------------
1. How a computer sees an image:
   Every MNIST digit image is a 28 by 28 grid of tiny brightness squares called pixels (784 pixels in total). Black is 0 and white is 255. Dividing by 255 scales every number between 0.0 and 1.0 so math stays stable.

2. What labels look like (One-Hot Encoding):
   If an image shows the digit 3, we turn it into a 10-slot list: [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]. Slot 3 is 1.0 and every other slot is 0.0.

3. What weights, ReLU, and Softmax do:
   Weights are adjustable numbers that decide how strongly each pixel influences each hidden pattern. ReLU keeps positive numbers and turns negative numbers to 0. Softmax converts raw scores into 10 probabilities that add up to 100 percent.

4. How learning works (Forward, Loss, Backpropagation, Update):
   The network makes a guess (Forward), measures how wrong it was (Loss), traces backward to find which weights caused the mistake (Backpropagation), and nudges those weights slightly to improve (Gradient Descent). One complete pass through all 10,000 training images is called an epoch.

4. Why We Chose This Method Instead of Alternatives
---------------------------------------------------
1. Two-layer network (784 to 128 to 10) vs. 1-layer linear or 5-layer deep network:
   A 1-layer linear model cannot separate curved shapes like 2, 3, and 8 cleanly. A 5-layer network adds complexity and slower CPU training without being needed here, whereas 2 layers already reach 92.80 percent accuracy and remain transparent line by line.

2. ReLU activation vs. Sigmoid:
   Sigmoid flattens out for large positive or negative inputs, causing gradients to shrink toward zero (slowing learning). ReLU keeps gradients strong for positive activations and takes one line of NumPy.

3. He weight initialization vs. all-zero initialization:
   Starting all weights at zero causes every hidden neuron to compute the exact same output and receive the exact same update (symmetry problem). Scaled Gaussian weights break symmetry while keeping early signals well-behaved for ReLU.

4. Mini-batch gradient descent (64 images) vs. single-sample (1) or full-batch (10,000):
   Batch size 1 is noisy and slow because it cannot exploit vectorized matrix multiplication. Full-batch makes only 1 update per epoch. Mini-batches of 64 balance fast vectorized speed with steady convergence.

5. Results and Verification
---------------------------
1. Numerical Gradient Check (central finite differences with step 1e-5 on 16 images):
   W1 max relative error: 3.31e-08
   b1 max relative error: 7.58e-09
   W2 max relative error: 4.11e-10
   b2 max relative error: 3.13e-09

2. Training Progress (25 Epochs):
   Training cross-entropy loss fell smoothly from 0.6955 in Epoch 1 to 0.0476 in Epoch 25.
   Test accuracy crossed 90 percent at Epoch 6 (90.35 percent) and finished at 92.80 percent at Epoch 25 (peaking at 93.20 percent at Epoch 24).

![Training Loss and Test Accuracy](training_curves.png)

6. One Problem Encountered and How It Was Fixed
-----------------------------------------------
During initial gradient checking on W1, the script reported a 0.00e+00 relative error, which looked unrealistically exact. Because MNIST digits are centered in the 28 by 28 frame, outer border pixels (row 0 and left-edge pixel 392) are always pure black (0.0). Since zero inputs produce zero gradients, those W1 weights were never truly verified. Updating the check to select 5 entries with non-zero gradients (np.argwhere(grad != 0)[:5]) ensured active weights were tested, yielding the true relative error of 3.31e-08.
