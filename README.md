# MNIST Neural Network from Scratch

A fully connected neural network built from scratch using only NumPy, trained on the MNIST handwritten digit dataset. No PyTorch, no TensorFlow — just math and NumPy.

## Results

| Configuration | Train Accuracy | Test Accuracy |
|---------------|---------------|---------------|
| Baseline (sigmoid, 128 units, lr=0.1, 100 epochs) | 74.8% | 74.7% |
| Tuned (sigmoid, 256 units, lr=0.5, 500 epochs) | 91.5% | 91.3% |
| Final (ReLU, 256 units, lr=0.5, 500 epochs) | 96.3% | **95.6%** |

## Architecture

```
Input layer   →  784 units  (28×28 pixels, flattened)
Hidden layer  →  256 units  (ReLU activation)
Output layer  →  10 units   (Softmax activation)
```

## Math Behind the Implementation

This implementation follows Bishop's *Pattern Recognition and Machine Learning* (Chapter 5) closely. Every component is derived from first principles.

### Forward Pass

Each layer computes a linear combination followed by a nonlinear activation (Bishop eq. 5.48, 5.49):

$$a_j = \sum_i w_{ji} z_i + b_j$$
$$z_j = h(a_j)$$

For the hidden layer, $h(\cdot)$ is ReLU. For the output layer, $h(\cdot)$ is Softmax.

### Loss Function

Cross entropy loss (Bishop eq. 5.11), averaged over $N$ training examples:

$$E = -\frac{1}{N} \sum_n \sum_k t_{nk} \ln y_{nk}$$

Since targets are one-hot encoded, only the term corresponding to the true class is non-zero per example.

### Backpropagation

The gradient for any weight is (Bishop eq. 5.53):

$$\frac{\partial E}{\partial w_{ji}} = \delta_j z_i$$

Where $\delta_j$ is the error signal at unit $j$.

For output units (Bishop eq. 5.54):

$$\delta_k = y_k - t_k$$

For hidden units (Bishop eq. 5.56):

$$\delta_j = h'(a_j) \sum_k w_{kj} \delta_k$$

This is the key recursion — error signals propagate backwards through the network, weighted by the connection strengths.

### Weight Update

Standard gradient descent (Bishop eq. 5.41):

$$w^{(\tau+1)} = w^{(\tau)} - \eta \nabla E$$

## Implementation Details

### Weight Initialization (Xavier)

Weights are initialized using Xavier initialization to prevent vanishing/exploding gradients:

$$W = \mathcal{N}(0, 1) \times \sqrt{\frac{1}{n_{in}}}$$

Initializing all weights to zero would cause the symmetry breaking problem — all neurons would compute identical outputs and learn identical features.

### Why ReLU over Sigmoid?

Sigmoid saturates for large/small inputs — its derivative $\sigma(x)(1 - \sigma(x))$ is at most 0.25. This shrinks gradients with every layer, slowing learning significantly (vanishing gradient problem).

ReLU has derivative 1 for positive inputs — gradients flow cleanly without shrinking. Switching from sigmoid to ReLU improved test accuracy from 91.3% to 95.6%.

### Preprocessing

Pixel values are normalized from [0, 255] to [0, 1] by dividing by 255. Labels are one-hot encoded — digit 3 becomes `[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]`.

## Project Structure

```
nn.ipynb          — full implementation and experiments
README.md         — this file
```

## Usage

```python
# Train the network
W1, b1, W2, b2 = train(X_train, y_train, hidden_size=256, learning_rate=0.5, epochs=500)

# Evaluate accuracy
train_acc = accuracy(X_train, y_train, W1, b1, W2, b2)
test_acc  = accuracy(X_test,  y_test,  W1, b1, W2, b2)

# Visualize mistakes
show_mistakes(X_test, y_test, W1, b1, W2, b2, num_examples=10)
```

## Requirements

```
numpy
scikit-learn
matplotlib
```

## Key Learnings

- Backpropagation is an efficient application of the chain rule — each $\delta_j$ is computed once and reused for all weights connected to that unit
- The natural pairing of loss function and output activation (cross entropy + softmax, squared error + identity) produces clean gradients of the form $y_k - t_k$
- Activation function choice matters enormously — ReLU's non-saturating gradient gave a 4.3% accuracy boost over sigmoid
- Xavier initialization ensures gradients neither vanish nor explode at the start of training

## Reference

Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. Chapter 5.