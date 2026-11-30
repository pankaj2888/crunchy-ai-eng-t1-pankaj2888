# Backward Pass Derivation for a Single Layer

This note derives the exact matrix gradients for one hidden layer of our multi-layer perceptron from first principles, using row-major batch convention (each row of $X$ is one training example).

---

## 1. Forward Equations for Layer $l$

Let $N$ be the mini-batch size, $d_{\text{in}}$ the input width to layer $l$, and $d_{\text{out}}$ its output width.

Given incoming activations $A^{(l-1)} \in \mathbb{R}^{N \times d_{\text{in}}}$, weight matrix $W^{(l)} \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$, and bias vector $b^{(l)} \in \mathbb{R}^{d_{\text{out}}}$:

$$
Z^{(l)} = A^{(l-1)} W^{(l)} + \mathbf{1}_N \left(b^{(l)}\right)^\top \in \mathbb{R}^{N \times d_{\text{out}}}
$$

$$
A^{(l)} = \tanh\!\left(Z^{(l)}\right) \in \mathbb{R}^{N \times d_{\text{out}}}
$$

where $\mathbf{1}_N \in \mathbb{R}^{N \times 1}$ is a column vector of ones (broadcasting $b^{(l)}$ across the $N$ examples).

Let $\mathcal{L} \in \mathbb{R}$ be the scalar batch loss, and assume the upstream gradient

$$
G_A = \frac{\partial \mathcal{L}}{\partial A^{(l)}} \in \mathbb{R}^{N \times d_{\text{out}}}
$$

has already been computed by layers $> l$.

---

## 2. Gradient Through the Activation $\tanh$

Since $\tanh$ acts element-wise:

$$
A^{(l)}_{ij} = \tanh\!\left(Z^{(l)}_{ij}\right), \qquad \frac{\partial A^{(l)}_{ij}}{\partial Z^{(l)}_{ij}} = 1 - \tanh^2\!\left(Z^{(l)}_{ij}\right) = 1 - \left(A^{(l)}_{ij}\right)^2.
$$

By the chain rule, the pre-activation gradient $G_Z = \frac{\partial \mathcal{L}}{\partial Z^{(l)}} \in \mathbb{R}^{N \times d_{\text{out}}}$ is the Hadamard (element-wise) product:

$$
G_Z = G_A \odot \left(1 - \tanh^2\!\left(Z^{(l)}\right)\right).
$$

---

## 3. Gradients w.r.t. $W^{(l)}$, $b^{(l)}$, and $A^{(l-1)}$

Write the affine map in index notation for sample $n \in \{1,\dots,N\}$ and output unit $j \in \{1,\dots,d_{\text{out}}\}$:

$$
Z^{(l)}_{nj} = \sum_{i=1}^{d_{\text{in}}} A^{(l-1)}_{ni} W^{(l)}_{ij} + b^{(l)}_j.
$$

### 3.1 Weight Gradient $\frac{\partial \mathcal{L}}{\partial W^{(l)}}$

For a single weight $W^{(l)}_{ij}$, it affects every sample $n$ through $Z^{(l)}_{nj}$ with coefficient $A^{(l-1)}_{ni}$:

$$
\frac{\partial \mathcal{L}}{\partial W^{(l)}_{ij}} = \sum_{n=1}^{N} \frac{\partial \mathcal{L}}{\partial Z^{(l)}_{nj}} \frac{\partial Z^{(l)}_{nj}}{\partial W^{(l)}_{ij}} = \sum_{n=1}^{N} A^{(l-1)}_{ni} (G_Z)_{nj}.
$$

In matrix form:

$$
\frac{\partial \mathcal{L}}{\partial W^{(l)}} = \left(A^{(l-1)}\right)^\top G_Z \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}.
$$

### 3.2 Bias Gradient $\frac{\partial \mathcal{L}}{\partial b^{(l)}}$

Each bias entry $b^{(l)}_j$ adds $1$ to $Z^{(l)}_{nj}$ for every sample $n$:

$$
\frac{\partial \mathcal{L}}{\partial b^{(l)}_j} = \sum_{n=1}^{N} \frac{\partial \mathcal{L}}{\partial Z^{(l)}_{nj}} \cdot 1 = \sum_{n=1}^{N} (G_Z)_{nj}.
$$

In vector form:

$$
\frac{\partial \mathcal{L}}{\partial b^{(l)}} = G_Z^\top \mathbf{1}_N = \sum_{n=1}^{N} (G_Z)_{n,:} \in \mathbb{R}^{d_{\text{out}}}.
$$

### 3.3 Downstream Activation Gradient $\frac{\partial \mathcal{L}}{\partial A^{(l-1)}}$

Each activation $A^{(l-1)}_{ni}$ contributes to every output unit $j$ of sample $n$ with weight $W^{(l)}_{ij}$:

$$
\frac{\partial \mathcal{L}}{\partial A^{(l-1)}_{ni}} = \sum_{j=1}^{d_{\text{out}}} \frac{\partial \mathcal{L}}{\partial Z^{(l)}_{nj}} W^{(l)}_{ij}.
$$

In matrix form:

$$
\frac{\partial \mathcal{L}}{\partial A^{(l-1)}} = G_Z \left(W^{(l)}\right)^\top \in \mathbb{R}^{N \times d_{\text{in}}}.
$$

This becomes $G_A$ for layer $l - 1$.

---

## 4. Output Loss: Softmax + Cross-Entropy

For the final logits $Z^{(L)} \in \mathbb{R}^{N \times C}$ and integer class labels $y_n \in \{0, \dots, C-1\}$ (or one-hot rows $Y_{nc} = \mathbb{I}[c = y_n]$):

$$
P_{nc} = \frac{\exp(Z^{(L)}_{nc})}{\sum_{k=0}^{C-1} \exp(Z^{(L)}_{nk})}, \qquad \mathcal{L} = -\frac{1}{N} \sum_{n=1}^{N} \log P_{n, y_n}.
$$

Differentiating $\mathcal{L}_n = -Z^{(L)}_{n, y_n} + \log \sum_k \exp(Z^{(L)}_{nk})$ with respect to $Z^{(L)}_{nc}$ gives:

$$
\frac{\partial \mathcal{L}_n}{\partial Z^{(L)}_{nc}} = P_{nc} - \mathbb{I}[c = y_n],
$$

so averaging over the mini-batch yields the clean combined logit gradient:

$$
\frac{\partial \mathcal{L}}{\partial Z^{(L)}} = \frac{1}{N} (P - Y) \in \mathbb{R}^{N \times C}.
$$
