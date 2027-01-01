"""A fully-connected neural network written with nothing but NumPy.

Everything the notebook trains is defined here: activations, loss, He initialisation,
the forward and backward passes, a numerical gradient check, the SGD and Adam
optimisers and the mini-batch training loop. ``tests/test_mlp_numpy.py`` verifies it.

Shapes follow the row convention: ``X`` is ``(n_samples, n_features)``, weights are
``(fan_in, fan_out)`` and biases ``(1, fan_out)``. Parameters live in a dict
``{"W1": ..., "b1": ..., "W2": ...}`` so any depth works.
"""
import time

import numpy as np


# --- Building blocks -------------------------------------------------------------

def relu(Z):
    return np.maximum(0, Z)


def relu_derivative(Z):
    return (Z > 0).astype(Z.dtype)


def softmax(Z):
    expZ = np.exp(Z - Z.max(axis=1, keepdims=True))   # subtract max for numerical stability
    return expZ / expZ.sum(axis=1, keepdims=True)


def cross_entropy_loss(Y_hat, Y):
    """Mean categorical cross-entropy; ``Y`` is one-hot."""
    return -np.sum(Y * np.log(Y_hat + 1e-12)) / Y.shape[0]


def one_hot(y, num_classes=10):
    return np.eye(num_classes)[y]


# --- Network ---------------------------------------------------------------------

def init_params(layer_sizes, rng):
    """He initialisation, N(0, 2 / fan_in), with zero biases."""
    params = {}
    for l in range(1, len(layer_sizes)):
        fan_in = layer_sizes[l - 1]
        params[f"W{l}"] = rng.standard_normal((fan_in, layer_sizes[l])) * np.sqrt(2.0 / fan_in)
        params[f"b{l}"] = np.zeros((1, layer_sizes[l]))
    return params


def forward(X, params):
    """Returns output probabilities and a cache of intermediate values for backprop."""
    L = len(params) // 2
    cache = {"A0": X}
    A = X
    for l in range(1, L + 1):
        Z = A @ params[f"W{l}"] + params[f"b{l}"]
        A = softmax(Z) if l == L else relu(Z)
        cache[f"Z{l}"], cache[f"A{l}"] = Z, A
    return A, cache


def backward(Y, params, cache):
    """Analytic gradients of the mean cross-entropy loss w.r.t. every parameter."""
    L = len(params) // 2
    m = Y.shape[0]
    grads = {}
    dZ = cache[f"A{L}"] - Y                      # softmax + cross-entropy
    for l in range(L, 0, -1):
        grads[f"W{l}"] = cache[f"A{l-1}"].T @ dZ / m
        grads[f"b{l}"] = dZ.sum(axis=0, keepdims=True) / m
        if l > 1:
            dZ = (dZ @ params[f"W{l}"].T) * relu_derivative(cache[f"Z{l-1}"])
    return grads


def gradient_check(X, Y, layer_sizes=(784, 16, 8, 10), eps=1e-5, n_checks=20, seed=0):
    """Largest relative error between analytic and central-difference gradients.

    Checks ``n_checks`` randomly chosen entries of every weight and bias of a freshly
    initialised network on the batch ``(X, Y)``. Values around 1e-7 or below mean
    backpropagation is correct.
    """
    check_rng = np.random.default_rng(seed)
    params = init_params(list(layer_sizes), check_rng)
    _, cache = forward(X, params)
    grads = backward(Y, params, cache)

    worst = 0.0
    for name, P in params.items():
        for _ in range(n_checks):
            idx = tuple(check_rng.integers(s) for s in P.shape)
            original = P[idx]
            P[idx] = original + eps
            loss_plus = cross_entropy_loss(forward(X, params)[0], Y)
            P[idx] = original - eps
            loss_minus = cross_entropy_loss(forward(X, params)[0], Y)
            P[idx] = original
            numeric = (loss_plus - loss_minus) / (2 * eps)
            analytic = grads[name][idx]
            rel_err = abs(numeric - analytic) / max(1e-12, abs(numeric) + abs(analytic))
            worst = max(worst, rel_err)
    return worst


# --- Optimisers ------------------------------------------------------------------

class SGD:
    def __init__(self, lr=0.1):
        self.lr = lr

    def step(self, params, grads):
        for k in params:
            params[k] -= self.lr * grads[k]


class Adam:
    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.v, self.s, self.t = {}, {}, 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            if k not in self.v:
                self.v[k], self.s[k] = np.zeros_like(params[k]), np.zeros_like(params[k])
            self.v[k] = self.beta1 * self.v[k] + (1 - self.beta1) * grads[k]
            self.s[k] = self.beta2 * self.s[k] + (1 - self.beta2) * grads[k] ** 2
            v_hat = self.v[k] / (1 - self.beta1 ** self.t)
            s_hat = self.s[k] / (1 - self.beta2 ** self.t)
            params[k] -= self.lr * v_hat / (np.sqrt(s_hat) + self.eps)


# --- Training --------------------------------------------------------------------

def evaluate(X, Y, params):
    """Returns (mean cross-entropy, accuracy)."""
    Y_hat, _ = forward(X, params)
    return cross_entropy_loss(Y_hat, Y), np.mean(Y_hat.argmax(axis=1) == Y.argmax(axis=1))


def train(layer_sizes, optimizer, data, epochs, batch_size=64, seed=42, verbose=True):
    """Mini-batch training with a per-epoch shuffle.

    ``data`` is ``(X_train, Y_train, X_val, Y_val)``. Returns the trained parameters and a
    history dict of per-epoch train/validation loss and accuracy.
    """
    X_train, Y_train, X_val, Y_val = data
    train_rng = np.random.default_rng(seed)
    params = init_params(layer_sizes, train_rng)
    history = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    start = time.time()

    for epoch in range(1, epochs + 1):
        order = train_rng.permutation(len(X_train))
        for i in range(0, len(order), batch_size):
            batch = order[i:i + batch_size]
            _, cache = forward(X_train[batch], params)
            optimizer.step(params, backward(Y_train[batch], params, cache))

        for split, (X, Y) in {"train": (X_train, Y_train), "val": (X_val, Y_val)}.items():
            loss, acc = evaluate(X, Y, params)
            history[f"{split}_loss"].append(loss)
            history[f"{split}_acc"].append(acc)
        if verbose:
            print(f"Epoch {epoch:2d}/{epochs}  "
                  f"train loss {history['train_loss'][-1]:.4f}  acc {history['train_acc'][-1]:.4f}  |  "
                  f"val loss {history['val_loss'][-1]:.4f}  acc {history['val_acc'][-1]:.4f}")

    if verbose:
        print(f"Training time: {time.time() - start:.1f}s")
    return params, history
