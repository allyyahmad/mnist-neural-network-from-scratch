"""Correctness tests for mlp_numpy: building blocks, backprop vs numerical gradients, optimisers, training."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlp_numpy import (SGD, Adam, backward, cross_entropy_loss, evaluate, forward,  # noqa: E402
                       gradient_check, init_params, one_hot, relu, relu_derivative, softmax, train)

RNG = np.random.default_rng(0)


def numerical_grads(params, X, Y, eps=1e-6):
    """Central-difference gradient of the loss w.r.t. every entry of every parameter."""
    grads = {}
    for name, P in params.items():
        g = np.zeros_like(P)
        it = np.nditer(P, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = P[i]
            P[i] = old + eps
            fp = cross_entropy_loss(forward(X, params)[0], Y)
            P[i] = old - eps
            fm = cross_entropy_loss(forward(X, params)[0], Y)
            P[i] = old
            g[i] = (fp - fm) / (2 * eps)
        grads[name] = g
    return grads


def rel_error(a, b):
    return np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b)))


def random_batch(n=6, d=12, k=4, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    Y = one_hot(rng.integers(k, size=n), k)
    return X, Y


# --- Building blocks -------------------------------------------------------------

def test_relu_and_derivative():
    Z = np.array([[-2.0, 0.0, 3.0]])
    assert np.array_equal(relu(Z), [[0.0, 0.0, 3.0]])
    assert np.array_equal(relu_derivative(Z), [[0.0, 0.0, 1.0]])


def test_softmax_rows_are_distributions_and_shift_invariant():
    Z = RNG.normal(size=(5, 7))
    P = softmax(Z)
    assert np.allclose(P.sum(axis=1), 1.0)
    assert np.all(P > 0)
    assert np.allclose(P, softmax(Z + 123.0))


def test_softmax_is_stable_for_large_logits():
    P = softmax(np.array([[1000.0, 0.0, -1000.0]]))
    assert np.all(np.isfinite(P))
    assert np.isclose(P[0, 0], 1.0)


def test_cross_entropy_known_values():
    Y = one_hot(np.array([0, 1, 2]), 3)
    assert np.isclose(cross_entropy_loss(np.full((3, 3), 1 / 3), Y), np.log(3))
    assert cross_entropy_loss(Y.copy(), Y) < 1e-10


def test_one_hot():
    assert np.array_equal(one_hot(np.array([2, 0]), 3), [[0, 0, 1], [1, 0, 0]])


# --- Network ---------------------------------------------------------------------

def test_init_params_shapes_and_he_scale():
    params = init_params([500, 400, 10], np.random.default_rng(0))
    assert params["W1"].shape == (500, 400) and params["b1"].shape == (1, 400)
    assert params["W2"].shape == (400, 10) and params["b2"].shape == (1, 10)
    assert np.all(params["b1"] == 0)
    assert np.isclose(params["W1"].std(), np.sqrt(2 / 500), rtol=0.02)


def test_forward_returns_probabilities_and_full_cache():
    X, _ = random_batch()
    params = init_params([12, 8, 5, 4], np.random.default_rng(0))
    probs, cache = forward(X, params)
    assert probs.shape == (6, 4)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert set(cache) == {"A0", "Z1", "A1", "Z2", "A2", "Z3", "A3"}


@pytest.mark.parametrize("hidden", [(), (9,), (9, 7)], ids=["no-hidden", "1-hidden", "2-hidden"])
def test_backward_matches_numerical_gradients(hidden):
    X, Y = random_batch()
    params = init_params([12, *hidden, 4], np.random.default_rng(3))
    _, cache = forward(X, params)
    analytic = backward(Y, params, cache)
    numeric = numerical_grads(params, X, Y)
    assert set(analytic) == set(params)
    for name in params:
        assert analytic[name].shape == params[name].shape
        assert rel_error(analytic[name], numeric[name]) < 1e-6, name


def test_gradient_check_helper_reports_tiny_error():
    X, Y = random_batch(n=8, d=30, k=10)
    assert gradient_check(X, Y, layer_sizes=(30, 16, 8, 10)) < 1e-6


# --- Optimisers ------------------------------------------------------------------

def test_sgd_step():
    params = {"W1": np.array([[1.0, 2.0]])}
    SGD(lr=0.5).step(params, {"W1": np.array([[2.0, -4.0]])})
    assert np.allclose(params["W1"], [[0.0, 4.0]])


def test_adam_first_step_moves_each_parameter_by_lr():
    # With bias correction, Adam's first update is lr * sign(grad) (up to eps).
    params = {"W1": np.zeros((2, 3))}
    grads = {"W1": np.array([[0.5, -3.0, 1e-3], [2.0, -0.1, 7.0]])}
    Adam(lr=0.01).step(params, grads)
    assert np.allclose(params["W1"], -0.01 * np.sign(grads["W1"]), atol=1e-6)


# --- Training --------------------------------------------------------------------

@pytest.mark.parametrize("optimizer", [SGD(lr=0.5), Adam(lr=0.01)], ids=["sgd", "adam"])
def test_training_learns_a_separable_problem(optimizer):
    rng = np.random.default_rng(0)
    centres = rng.normal(scale=4.0, size=(3, 5))
    y = rng.integers(3, size=300)
    X = centres[y] + rng.normal(size=(300, 5))
    Y = one_hot(y, 3)
    data = (X[:240], Y[:240], X[240:], Y[240:])

    params, history = train([5, 16, 3], optimizer, data, epochs=15, batch_size=32, seed=0, verbose=False)

    assert history["train_loss"][-1] < history["train_loss"][0]
    assert evaluate(X[240:], Y[240:], params)[1] > 0.95
    assert len(history["val_acc"]) == 15


def test_training_is_reproducible_for_a_seed():
    X, Y = random_batch(n=40, d=6, k=3, seed=5)
    data = (X, Y, X, Y)
    p1, _ = train([6, 8, 3], SGD(lr=0.1), data, epochs=2, batch_size=8, seed=7, verbose=False)
    p2, _ = train([6, 8, 3], SGD(lr=0.1), data, epochs=2, batch_size=8, seed=7, verbose=False)
    for k in p1:
        assert np.array_equal(p1[k], p2[k])
