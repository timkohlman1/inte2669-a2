
"""
Pytest tests for INTE2669 Assignment 2 scaffold.

Scope:
- Tests TODOs 11–15:
  11. sub_shares
  12. mul_public_encoded
  13. beaver_mul
  14. secure_dot
  15. secure_gradient_step

Run:
    python -m pytest -v test_mpc_linear_part_c_todos_11_15.py

Assumption:
    This test file is in the same folder as:
    mpc_linear_logistic_group_student.py

If your assignment file has a different name, update MODULE_FILENAME below.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


MODULE_FILENAME = "mpc_linear_logistic_group_student.py"


@pytest.fixture(scope="session")
def module_under_test():
    """Load the assignment script by file path without calling main()."""
    test_dir = Path(__file__).resolve().parent
    module_path = test_dir / MODULE_FILENAME

    if not module_path.exists():
        pytest.fail(
            f"Could not find {MODULE_FILENAME!r} in {test_dir}. "
            "Update MODULE_FILENAME in the test script."
        )

    spec = importlib.util.spec_from_file_location("assignment_module", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    return module


@pytest.fixture()
def rng():
    """Deterministic random generator for repeatable MPC tests."""
    return np.random.default_rng(12345)


@pytest.fixture()
def toy_linear_data():
    """Small linear regression dataset for one-step MPC gradient tests."""
    X = np.array(
        [
            [1.0, 0.2, -0.1],
            [1.0, -0.3, 0.4],
            [1.0, 0.5, 0.2],
        ],
        dtype=float,
    )
    y = np.array([1.0, -0.2, 0.8], dtype=float)
    return X, y


# ---------------------------------------------------------------------------
# Helper functions for tests
# ---------------------------------------------------------------------------

def decode_shared(module_under_test, shares):
    """Reconstruct and decode a shared fixed-point value."""
    return module_under_test.decode_fp(module_under_test.reconstruct(shares))


def share_real(module_under_test, value, rng):
    """Encode a real value and return additive shares."""
    return module_under_test.share_secret(module_under_test.encode_real(value), rng)


# ---------------------------------------------------------------------------
# TODO 11: sub_shares
# ---------------------------------------------------------------------------

def test_sub_shares_scalar_plaintext_equivalence(module_under_test, rng):
    a = share_real(module_under_test, 3.5, rng)
    b = share_real(module_under_test, 1.25, rng)

    result = module_under_test.sub_shares(a, b)
    decoded = decode_shared(module_under_test, result)

    assert np.isclose(decoded, 2.25, atol=1 / module_under_test.SCALE)


def test_sub_shares_negative_result_plaintext_equivalence(module_under_test, rng):
    a = share_real(module_under_test, 0.5, rng)
    b = share_real(module_under_test, 2.0, rng)

    result = module_under_test.sub_shares(a, b)
    decoded = decode_shared(module_under_test, result)

    assert np.isclose(decoded, -1.5, atol=1 / module_under_test.SCALE)


def test_sub_shares_array_plaintext_equivalence(module_under_test, rng):
    a_values = np.array([1.0, -2.0, 0.5], dtype=float)
    b_values = np.array([0.25, 1.5, -0.75], dtype=float)

    a = share_real(module_under_test, a_values, rng)
    b = share_real(module_under_test, b_values, rng)

    result = module_under_test.sub_shares(a, b)
    decoded = decode_shared(module_under_test, result)

    np.testing.assert_allclose(
        decoded,
        a_values - b_values,
        atol=1 / module_under_test.SCALE,
    )


def test_sub_shares_components_are_mod_reduced(module_under_test):
    a = (
        np.array([5], dtype=np.int64),
        np.array([7], dtype=np.int64),
    )
    b = (
        np.array([10], dtype=np.int64),
        np.array([20], dtype=np.int64),
    )

    result = module_under_test.sub_shares(a, b)

    expected_0 = np.array([module_under_test.MODULUS - 5], dtype=np.int64)
    expected_1 = np.array([module_under_test.MODULUS - 13], dtype=np.int64)

    np.testing.assert_array_equal(result[0], expected_0)
    np.testing.assert_array_equal(result[1], expected_1)


# ---------------------------------------------------------------------------
# TODO 12: mul_public_encoded
# ---------------------------------------------------------------------------

def test_mul_public_encoded_scalar_positive(module_under_test, rng):
    a = share_real(module_under_test, 3.0, rng)
    public_constant = module_under_test.encode_real(0.5)

    result = module_under_test.mul_public_encoded(a, public_constant, rng)
    decoded = decode_shared(module_under_test, result)

    assert np.isclose(decoded, 1.5, atol=2 / module_under_test.SCALE)


def test_mul_public_encoded_scalar_negative(module_under_test, rng):
    a = share_real(module_under_test, -1.5, rng)
    public_constant = module_under_test.encode_real(0.5)

    result = module_under_test.mul_public_encoded(a, public_constant, rng)
    decoded = decode_shared(module_under_test, result)

    assert np.isclose(decoded, -0.75, atol=2 / module_under_test.SCALE)


def test_mul_public_encoded_array(module_under_test, rng):
    values = np.array([2.0, -1.0, 0.25], dtype=float)
    public_value = 0.5

    shares = share_real(module_under_test, values, rng)
    public_constant = module_under_test.encode_real(public_value)

    result = module_under_test.mul_public_encoded(shares, public_constant, rng)
    decoded = decode_shared(module_under_test, result)

    np.testing.assert_allclose(
        decoded,
        values * public_value,
        atol=2 / module_under_test.SCALE,
    )


def test_mul_public_encoded_by_zero(module_under_test, rng):
    values = np.array([2.0, -1.0, 0.25], dtype=float)

    shares = share_real(module_under_test, values, rng)
    public_constant = module_under_test.encode_real(0.0)

    result = module_under_test.mul_public_encoded(shares, public_constant, rng)
    decoded = decode_shared(module_under_test, result)

    np.testing.assert_allclose(decoded, np.zeros_like(values), atol=2 / module_under_test.SCALE)


# ---------------------------------------------------------------------------
# TODO 13: beaver_mul
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "x_value,y_value,expected",
    [
        (2.0, 3.0, 6.0),
        (2.0, -1.5, -3.0),
        (-1.25, -2.0, 2.5),
        (0.0, 3.5, 0.0),
    ],
)
def test_beaver_mul_scalar_plaintext_equivalence(module_under_test, rng, x_value, y_value, expected):
    x = share_real(module_under_test, x_value, rng)
    y = share_real(module_under_test, y_value, rng)

    triple = module_under_test.make_triple((), rng)
    result = module_under_test.beaver_mul(x, y, triple, rng)
    decoded = decode_shared(module_under_test, result)

    assert np.isclose(decoded, expected, atol=3 / module_under_test.SCALE)


def test_beaver_mul_array_plaintext_equivalence(module_under_test, rng):
    x_values = np.array([1.0, -2.0, 0.5], dtype=float)
    y_values = np.array([0.25, 1.5, -0.75], dtype=float)

    x = share_real(module_under_test, x_values, rng)
    y = share_real(module_under_test, y_values, rng)

    triple = module_under_test.make_triple(x_values.shape, rng)
    result = module_under_test.beaver_mul(x, y, triple, rng)
    decoded = decode_shared(module_under_test, result)

    np.testing.assert_allclose(
        decoded,
        x_values * y_values,
        atol=3 / module_under_test.SCALE,
    )


def test_beaver_mul_result_is_still_shared(module_under_test, rng):
    x = share_real(module_under_test, 2.0, rng)
    y = share_real(module_under_test, 3.0, rng)

    triple = module_under_test.make_triple((), rng)
    result = module_under_test.beaver_mul(x, y, triple, rng)

    assert isinstance(result, tuple)
    assert len(result) == 2


# ---------------------------------------------------------------------------
# TODO 14: secure_dot
# ---------------------------------------------------------------------------

def test_secure_dot_matches_plaintext_dot_product(module_under_test, rng):
    x_plain = np.array([1.0, 2.0, -1.0], dtype=float)
    w_plain = np.array([0.5, -0.25, 2.0], dtype=float)

    expected = float(x_plain @ w_plain)

    x_shared = module_under_test.encode_vector_as_shared(x_plain, rng)
    w_shared = module_under_test.encode_vector_as_shared(w_plain, rng)

    result = module_under_test.secure_dot(x_shared, w_shared, rng)
    decoded = decode_shared(module_under_test, result)

    assert np.isclose(decoded, expected, atol=5 / module_under_test.SCALE)


def test_secure_dot_with_zero_weights_returns_zero(module_under_test, rng):
    x_plain = np.array([1.0, 2.0, -1.0], dtype=float)
    w_plain = np.array([0.0, 0.0, 0.0], dtype=float)

    x_shared = module_under_test.encode_vector_as_shared(x_plain, rng)
    w_shared = module_under_test.encode_vector_as_shared(w_plain, rng)

    result = module_under_test.secure_dot(x_shared, w_shared, rng)
    decoded = decode_shared(module_under_test, result)

    assert np.isclose(decoded, 0.0, atol=5 / module_under_test.SCALE)


def test_secure_dot_single_coordinate(module_under_test, rng):
    x_plain = np.array([2.5], dtype=float)
    w_plain = np.array([-0.5], dtype=float)

    expected = float(x_plain @ w_plain)

    x_shared = module_under_test.encode_vector_as_shared(x_plain, rng)
    w_shared = module_under_test.encode_vector_as_shared(w_plain, rng)

    result = module_under_test.secure_dot(x_shared, w_shared, rng)
    decoded = decode_shared(module_under_test, result)

    assert np.isclose(decoded, expected, atol=5 / module_under_test.SCALE)


# ---------------------------------------------------------------------------
# TODO 15: secure_gradient_step
# ---------------------------------------------------------------------------

def test_secure_gradient_step_returns_expected_shapes(module_under_test, rng, toy_linear_data):
    X, y = toy_linear_data
    w0_plain = np.zeros(X.shape[1], dtype=float)
    w0_shared = module_under_test.encode_vector_as_shared(w0_plain, rng)

    new_w_shared, reconstructed_gradient = module_under_test.secure_gradient_step(
        X,
        y,
        w0_shared,
        module_under_test.LEARNING_RATE,
        rng,
    )

    assert isinstance(new_w_shared, list)
    assert len(new_w_shared) == X.shape[1]
    assert reconstructed_gradient.shape == (X.shape[1],)


def test_secure_gradient_step_gradient_matches_plaintext_gradient(module_under_test, rng, toy_linear_data):
    X, y = toy_linear_data
    w0_plain = np.zeros(X.shape[1], dtype=float)
    w0_shared = module_under_test.encode_vector_as_shared(w0_plain, rng)

    expected_gradient = module_under_test.plaintext_gradient(X, y, w0_plain)

    _, reconstructed_gradient = module_under_test.secure_gradient_step(
        X,
        y,
        w0_shared,
        module_under_test.LEARNING_RATE,
        rng,
    )

    np.testing.assert_allclose(
        reconstructed_gradient,
        expected_gradient,
        atol=0.02,
    )


def test_secure_gradient_step_weight_update_matches_plaintext_one_step(module_under_test, rng, toy_linear_data):
    X, y = toy_linear_data
    learning_rate = module_under_test.LEARNING_RATE

    w0_plain = np.zeros(X.shape[1], dtype=float)
    w0_shared = module_under_test.encode_vector_as_shared(w0_plain, rng)

    plaintext_gradient = module_under_test.plaintext_gradient(X, y, w0_plain)
    expected_w1 = w0_plain - learning_rate * plaintext_gradient

    new_w_shared, _ = module_under_test.secure_gradient_step(
        X,
        y,
        w0_shared,
        learning_rate,
        rng,
    )

    actual_w1 = np.array(
        [decode_shared(module_under_test, w_j) for w_j in new_w_shared],
        dtype=float,
    )

    np.testing.assert_allclose(
        actual_w1,
        expected_w1,
        atol=0.02,
    )


def test_secure_gradient_step_with_nonzero_initial_weights(module_under_test, rng, toy_linear_data):
    X, y = toy_linear_data
    learning_rate = module_under_test.LEARNING_RATE

    w0_plain = np.array([0.25, -0.1, 0.2], dtype=float)
    w0_shared = module_under_test.encode_vector_as_shared(w0_plain, rng)

    plaintext_gradient = module_under_test.plaintext_gradient(X, y, w0_plain)
    expected_w1 = w0_plain - learning_rate * plaintext_gradient

    new_w_shared, reconstructed_gradient = module_under_test.secure_gradient_step(
        X,
        y,
        w0_shared,
        learning_rate,
        rng,
    )

    actual_w1 = np.array(
        [decode_shared(module_under_test, w_j) for w_j in new_w_shared],
        dtype=float,
    )

    np.testing.assert_allclose(reconstructed_gradient, plaintext_gradient, atol=0.03)
    np.testing.assert_allclose(actual_w1, expected_w1, atol=0.03)


def test_mpc_train_linear_zero_steps_returns_initial_zero_weights(module_under_test, toy_linear_data):
    X, y = toy_linear_data

    w, history = module_under_test.mpc_train_linear(
        X,
        y,
        learning_rate=module_under_test.LEARNING_RATE,
        steps=0,
    )

    np.testing.assert_allclose(w, np.zeros(X.shape[1]))
    assert history == []


def test_mpc_train_linear_history_length_and_mse_decreases_on_toy_data(module_under_test, toy_linear_data):
    X, y = toy_linear_data

    initial_mse = module_under_test.mse(X, y, np.zeros(X.shape[1]))

    w, history = module_under_test.mpc_train_linear(
        X,
        y,
        learning_rate=module_under_test.LEARNING_RATE,
        steps=3,
    )

    assert w.shape == (X.shape[1],)
    assert len(history) == 3
    assert history[-1] < initial_mse


def test_mpc_train_linear_restores_global_scale_after_custom_scale(module_under_test, toy_linear_data):
    X, y = toy_linear_data
    original_scale = module_under_test.SCALE

    module_under_test.mpc_train_linear(
        X,
        y,
        learning_rate=module_under_test.LEARNING_RATE,
        steps=0,
        scale=50,
    )

    assert module_under_test.SCALE == original_scale
