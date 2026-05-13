"""
Pytest tests for INTE2669 Assignment 2 scaffold.

Scope:
- Tests TODOs 6–10:
  6. encode_real
  7. decode_fp
  8. share_secret
  9. reconstruct
  10. add_shares

Run:
    python -m pytest -v test_mpc_linear_part_c_todos_6_10.py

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
    """Deterministic random generator for repeatable sharing tests."""
    return np.random.default_rng(12345)


# ---------------------------------------------------------------------------
# Existing helper functions used by TODOs 6–10
# ---------------------------------------------------------------------------

def test_mod_reduce_returns_values_in_field(module_under_test):
    values = np.array([-1, 0, 1, module_under_test.MODULUS, module_under_test.MODULUS + 3])
    reduced = module_under_test.mod_reduce(values)

    expected = np.array(
        [
            module_under_test.MODULUS - 1,
            0,
            1,
            0,
            3,
        ],
        dtype=np.int64,
    )

    assert reduced.dtype == np.int64
    np.testing.assert_array_equal(reduced, expected)


def test_to_signed_converts_upper_half_to_negative(module_under_test):
    values = np.array(
        [
            0,
            1,
            module_under_test.MODULUS // 2,
            module_under_test.MODULUS // 2 + 1,
            module_under_test.MODULUS - 1,
        ],
        dtype=np.int64,
    )

    signed = module_under_test.to_signed(values)

    expected = np.array(
        [
            0,
            1,
            module_under_test.MODULUS // 2,
            module_under_test.MODULUS // 2 + 1 - module_under_test.MODULUS,
            -1,
        ],
        dtype=np.int64,
    )

    np.testing.assert_array_equal(signed, expected)


def test_to_signed_scalar_returns_python_int(module_under_test):
    value = module_under_test.MODULUS - 1
    signed = module_under_test.to_signed(value)

    assert isinstance(signed, int)
    assert signed == -1


# ---------------------------------------------------------------------------
# TODO 6: encode_real
# ---------------------------------------------------------------------------

def test_encode_real_scalar_positive_value(module_under_test):
    encoded = module_under_test.encode_real(1.25)

    assert isinstance(encoded, int)
    assert encoded == 2500


def test_encode_real_scalar_negative_value_reduces_modulo(module_under_test):
    encoded = module_under_test.encode_real(-0.5)

    assert isinstance(encoded, int)
    assert encoded == module_under_test.MODULUS - 1000


def test_encode_real_scalar_zero(module_under_test):
    encoded = module_under_test.encode_real(0.0)

    assert isinstance(encoded, int)
    assert encoded == 0


def test_encode_real_array_values(module_under_test):
    values = np.array([1.25, -0.5, 0.0, 3.0], dtype=float)
    encoded = module_under_test.encode_real(values)

    expected = np.array(
        [
            2500,
            module_under_test.MODULUS - 1000,
            0,
            6000,
        ],
        dtype=np.int64,
    )

    assert isinstance(encoded, np.ndarray)
    assert encoded.dtype == np.int64
    np.testing.assert_array_equal(encoded, expected)


def test_encode_real_rounds_to_nearest_integer(module_under_test):
    values = np.array([0.0004, 0.0005, 0.0006], dtype=float)
    encoded = module_under_test.encode_real(values)

    # With SCALE = 2000:
    # 0.0004 * 2000 = 0.8 -> 1
    # 0.0005 * 2000 = 1.0 -> 1
    # 0.0006 * 2000 = 1.2 -> 1
    expected = np.array([1, 1, 1], dtype=np.int64)

    np.testing.assert_array_equal(encoded, expected)


def test_encode_real_handles_large_negative_value(module_under_test):
    encoded = module_under_test.encode_real(-2.0)

    expected = module_under_test.MODULUS - 4000

    assert encoded == expected


# ---------------------------------------------------------------------------
# TODO 7: decode_fp
# ---------------------------------------------------------------------------

def test_decode_fp_positive_scalar(module_under_test):
    decoded = module_under_test.decode_fp(2500)

    assert np.isclose(decoded, 1.25)


def test_decode_fp_negative_scalar_encoded_modulo(module_under_test):
    encoded = module_under_test.MODULUS - 1000
    decoded = module_under_test.decode_fp(encoded)

    assert np.isclose(decoded, -0.5)


def test_decode_fp_zero(module_under_test):
    decoded = module_under_test.decode_fp(0)

    assert np.isclose(decoded, 0.0)


def test_decode_fp_array_values(module_under_test):
    encoded = np.array(
        [
            2500,
            module_under_test.MODULUS - 1000,
            0,
            6000,
        ],
        dtype=np.int64,
    )

    decoded = module_under_test.decode_fp(encoded)

    expected = np.array([1.25, -0.5, 0.0, 3.0], dtype=float)

    assert isinstance(decoded, np.ndarray)
    np.testing.assert_allclose(decoded, expected)


def test_encode_decode_round_trip_for_array(module_under_test):
    values = np.array([-2.5, -0.25, 0.0, 0.5, 3.125], dtype=float)

    encoded = module_under_test.encode_real(values)
    decoded = module_under_test.decode_fp(encoded)

    np.testing.assert_allclose(decoded, values, atol=1 / module_under_test.SCALE)


def test_encode_decode_round_trip_for_scalar(module_under_test):
    value = -1.75

    encoded = module_under_test.encode_real(value)
    decoded = module_under_test.decode_fp(encoded)

    assert np.isclose(decoded, value, atol=1 / module_under_test.SCALE)


# ---------------------------------------------------------------------------
# TODO 8: share_secret
# ---------------------------------------------------------------------------

def test_share_secret_returns_two_shares(module_under_test, rng):
    secret = module_under_test.encode_real(np.array([1.25, -0.5, 3.0]))

    shares = module_under_test.share_secret(secret, rng)

    assert isinstance(shares, tuple)
    assert len(shares) == 2


def test_share_secret_share_shapes_match_secret_array(module_under_test, rng):
    secret = module_under_test.encode_real(np.array([1.25, -0.5, 3.0]))

    s0, s1 = module_under_test.share_secret(secret, rng)

    assert s0.shape == secret.shape
    assert s1.shape == secret.shape
    assert s0.dtype == np.int64
    assert s1.dtype == np.int64


def test_share_secret_scalar_shape(module_under_test, rng):
    secret = module_under_test.encode_real(1.25)

    s0, s1 = module_under_test.share_secret(secret, rng)

    assert np.shape(s0) == np.shape(s1)
    assert np.asarray(s0).dtype == np.int64
    assert np.asarray(s1).dtype == np.int64


def test_share_secret_shares_are_in_field(module_under_test, rng):
    secret = module_under_test.encode_real(np.array([1.25, -0.5, 3.0]))

    s0, s1 = module_under_test.share_secret(secret, rng)

    assert np.all(s0 >= 0)
    assert np.all(s0 < module_under_test.MODULUS)
    assert np.all(s1 >= 0)
    assert np.all(s1 < module_under_test.MODULUS)


def test_share_secret_is_randomised(module_under_test):
    secret = module_under_test.encode_real(np.array([1.25, -0.5, 3.0]))

    rng1 = np.random.default_rng(1)
    rng2 = np.random.default_rng(2)

    shares_1 = module_under_test.share_secret(secret, rng1)
    shares_2 = module_under_test.share_secret(secret, rng2)

    # With different RNG seeds, at least one share should differ.
    assert not np.array_equal(shares_1[0], shares_2[0])


# ---------------------------------------------------------------------------
# TODO 9: reconstruct
# ---------------------------------------------------------------------------

def test_reconstruct_array_secret(module_under_test, rng):
    secret = module_under_test.encode_real(np.array([1.25, -0.5, 3.0]))

    shares = module_under_test.share_secret(secret, rng)
    opened = module_under_test.reconstruct(shares)

    np.testing.assert_array_equal(opened, secret)


def test_reconstruct_scalar_secret(module_under_test, rng):
    secret = module_under_test.encode_real(-0.75)

    shares = module_under_test.share_secret(secret, rng)
    opened = module_under_test.reconstruct(shares)

    assert np.asarray(opened).dtype == np.int64
    assert int(opened) == secret


def test_reconstruct_then_decode_array(module_under_test, rng):
    values = np.array([2.0, -1.5, 0.25], dtype=float)
    secret = module_under_test.encode_real(values)

    shares = module_under_test.share_secret(secret, rng)
    opened = module_under_test.reconstruct(shares)
    decoded = module_under_test.decode_fp(opened)

    np.testing.assert_allclose(decoded, values, atol=1 / module_under_test.SCALE)


def test_reconstruct_manual_wraparound_case(module_under_test):
    shares = (
        np.array([module_under_test.MODULUS - 10, 50], dtype=np.int64),
        np.array([25, module_under_test.MODULUS - 75], dtype=np.int64),
    )

    opened = module_under_test.reconstruct(shares)

    expected = np.array([15, module_under_test.MODULUS - 25], dtype=np.int64)

    np.testing.assert_array_equal(opened, expected)


# ---------------------------------------------------------------------------
# TODO 10: add_shares
# ---------------------------------------------------------------------------

def test_add_shares_scalar_plaintext_equivalence(module_under_test, rng):
    a = module_under_test.share_secret(module_under_test.encode_real(1.5), rng)
    b = module_under_test.share_secret(module_under_test.encode_real(2.25), rng)

    c = module_under_test.add_shares(a, b)
    opened = module_under_test.reconstruct(c)
    decoded = module_under_test.decode_fp(opened)

    assert np.isclose(decoded, 3.75, atol=1 / module_under_test.SCALE)


def test_add_shares_negative_result_plaintext_equivalence(module_under_test, rng):
    a = module_under_test.share_secret(module_under_test.encode_real(-1.5), rng)
    b = module_under_test.share_secret(module_under_test.encode_real(0.25), rng)

    c = module_under_test.add_shares(a, b)
    opened = module_under_test.reconstruct(c)
    decoded = module_under_test.decode_fp(opened)

    assert np.isclose(decoded, -1.25, atol=1 / module_under_test.SCALE)


def test_add_shares_array_plaintext_equivalence(module_under_test, rng):
    a_values = np.array([1.0, -2.0, 0.5], dtype=float)
    b_values = np.array([0.25, 1.5, -0.75], dtype=float)

    a = module_under_test.share_secret(module_under_test.encode_real(a_values), rng)
    b = module_under_test.share_secret(module_under_test.encode_real(b_values), rng)

    c = module_under_test.add_shares(a, b)
    opened = module_under_test.reconstruct(c)
    decoded = module_under_test.decode_fp(opened)

    np.testing.assert_allclose(
        decoded,
        a_values + b_values,
        atol=1 / module_under_test.SCALE,
    )


def test_add_shares_output_has_two_share_components(module_under_test, rng):
    a = module_under_test.share_secret(module_under_test.encode_real(np.array([1.0, 2.0])), rng)
    b = module_under_test.share_secret(module_under_test.encode_real(np.array([3.0, 4.0])), rng)

    c = module_under_test.add_shares(a, b)

    assert isinstance(c, tuple)
    assert len(c) == 2
    assert c[0].shape == (2,)
    assert c[1].shape == (2,)


def test_add_shares_components_are_mod_reduced(module_under_test):
    a = (
        np.array([module_under_test.MODULUS - 5], dtype=np.int64),
        np.array([module_under_test.MODULUS - 7], dtype=np.int64),
    )
    b = (
        np.array([10], dtype=np.int64),
        np.array([20], dtype=np.int64),
    )

    c = module_under_test.add_shares(a, b)

    expected_0 = np.array([5], dtype=np.int64)
    expected_1 = np.array([13], dtype=np.int64)

    np.testing.assert_array_equal(c[0], expected_0)
    np.testing.assert_array_equal(c[1], expected_1)


def test_add_shares_matches_encoded_sum_before_decode(module_under_test, rng):
    a_values = np.array([0.5, -0.5, 1.25], dtype=float)
    b_values = np.array([1.0, -1.0, -0.25], dtype=float)

    a_secret = module_under_test.encode_real(a_values)
    b_secret = module_under_test.encode_real(b_values)

    a_shares = module_under_test.share_secret(a_secret, rng)
    b_shares = module_under_test.share_secret(b_secret, rng)

    sum_shares = module_under_test.add_shares(a_shares, b_shares)
    opened_sum = module_under_test.reconstruct(sum_shares)

    expected_encoded_sum = module_under_test.mod_reduce(a_secret + b_secret)

    np.testing.assert_array_equal(opened_sum, expected_encoded_sum)


# ---------------------------------------------------------------------------
# Integration tests for TODOs 6–10 together
# ---------------------------------------------------------------------------

def test_encode_share_reconstruct_decode_pipeline(module_under_test, rng):
    values = np.array([-3.0, -0.125, 0.0, 0.75, 2.5], dtype=float)

    encoded = module_under_test.encode_real(values)
    shares = module_under_test.share_secret(encoded, rng)
    opened = module_under_test.reconstruct(shares)
    decoded = module_under_test.decode_fp(opened)

    np.testing.assert_allclose(decoded, values, atol=1 / module_under_test.SCALE)


def test_add_multiple_shared_values_pairwise(module_under_test, rng):
    x_values = np.array([0.5, -1.0, 2.0], dtype=float)
    y_values = np.array([1.25, 2.0, -0.5], dtype=float)
    z_values = np.array([-0.75, 0.5, 1.0], dtype=float)

    x = module_under_test.share_secret(module_under_test.encode_real(x_values), rng)
    y = module_under_test.share_secret(module_under_test.encode_real(y_values), rng)
    z = module_under_test.share_secret(module_under_test.encode_real(z_values), rng)

    xy = module_under_test.add_shares(x, y)
    xyz = module_under_test.add_shares(xy, z)

    opened = module_under_test.reconstruct(xyz)
    decoded = module_under_test.decode_fp(opened)

    np.testing.assert_allclose(
        decoded,
        x_values + y_values + z_values,
        atol=1 / module_under_test.SCALE,
    )