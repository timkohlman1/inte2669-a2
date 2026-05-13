"""
Pytest tests for INTE2669 Assignment 2 scaffold.

Scope:
- Tests TODOs 1–5:
  1. make_design_matrix
  2. plaintext_gradient
  3. plaintext_train
  4. local_gradient
  5. plaintext_distributed_train
- Also tests supporting deterministic dataset and helper functions used by Part C.

Run:
    python -m pytest -v test_mpc_linear_part_c_todos_1_5.py

Assumption:
    This test file is in the same folder as:
    mpc_linear_logistic_group_student(1).py

If your assignment file has a different name, update MODULE_FILENAME below.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


MODULE_FILENAME = "mpc_linear_logistic_group_student.py"


@pytest.fixture(scope="session")
def module_under_test():
    """Load the assignment script from a filename that is not a valid import name."""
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
def toy_df():
    """Small deterministic dataframe with manually checkable values."""
    return pd.DataFrame(
        {
            "hospital": ["A", "A", "B"],
            "record_id": ["A-001", "A-002", "B-001"],
            "x_age": [1.0, 2.0, -1.0],
            "x_marker": [0.5, -0.5, 1.5],
            "x_admissions": [0.0, 1.0, 2.0],
            "x_treatment": [1, 0, 1],
            "risk_score": [2.0, 1.0, -1.0],
            "needs_followup": [1, 0, 1],
        }
    )


@pytest.fixture()
def toy_design():
    """A simple X, y pair for gradient and training tests."""
    X = np.array(
        [
            [1.0, 1.0, 0.5, 0.0, 1.0],
            [1.0, 2.0, -0.5, 1.0, 0.0],
            [1.0, -1.0, 1.5, 2.0, 1.0],
        ],
        dtype=float,
    )
    y = np.array([2.0, 1.0, -1.0], dtype=float)
    return X, y


# ---------------------------------------------------------------------------
# Dataset and supporting helper tests
# ---------------------------------------------------------------------------

def test_normalise_group_ids_sorts_and_removes_placeholder(module_under_test):
    ids = [" s4110661 ", "PUT_YOUR_STUDENT_ID_HERE", "s3960652"]
    assert module_under_test.normalise_group_ids(ids) == ["s3960652", "s4110661"]


def test_normalise_group_ids_rejects_empty_or_placeholder_only(module_under_test):
    with pytest.raises(ValueError):
        module_under_test.normalise_group_ids(["PUT_YOUR_STUDENT_ID_HERE", "   "])


def test_normalise_group_ids_rejects_more_than_four_ids(module_under_test):
    with pytest.raises(ValueError):
        module_under_test.normalise_group_ids(["s1", "s2", "s3", "s4", "s5"])


def test_group_label_for_current_group(module_under_test):
    assert module_under_test.group_label(module_under_test.GROUP_MEMBER_IDS) == "0652_0661_5150_9058"


def test_seed_is_independent_of_id_order(module_under_test):
    ids_forward = ["s3960652", "s4155150", "s4110661", "s4189058"]
    ids_reversed = list(reversed(ids_forward))

    assert module_under_test.seed_from_group_ids(ids_forward) == module_under_test.seed_from_group_ids(ids_reversed)


def test_dataset_generation_is_deterministic(module_under_test):
    ids = module_under_test.GROUP_MEMBER_IDS

    a1, b1 = module_under_test.generate_hospital_datasets(ids)
    a2, b2 = module_under_test.generate_hospital_datasets(list(reversed(ids)))

    pd.testing.assert_frame_equal(a1, a2)
    pd.testing.assert_frame_equal(b1, b2)


def test_generated_dataset_shapes_and_columns(module_under_test):
    hospital_a, hospital_b = module_under_test.generate_hospital_datasets(module_under_test.GROUP_MEMBER_IDS)

    expected_columns = [
        "hospital",
        "record_id",
        "x_age",
        "x_marker",
        "x_admissions",
        "x_treatment",
        "risk_score",
        "needs_followup",
    ]

    assert hospital_a.shape == (60, 8)
    assert hospital_b.shape == (60, 8)
    assert list(hospital_a.columns) == expected_columns
    assert list(hospital_b.columns) == expected_columns
    assert set(hospital_a["hospital"]) == {"A"}
    assert set(hospital_b["hospital"]) == {"B"}


def test_save_generated_datasets_writes_expected_files(module_under_test, tmp_path):
    a_path, b_path, hospital_a, hospital_b = module_under_test.save_generated_datasets(
        module_under_test.GROUP_MEMBER_IDS,
        out_dir=tmp_path,
    )

    assert a_path.exists()
    assert b_path.exists()
    assert a_path.name == "hospital_A_group_0652_0661_5150_9058.csv"
    assert b_path.name == "hospital_B_group_0652_0661_5150_9058.csv"

    a_loaded = pd.read_csv(a_path)
    b_loaded = pd.read_csv(b_path)

    pd.testing.assert_frame_equal(a_loaded, hospital_a)
    pd.testing.assert_frame_equal(b_loaded, hospital_b)


def test_split_train_test_is_deterministic_and_correct_size(module_under_test):
    hospital_a, hospital_b = module_under_test.generate_hospital_datasets(module_under_test.GROUP_MEMBER_IDS)
    combined = pd.concat([hospital_a, hospital_b], ignore_index=True)

    train_1, test_1 = module_under_test.split_train_test(
        combined,
        train_ratio=0.7,
        group_ids=module_under_test.GROUP_MEMBER_IDS,
    )
    train_2, test_2 = module_under_test.split_train_test(
        combined,
        train_ratio=0.7,
        group_ids=list(reversed(module_under_test.GROUP_MEMBER_IDS)),
    )

    assert len(train_1) == 84
    assert len(test_1) == 36

    pd.testing.assert_frame_equal(train_1, train_2)
    pd.testing.assert_frame_equal(test_1, test_2)

    all_records = set(combined["record_id"])
    split_records = set(train_1["record_id"]).union(set(test_1["record_id"]))

    assert all_records == split_records
    assert set(train_1["record_id"]).isdisjoint(set(test_1["record_id"]))


def test_make_summary_stats_table_matches_pandas(module_under_test):
    hospital_a, hospital_b = module_under_test.generate_hospital_datasets(module_under_test.GROUP_MEMBER_IDS)
    stats = module_under_test.make_summary_stats_table(hospital_a, hospital_b)

    assert list(stats.columns) == ["column", "A_mean", "B_mean", "A_std", "B_std"]
    assert len(stats) == 5

    row = stats.loc[stats["column"] == "risk_score"].iloc[0]

    assert np.isclose(row["A_mean"], hospital_a["risk_score"].mean())
    assert np.isclose(row["B_mean"], hospital_b["risk_score"].mean())
    assert np.isclose(row["A_std"], hospital_a["risk_score"].std(ddof=1))
    assert np.isclose(row["B_std"], hospital_b["risk_score"].std(ddof=1))


# ---------------------------------------------------------------------------
# TODO 1: make_design_matrix
# ---------------------------------------------------------------------------

def test_make_design_matrix_returns_expected_shape_and_values(module_under_test, toy_df):
    X, y = module_under_test.make_design_matrix(toy_df, target_col="risk_score")

    expected_X = np.array(
        [
            [1.0, 1.0, 0.5, 0.0, 1.0],
            [1.0, 2.0, -0.5, 1.0, 0.0],
            [1.0, -1.0, 1.5, 2.0, 1.0],
        ],
        dtype=float,
    )
    expected_y = np.array([2.0, 1.0, -1.0], dtype=float)

    assert isinstance(X, np.ndarray)
    assert isinstance(y, np.ndarray)
    assert X.dtype == float
    assert y.dtype == float
    assert X.shape == (3, 5)
    assert y.shape == (3,)
    np.testing.assert_allclose(X, expected_X)
    np.testing.assert_allclose(y, expected_y)


def test_make_design_matrix_uses_requested_target_column(module_under_test, toy_df):
    X, y = module_under_test.make_design_matrix(toy_df, target_col="needs_followup")

    assert X.shape == (3, 5)
    np.testing.assert_allclose(y, np.array([1.0, 0.0, 1.0]))


def test_make_design_matrix_first_column_is_intercept_for_generated_data(module_under_test):
    hospital_a, hospital_b = module_under_test.generate_hospital_datasets(module_under_test.GROUP_MEMBER_IDS)
    combined = pd.concat([hospital_a, hospital_b], ignore_index=True)

    X, y = module_under_test.make_design_matrix(combined, target_col="risk_score")

    assert X.shape == (120, 5)
    assert y.shape == (120,)
    np.testing.assert_allclose(X[:, 0], np.ones(120))


# ---------------------------------------------------------------------------
# mse helper
# ---------------------------------------------------------------------------

def test_mse_matches_manual_calculation(module_under_test, toy_design):
    X, y = toy_design
    w = np.array([0.25, 0.5, -0.25, 0.75, -0.5])

    pred = X @ w
    expected = np.mean((pred - y) ** 2)

    assert np.isclose(module_under_test.mse(X, y, w), expected)


def test_mse_zero_when_predictions_are_exact(module_under_test):
    X = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    w = np.array([2.0, 3.0])
    y = X @ w

    assert module_under_test.mse(X, y, w) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# TODO 2: plaintext_gradient
# ---------------------------------------------------------------------------

def test_plaintext_gradient_matches_manual_formula(module_under_test, toy_design):
    X, y = toy_design
    w = np.array([0.25, 0.5, -0.25, 0.75, -0.5])

    residual = X @ w - y
    expected_gradient = (2.0 / X.shape[0]) * (X.T @ residual)

    actual_gradient = module_under_test.plaintext_gradient(X, y, w)

    np.testing.assert_allclose(actual_gradient, expected_gradient)


def test_plaintext_gradient_at_zero_weights_for_toy_data(module_under_test, toy_design):
    X, y = toy_design
    w = np.zeros(X.shape[1])

    # At w=0, residual = -y.
    expected_gradient = (2.0 / 3.0) * (X.T @ (-y))

    actual_gradient = module_under_test.plaintext_gradient(X, y, w)

    np.testing.assert_allclose(actual_gradient, expected_gradient)


def test_plaintext_gradient_matches_finite_difference(module_under_test, toy_design):
    X, y = toy_design
    w = np.array([0.25, -0.2, 0.4, 0.1, -0.3], dtype=float)

    analytic = module_under_test.plaintext_gradient(X, y, w)

    epsilon = 1e-6
    numeric = np.zeros_like(w)

    for j in range(len(w)):
        w_plus = w.copy()
        w_minus = w.copy()
        w_plus[j] += epsilon
        w_minus[j] -= epsilon

        loss_plus = module_under_test.mse(X, y, w_plus)
        loss_minus = module_under_test.mse(X, y, w_minus)

        numeric[j] = (loss_plus - loss_minus) / (2.0 * epsilon)

    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# TODO 3: plaintext_train
# ---------------------------------------------------------------------------

def test_plaintext_train_zero_steps_returns_zero_weights_and_empty_history(module_under_test, toy_design):
    X, y = toy_design

    w, history = module_under_test.plaintext_train(X, y, learning_rate=0.05, steps=0)

    np.testing.assert_allclose(w, np.zeros(X.shape[1]))
    assert history == []


def test_plaintext_train_one_step_matches_manual_update(module_under_test, toy_design):
    X, y = toy_design
    learning_rate = 0.05
    w0 = np.zeros(X.shape[1])

    grad0 = module_under_test.plaintext_gradient(X, y, w0)
    expected_w1 = w0 - learning_rate * grad0
    expected_mse = module_under_test.mse(X, y, expected_w1)

    w1, history = module_under_test.plaintext_train(X, y, learning_rate=learning_rate, steps=1)

    np.testing.assert_allclose(w1, expected_w1)
    assert len(history) == 1
    assert history[0] == pytest.approx(expected_mse)


def test_plaintext_train_history_length_and_mse_decreases_on_generated_data(module_under_test):
    hospital_a, hospital_b = module_under_test.generate_hospital_datasets(module_under_test.GROUP_MEMBER_IDS)
    combined = pd.concat([hospital_a, hospital_b], ignore_index=True)
    train_df, _ = module_under_test.split_train_test(
        combined,
        train_ratio=module_under_test.TRAIN_RATIO,
        group_ids=module_under_test.GROUP_MEMBER_IDS,
    )

    X_train, y_train = module_under_test.make_design_matrix(train_df, "risk_score")
    initial_mse = module_under_test.mse(X_train, y_train, np.zeros(X_train.shape[1]))

    w, history = module_under_test.plaintext_train(
        X_train,
        y_train,
        learning_rate=module_under_test.LEARNING_RATE,
        steps=module_under_test.LINEAR_STEPS,
    )

    assert w.shape == (X_train.shape[1],)
    assert len(history) == module_under_test.LINEAR_STEPS
    assert history[-1] < initial_mse

    # With the assignment's small learning rate and synthetic data,
    # the history should be non-increasing.
    assert all(later <= earlier + 1e-12 for earlier, later in zip(history, history[1:]))


# ---------------------------------------------------------------------------
# TODO 4: local_gradient
# ---------------------------------------------------------------------------

def test_local_gradient_returns_sum_not_mean(module_under_test, toy_design):
    X, y = toy_design
    w = np.array([0.25, 0.5, -0.25, 0.75, -0.5])

    expected_sum = 2.0 * (X.T @ (X @ w - y))
    expected_n = X.shape[0]

    actual_sum, actual_n = module_under_test.local_gradient(X, y, w)

    np.testing.assert_allclose(actual_sum, expected_sum)
    assert actual_n == expected_n


def test_local_gradient_single_row_case(module_under_test):
    X = np.array([[1.0, 2.0, -1.0]], dtype=float)
    y = np.array([3.0], dtype=float)
    w = np.array([0.5, 1.0, -0.5], dtype=float)

    residual = X @ w - y
    expected_sum = 2.0 * (X.T @ residual)

    actual_sum, actual_n = module_under_test.local_gradient(X, y, w)

    np.testing.assert_allclose(actual_sum, expected_sum)
    assert actual_n == 1


# ---------------------------------------------------------------------------
# Distributed gradient and TODO 5: plaintext_distributed_train
# ---------------------------------------------------------------------------

def test_plaintext_distributed_gradient_matches_central_gradient(module_under_test, toy_design):
    X, y = toy_design
    w = np.array([0.25, -0.1, 0.2, 0.3, -0.4])

    X_a, y_a = X[:2], y[:2]
    X_b, y_b = X[2:], y[2:]

    central_gradient = module_under_test.plaintext_gradient(X, y, w)
    distributed_gradient = module_under_test.plaintext_distributed_gradient(X_a, y_a, X_b, y_b, w)

    np.testing.assert_allclose(distributed_gradient, central_gradient)


def test_plaintext_distributed_train_zero_steps_returns_zero_weights_and_empty_history(module_under_test, toy_design):
    X, y = toy_design
    X_a, y_a = X[:2], y[:2]
    X_b, y_b = X[2:], y[2:]

    w, history = module_under_test.plaintext_distributed_train(
        X_a,
        y_a,
        X_b,
        y_b,
        learning_rate=0.05,
        steps=0,
    )

    np.testing.assert_allclose(w, np.zeros(X.shape[1]))
    assert history == []


def test_plaintext_distributed_train_one_step_matches_central_one_step(module_under_test, toy_design):
    X, y = toy_design
    X_a, y_a = X[:2], y[:2]
    X_b, y_b = X[2:], y[2:]

    learning_rate = 0.05

    central_w, central_history = module_under_test.plaintext_train(
        X,
        y,
        learning_rate=learning_rate,
        steps=1,
    )
    distributed_w, distributed_history = module_under_test.plaintext_distributed_train(
        X_a,
        y_a,
        X_b,
        y_b,
        learning_rate=learning_rate,
        steps=1,
    )

    np.testing.assert_allclose(distributed_w, central_w)
    np.testing.assert_allclose(distributed_history, central_history)


def test_plaintext_distributed_train_matches_central_when_data_split_is_same_order(module_under_test, toy_design):
    X, y = toy_design
    X_a, y_a = X[:2], y[:2]
    X_b, y_b = X[2:], y[2:]

    central_w, central_history = module_under_test.plaintext_train(
        X,
        y,
        learning_rate=0.05,
        steps=8,
    )
    distributed_w, distributed_history = module_under_test.plaintext_distributed_train(
        X_a,
        y_a,
        X_b,
        y_b,
        learning_rate=0.05,
        steps=8,
    )

    np.testing.assert_allclose(distributed_w, central_w)
    np.testing.assert_allclose(distributed_history, central_history)


def test_plaintext_distributed_train_matches_central_on_generated_train_data(module_under_test):
    hospital_a, hospital_b = module_under_test.generate_hospital_datasets(module_under_test.GROUP_MEMBER_IDS)
    combined = pd.concat([hospital_a, hospital_b], ignore_index=True)

    train_df, _ = module_under_test.split_train_test(
        combined,
        train_ratio=module_under_test.TRAIN_RATIO,
        group_ids=module_under_test.GROUP_MEMBER_IDS,
    )

    train_a = train_df[train_df["hospital"] == "A"].reset_index(drop=True)
    train_b = train_df[train_df["hospital"] == "B"].reset_index(drop=True)

    X_train, y_train = module_under_test.make_design_matrix(train_df, "risk_score")
    X_a, y_a = module_under_test.make_design_matrix(train_a, "risk_score")
    X_b, y_b = module_under_test.make_design_matrix(train_b, "risk_score")

    central_w, central_history = module_under_test.plaintext_train(
        X_train,
        y_train,
        learning_rate=module_under_test.LEARNING_RATE,
        steps=module_under_test.LINEAR_STEPS,
    )
    distributed_w, distributed_history = module_under_test.plaintext_distributed_train(
        X_a,
        y_a,
        X_b,
        y_b,
        learning_rate=module_under_test.LEARNING_RATE,
        steps=module_under_test.LINEAR_STEPS,
    )

    np.testing.assert_allclose(distributed_w, central_w, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(distributed_history, central_history, rtol=1e-12, atol=1e-12)


def test_initial_distributed_gradient_matches_initial_central_gradient_on_generated_data(module_under_test):
    hospital_a, hospital_b = module_under_test.generate_hospital_datasets(module_under_test.GROUP_MEMBER_IDS)
    combined = pd.concat([hospital_a, hospital_b], ignore_index=True)

    train_df, _ = module_under_test.split_train_test(
        combined,
        train_ratio=module_under_test.TRAIN_RATIO,
        group_ids=module_under_test.GROUP_MEMBER_IDS,
    )

    train_a = train_df[train_df["hospital"] == "A"].reset_index(drop=True)
    train_b = train_df[train_df["hospital"] == "B"].reset_index(drop=True)

    X_train, y_train = module_under_test.make_design_matrix(train_df, "risk_score")
    X_a, y_a = module_under_test.make_design_matrix(train_a, "risk_score")
    X_b, y_b = module_under_test.make_design_matrix(train_b, "risk_score")

    w0 = np.zeros(X_train.shape[1], dtype=float)

    central_gradient = module_under_test.plaintext_gradient(X_train, y_train, w0)
    distributed_gradient = module_under_test.plaintext_distributed_gradient(X_a, y_a, X_b, y_b, w0)

    np.testing.assert_allclose(distributed_gradient, central_gradient, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Plot helper smoke test
# ---------------------------------------------------------------------------

def test_plot_histories_creates_png_file(module_under_test, tmp_path):
    out_path = tmp_path / "training_curve_test.png"

    module_under_test.plot_histories(
        history_central=[3.0, 2.0, 1.5],
        history_distributed=[3.0, 2.0, 1.5],
        history_mpc=[3.1, 2.2, 1.7],
        out_path=out_path,
    )

    assert out_path.exists()
    assert out_path.stat().st_size > 0