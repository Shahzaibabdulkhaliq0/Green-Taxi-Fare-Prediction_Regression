# Tests for the promotion decision rules (no MLflow or DagsHub needed)
from scripts.promotion_rules import passes_quality_gate, should_promote


# The gate needs BOTH a small enough RMSE and a high enough R2
def test_gate_passes_when_both_metrics_are_good():
    assert passes_quality_gate(2.5, 0.90, max_rmse=3.0, min_r2=0.85) is True


def test_gate_fails_when_rmse_is_too_high():
    assert passes_quality_gate(3.5, 0.90, max_rmse=3.0, min_r2=0.85) is False


def test_gate_fails_when_r2_is_too_low():
    assert passes_quality_gate(2.5, 0.80, max_rmse=3.0, min_r2=0.85) is False


# Exactly at the threshold counts as passing
def test_gate_boundary_is_inclusive():
    assert passes_quality_gate(3.0, 0.85, max_rmse=3.0, min_r2=0.85) is True


# Rule 1: a failed gate is never promoted, even with no Production model
def test_failed_gate_never_promotes():
    assert should_promote(2.0, None, gate_passed=False) is False


def test_failed_gate_keeps_current_production():
    assert should_promote(2.0, 2.5, gate_passed=False) is False


# Rule 2: first passing candidate goes to Production when none exists
def test_first_passing_candidate_is_promoted():
    assert should_promote(2.5, None, gate_passed=True) is True


# Rule 3: promote only when the error is strictly LOWER
def test_lower_error_candidate_is_promoted():
    assert should_promote(2.4, 2.5, gate_passed=True) is True


def test_higher_error_candidate_keeps_production():
    assert should_promote(2.6, 2.5, gate_passed=True) is False


def test_equal_candidate_keeps_production():
    assert should_promote(2.5, 2.5, gate_passed=True) is False
