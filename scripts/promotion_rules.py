# Pure decision rules for promotion. No MLflow calls here, so they are easy to test.


def passes_quality_gate(test_rmse, test_r2, max_rmse, min_r2):
    # A candidate must meet BOTH limits on the test set (inclusive):
    # the error must be small enough AND the R2 must be high enough
    return test_rmse <= max_rmse and test_r2 >= min_r2


def should_promote(candidate_cv_rmse, production_cv_rmse, gate_passed):
    # Rule 1: a candidate that fails the quality gate is never promoted
    if not gate_passed:
        return False

    # Rule 2: if there is no Production model yet, the first passing candidate is promoted
    if production_cv_rmse is None:
        return True

    # Rule 3: promote only if strictly better. For an error, LOWER is better.
    # Equal scores keep the current Production model (no pointless swap).
    return candidate_cv_rmse < production_cv_rmse
