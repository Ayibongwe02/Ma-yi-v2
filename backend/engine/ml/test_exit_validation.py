from engine.ml.exit_validation import run_exit_validation, wilson_interval


def test_exit_validation_suite_passes_all_policy_cases():
    report = run_exit_validation()

    assert report["ok"] is True
    assert report["status"] == "ready"
    assert report["passed"] == report["total"] == 5
    assert all(case["passed"] for case in report["cases"])


def test_wilson_interval_is_bounded_and_narrows_with_more_samples():
    low = wilson_interval(5, 10)
    high = wilson_interval(50, 100)

    assert 0 <= low[0] <= low[1] <= 1
    assert high[1] - high[0] < low[1] - low[0]
    assert wilson_interval(0, 0) == (0.0, 0.0)
