import math

from scipy.stats import chi2_contingency, fisher_exact

from analogy import analysis as A


def rows(target, ttype, condition, solved, n):
    """n fake scored answers, the first `solved` of them correct."""
    return [{"target": target, "target_type": ttype, "condition": condition, "solved": i < solved}
            for i in range(n)]


def make_data(control=3, no_hint=15, hint=24, rad_control=25, n=30):
    data = []
    for t in ("orchard", "statue"):
        data += rows(t, "new", "control", control, n)
        data += rows(t, "new", "no_hint", no_hint, n)
        data += rows(t, "new", "hint", hint, n)
    for c, k in (("control", rad_control), ("no_hint", 28), ("hint", 29)):
        data += rows("radiation", "classic", c, k, n)
    return data


def test_wilson_known_value():
    lo, hi = A.wilson(10, 30)
    assert abs(lo - 0.1923) < 1e-3 and abs(hi - 0.5122) < 1e-3


def test_newcombe_contains_difference():
    d, lo, hi = A.newcombe_diff(6, 60, 30, 60)
    assert math.isclose(d, 0.4)
    assert lo < d < hi and -1 <= lo and hi <= 1


def test_chi_square_matches_scipy():
    r = A.compare_two("a", (10, 60), "b", (30, 60))
    chi2, p, _, _ = chi2_contingency([[10, 50], [30, 30]], correction=True)
    assert r["method"].startswith("chi-square")
    assert math.isclose(r["statistic"], chi2) and math.isclose(r["p"], p)
    assert r["effect"] > 0  # group b is higher


def test_fisher_used_for_small_counts():
    r = A.compare_two("a", (0, 10), "b", (4, 10))
    _, p = fisher_exact([[0, 10], [4, 6]])
    assert r["method"] == "Fisher exact" and math.isclose(r["p"], p)


def test_no_variation_and_missing_group():
    assert A.compare_two("a", (0, 30), "b", (0, 30))["p"] == 1.0
    assert A.compare_two("a", (0, 0), "b", (5, 30))["method"] == "none"


def test_unscored_rows_are_ignored():
    data = make_data() + [{"target": "orchard", "target_type": "new", "condition": "control", "solved": None}]
    res = A.analyze_model(data)
    assert res["pooled_new"]["control"] == (6, 60)


def test_verdicts_follow_the_data():
    res = A.analyze_model(make_data())
    v = A.verdicts(res)
    assert v["P1"][0] == "supported"  # radiation control 83% >> 10%, new control 10%
    assert v["P2"][0] == "supported"  # 10% -> 50%
    assert res["targets"][0] == "radiation"

    flat = A.analyze_model(make_data(control=10, no_hint=10))
    assert A.verdicts(flat)["P2"][0] == "not supported"


def test_ceiling_warning_for_hint_gain():
    res = A.analyze_model(make_data(no_hint=27, hint=29))
    label, text = A.verdicts(res)["P3"]
    assert label == "supported" and "ceiling" in text


def test_missing_condition_is_handled():
    data = [r for r in make_data() if r["condition"] != "hint"]
    res = A.analyze_model(data)
    assert A.verdicts(res)["P3"][0] == "not tested"


def test_model_comparison():
    results = {"big": A.analyze_model(make_data()), "small": A.analyze_model(make_data(no_hint=5))}
    out = A.compare_models(results)
    assert len(out) == 3
    no_hint = [r for r in out if r["group"].endswith("no hint")][0]
    assert no_hint["diff"] < 0 and no_hint["p"] < 0.05
