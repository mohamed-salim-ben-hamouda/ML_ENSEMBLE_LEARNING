"""Checks of the parts added for MLflow, the live site and the decision views (small models, fast)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from tdsp_ensemble import bundles, decision, tracking
from tdsp_ensemble.datasets import get_spec, load_prepared
from tdsp_ensemble.protocol import get_models, make_pipeline, split_data


def test_kidney1_impossible_values_become_missing():
    # sodium 4.5 and potassium 39 / 47 mEq/L are not compatible with life: typing errors
    X, _, _ = load_prepared(get_spec("kidney1"))
    assert X["sod"].min() > 100
    assert X["pot"].max() < 10


@pytest.fixture(scope="module")
def fitted():
    """The 8 models of the protocol on heart3, one light setting each (no grid search)."""
    X, y, _ = load_prepared(get_spec("heart3"))
    X_tr, X_te, y_tr, y_te = split_data(X, y)
    light = {"Bagging": {"n_estimators": 20}, "RandomForest": {"n_estimators": 30}, "GradientBoosting": {"n_estimators": 30},
             "AdaBoost": {"n_estimators": 30}, "XGBoost": {"n_estimators": 30}, "DecisionTree (ref)": {"max_depth": 4}}
    models = {}
    for name, (_, est, _) in get_models().items():
        models[name] = make_pipeline(est.set_params(**light.get(name, {}))).fit(X_tr, y_tr)
    return models, X_tr, X_te, y_tr, y_te


def test_feature_groups_rebuild_the_original_variables(fitted):
    _, X_tr, X_te, _, _ = fitted
    feats = decision.describe_features(pd.concat([X_tr, X_te]))
    by_name = {f["name"]: f for f in feats}
    assert by_name["cp"]["kind"] == "category" and len(by_name["cp"]["columns"]) == 4
    assert by_name["sex"]["kind"] == "binary"
    assert by_name["age"]["kind"] == "number"
    assert sorted(c for f in feats for c in f["columns"]) == sorted(X_tr.columns)


@pytest.mark.parametrize("name", list(get_models()))
def test_decision_trace_ends_at_the_model_probability(fitted, name):
    """What the site animates must land exactly on what the model predicts."""
    models, X_tr, X_te, _, _ = fitted
    for i in range(5):
        row = X_te.iloc[[i]]
        t = decision.trace(models[name], name, row)
        assert t["probability"] == pytest.approx(models[name].predict_proba(row)[0, 1], abs=1e-9)
        assert t["end"] == pytest.approx(t["probability"], abs=1e-4)


def test_tree_path_answers_match_the_patient_values(fitted):
    models, _, X_te, _, _ = fitted
    row = X_te.iloc[[0]]
    t = decision.trace(models["DecisionTree (ref)"], "DecisionTree (ref)", row)
    assert 1 <= len(t["path"]) <= 4
    for step in t["path"]:
        assert step["yes"] == (step["value"] <= step["threshold"])


def test_reasons_add_up_to_the_risk(fitted):
    models, X_tr, X_te, _, _ = fitted
    r = decision.reasons(models["RandomForest"], X_tr, X_te.iloc[[0]])
    total = r["base"] + sum(x["impact"] for x in r["reasons"])
    assert total == pytest.approx(models["RandomForest"].predict_proba(X_te.iloc[[0]])[0, 1], abs=1e-3)


def test_bundle_roundtrip(tmp_path, fitted, monkeypatch):
    models, X_tr, X_te, y_tr, y_te = fitted
    monkeypatch.setattr(bundles, "MODELS_DIR", tmp_path)
    bundles.save("heart_D3", models, X_tr, X_te, y_tr, y_te, best="AdaBoost", threshold=0.43, cv_f1={"AdaBoost": 0.8})
    b = bundles.load("heart_D3")
    assert b["best"] == "AdaBoost" and list(b["models"]) == list(models)
    np.testing.assert_allclose(b["models"]["XGBoost"].predict_proba(X_te), models["XGBoost"].predict_proba(X_te))


def test_challenger_needs_a_better_cv_score():
    assert tracking.recommend(0.83, None)["promote"] is True
    assert tracking.recommend(0.84, 0.83)["promote"] is True
    assert tracking.recommend(0.83, 0.83)["promote"] is False
    assert tracking.recommend(0.82, 0.83)["promote"] is False


def test_smote_never_invents_a_category():
    from tdsp_ensemble.smote import smote_pipeline
    X, y, _ = load_prepared(get_spec("heart4"))
    pipe = smote_pipeline(get_models()["LogisticRegression (ref)"][1], X).fit(X, y)
    Xs, ys = pipe[:-1].fit_resample(X, y)
    assert ys.mean() == pytest.approx(0.5)
    j = list(X.columns).index("sex")
    assert len(np.unique(np.round(np.asarray(Xs)[:, j], 6))) == 2


def test_nested_cv_predicts_every_patient_once():
    from tdsp_ensemble.nested import nested_scores
    X, y, _ = load_prepared(get_spec("kidney3"))
    _, est, grid = get_models()["LogisticRegression (ref)"]
    folds, oof = nested_scores(est, grid, X, y, StratifiedKFold(5, shuffle=True, random_state=42))
    assert len(folds) == 5 and not np.isnan(oof).any()


# ------------------------------------------------------------------------------------------ live run
@pytest.fixture()
def quick_flow(monkeypatch, tmp_path):
    """A live run with one setting per model and no n8n: the whole sequence in a few seconds."""
    from tdsp_ensemble import flow
    light = {n: (f, e, {k: v[:1] for k, v in g.items()}) for n, (f, e, g) in get_models().items()}
    monkeypatch.setattr(flow, "get_models", lambda: light)
    monkeypatch.setattr(flow, "FLOW_DIR", tmp_path)
    monkeypatch.setattr(bundles, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(tracking, "available", lambda: False)
    monkeypatch.setattr(flow, "RUNS", {})
    return flow


def _until(cond, seconds=90):
    import time
    end = time.time() + seconds
    while not cond():
        assert time.time() < end, "timeout"
        time.sleep(0.05)


def test_live_run_waits_for_a_person_then_finishes(quick_flow):
    run = quick_flow.start("kidney3", driver="python")
    _until(lambda: run.status in ("waiting", "failed"))
    assert run.status == "waiting", run.events[-1]
    types = [e["type"] for e in run.events]
    assert types.count("model_done") == 8 and "decision" not in types
    quick_flow.answer(run.id, False)
    _until(lambda: run.status in ("done", "failed"))
    assert run.status == "done", run.events[-1]
    assert [e["step"] for e in run.events if e["type"] == "step_done"] == ["clean", "check", "split", "choose", "explain"]
    with pytest.raises(quick_flow.FlowError):
        quick_flow.answer(run.id, True)                # the decision cannot be changed afterwards


def test_steps_are_refused_out_of_order_or_from_another_driver(quick_flow, monkeypatch):
    monkeypatch.setattr(quick_flow, "_call_n8n", lambda run: True)
    run = quick_flow.start("kidney3")
    with pytest.raises(quick_flow.FlowError):
        quick_flow.step(run.id, "train", "Bagging")
    with pytest.raises(quick_flow.FlowError):
        quick_flow.step(run.id, "clean", caller="python")
    with pytest.raises(quick_flow.FlowError):
        quick_flow.wait_for_approval(run.id, "http://example.com/steal")
    run.driver = "stopped"                             # keeps the n8n watchdog quiet


def test_a_repeated_step_runs_only_once(quick_flow, monkeypatch):
    """n8n sent "choose" 8 times (once per model of the loop) and MLflow got 8 versions."""
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setattr(quick_flow, "_call_n8n", lambda run: True)
    run = quick_flow.start("kidney3")
    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(lambda _: quick_flow.step(run.id, "clean"), range(8)))
    assert all(x == answers[0] for x in answers)
    assert [e["type"] for e in run.events].count("step_done") == 1
    run.driver = "stopped"


def test_live_workflow_asks_for_one_choice_and_calls_known_addresses():
    import json
    from tdsp_ensemble.config import ROOT
    wf = json.loads((ROOT / "n8n" / "workflows" / "04_live_pipeline.json").read_text(encoding="utf-8"))
    nodes = {n["name"]: n for n in wf["nodes"]}
    assert nodes["Choose the best"].get("executeOnce") is True       # its input is the 8 models of the loop
    steps = {n["parameters"]["url"].split("/steps/")[1] for n in wf["nodes"] if "/steps/" in n["parameters"].get("url", "")}
    assert steps == {"clean", "check", "split", "train", "choose", "explain"}
    for source, out in wf["connections"].items():
        assert source in nodes and all(t["node"] in nodes for branch in out["main"] for t in branch)


def test_check_step_measures_the_known_leaks(quick_flow):
    for code, column in (("heart4", "time"), ("liver3", "Prev_known_cirrhosis"), ("skin1", "dx_type")):
        run = quick_flow.Run(get_spec(code))
        quick_flow._clean(run)
        c = next(c for c in quick_flow._check(run)["columns"] if c["raw"] == column)
        assert c["status"] == "rejected" and c["why"] == "leak" and c["alone"] > 0.7


def test_patient_values_survive_the_trip_to_the_site(fitted):
    from tdsp_ensemble import flow
    _, X_tr, X_te, _, _ = fitted
    feats = decision.describe_features(pd.concat([X_tr, X_te]))
    for i in range(10):
        back = flow.to_row(feats, X_te.columns, flow.to_values(feats, X_te.iloc[i]))
        np.testing.assert_allclose(back.iloc[0].to_numpy(float), X_te.iloc[i].to_numpy(float), equal_nan=True)


# ------------------------------------------------------------------------------ extra checks in the report
def test_extra_checks_compare_with_and_without_smote_and_nested_cv(tmp_path, monkeypatch):
    from tdsp_ensemble import extras
    monkeypatch.setattr(extras, "RESULTS_DIR", tmp_path)
    med = pd.DataFrame([{"dataset_id": d, "paper_id": d, "model": m, "cv_f1_mean": f, "test_accuracy": 0.8}
                        for d, base in (("D1", .7), ("D2", .8), ("D3", .9)) for m, f in (("A", base), ("B", base - .1), ("C", base - .2))])
    assert extras.extra_checks(med)[1].keys() == {"article"}                    # nothing else computed yet: no crash
    med.assign(nested_f1_mean=med.cv_f1_mean - 0.02)[["dataset_id", "model", "nested_f1_mean"]].to_csv(tmp_path / "nested_cv.csv", index=False)
    rows = [{"dataset_id": d, "minority_is_disease": True, "model": m, "smote": s, "f1": .5 + .1 * s, "recall": .4 + .2 * s, "precision": .6 - .1 * s,
             "roc_auc": .7, "auprc": .5} for d in ("D1", "D2") for m in ("A", "B") for s in (False, True)]
    pd.DataFrame(rows).to_csv(tmp_path / "smote_comparison.csv", index=False)
    summary, tables = extras.extra_checks(med)
    assert summary["nested"]["mean_gap"] == pytest.approx(0.02) and summary["nested"]["best_model"] == "A"
    assert summary["nested"]["same_best_model"] == 3
    assert tables["smote_per_dataset"]["recall change"].tolist() == pytest.approx([.2, .2])
    assert tables["smote_per_dataset"]["precision change"].tolist() == pytest.approx([-.1, -.1])


def test_a_patient_is_on_the_edge_only_when_the_risk_is_near_half():
    from tdsp_ensemble import flow
    y = np.array([1, 0, 1, 0])
    assert "On the edge" not in dict(flow._examples(np.array([1., 0., 1., 0.]), y, 0.5))
    assert dict(flow._examples(np.array([1., 0., .55, 0.]), y, 0.5))["On the edge"] == 2


def test_risk_map_also_works_with_a_category_axis(fitted):
    """skin1 has one numeric measurement (age) only: its map needs a category as second axis."""
    models, X_tr, X_te, _, _ = fitted
    feats = {f["name"]: f for f in decision.describe_features(pd.concat([X_tr, X_te]))}
    row, m = X_te.iloc[[0]], {"RandomForest": models["RandomForest"]}
    out = decision.risk_map(m, row, feats["age"], feats["cp"], X_te)
    assert (out["nx"], out["ny"], out["y_range"]) == (34, 4, [-0.5, 3.5]) and len(out["risk"]["RandomForest"]) == 34 * 4
    changed = row.copy()                               # last cell: oldest age, last chest pain type
    changed["age"], changed[feats["cp"]["columns"]] = out["x_range"][1], [0., 0., 0., 1.]
    assert out["risk"]["RandomForest"][-1] == pytest.approx(100 * models["RandomForest"].predict_proba(changed)[0, 1], abs=0.51)


def test_every_dataset_has_two_map_axes():
    from tdsp_ensemble import flow
    from tdsp_ensemble.datasets import SPECS
    for s in SPECS:
        X, _, _ = load_prepared(s)
        feats = decision.describe_features(X)
        axes = flow._map_axes(feats, [f["name"] for f in feats])
        assert len(set(axes)) == 2 and feats[[f["name"] for f in feats].index(axes[0])]["kind"] == "number", s.code


def test_saved_models_use_the_portable_xgboost_format(fitted, tmp_path, monkeypatch):
    """A file written in Docker (Linux) could not be opened on Windows: XGBoost's pickle depends on the system."""
    import joblib
    models, X_tr, X_te, y_tr, y_te = fitted
    monkeypatch.setattr(bundles, "MODELS_DIR", tmp_path)
    bundles.save("d", models, X_tr, X_te, y_tr, y_te, best="XGBoost", threshold=0.5, cv_f1={})
    stored = joblib.load(bundles.path("d"))["models"]["XGBoost"]
    assert isinstance(stored, dict) and isinstance(stored["ubj"], bytes)
    back = bundles.load("d")["models"]
    for name, m in models.items():
        np.testing.assert_array_equal(back[name].predict_proba(X_te), m.predict_proba(X_te))
    assert decision.trace(back["XGBoost"], "XGBoost", X_te.iloc[[0]]) == decision.trace(models["XGBoost"], "XGBoost", X_te.iloc[[0]])
