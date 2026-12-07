"""catbench_rank.py: catbench-median reconstruction, table guard, clear-winner rule, macro ranking."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import catbench_rank as cr  # noqa: E402


def write_model(result: Path, model: str, errors: list[float], median=1):
    d = {"calculation_settings": {}}
    for i, e in enumerate(errors):
        # calc 0 is off by 5 eV: only the median calculation may be used
        d[f"r{i}"] = {"reference": {"ads_eng": 1.0}, "final": {"median_num": median},
                      "0": {"ads_eng": 6.0}, str(median): {"ads_eng": 1.0 + e}}
    (result / model).mkdir(parents=True)
    (result / model / f"{model}_result.json").write_text(json.dumps(d))
    (result / model / f"{model}_anomaly_detection.json").write_text(
        json.dumps({"thresholds": {}, "normal": [f"r{i}" for i in range(len(errors))], "energy_anomaly": []}))


def table(path: Path, rows: dict):
    path.write_text("MLIP_name,MAE_total\n" + "".join(f"{k},{v}\n" for k, v in rows.items()))
    return path


def test_clear_winner(tmp_path, capsys):
    res = tmp_path / "ds" / "result"
    write_model(res, "Good", [0.05] * 40)
    write_model(res, "Bad", [0.30] * 40)
    t = table(tmp_path / "t.csv", {"Good": 0.05, "Bad": 0.30})
    assert cr.main(["--result", str(res), "--mae-table", str(t), "--out", str(tmp_path / "o")]) == 0
    out = capsys.readouterr().out
    assert out.startswith("ds: use Good")
    rank = json.loads((tmp_path / "o" / "rank.json").read_text())
    assert [m["model"] for m in rank["datasets"][0]["models"]] == ["Good", "Bad"]


def test_no_clear_winner_when_close_or_small(tmp_path, capsys):
    res = tmp_path / "close" / "result"
    write_model(res, "A", [0.10, -0.12] * 20)
    write_model(res, "B", [-0.12, 0.10] * 20)
    cr.main(["--result", str(res)])
    assert "no clear winner" in capsys.readouterr().out
    res2 = tmp_path / "small" / "result"
    write_model(res2, "A", [0.01] * 5)
    write_model(res2, "B", [0.50] * 5)
    cr.main(["--result", str(res2)])
    assert "only 5 shared reactions" in capsys.readouterr().out


def test_stops_when_reconstruction_disagrees_with_catbench(tmp_path):
    res = tmp_path / "ds" / "result"
    write_model(res, "A", [0.1] * 30)
    write_model(res, "B", [0.2] * 30)
    with pytest.raises(SystemExit, match="!= catbench"):
        cr.main(["--result", str(res), "--mae-table", str(table(tmp_path / "t.csv", {"A": 0.15, "B": 0.2}))])


def test_macro_over_datasets(tmp_path):
    big, small = tmp_path / "big" / "result", tmp_path / "small" / "result"
    write_model(big, "A", [0.10] * 200)
    write_model(big, "B", [0.12] * 200)
    write_model(small, "A", [0.30] * 20)
    write_model(small, "B", [0.15] * 20)
    cr.main(["--result", str(big), "--result", str(small), "--out", str(tmp_path / "o")])
    macro = json.loads((tmp_path / "o" / "rank.json").read_text())["macro"]["ranking"]
    # pooled favours A (the big set dominates); the macro mean favours B
    assert [m["model"] for m in macro] == ["B", "A"]
    assert macro[1]["pooled_mae"] < macro[0]["pooled_mae"]


def test_an_incomplete_model_is_never_best_or_clear_winner(tmp_path, capsys):
    res = tmp_path / "ds" / "result"
    write_model(res, "Partial", [0.01] * 25)            # easy subset, lowest MAE
    write_model(res, "Full", [0.10, -0.10] * 20)
    write_model(res, "Full2", [0.30, -0.30] * 20)
    cr.main(["--result", str(res), "--out", str(tmp_path / "o")])
    out = capsys.readouterr().out
    rank = json.loads((tmp_path / "o" / "rank.json").read_text())
    d = rank["datasets"][0]
    assert {r["model"]: r["complete"] for r in d["models"]} == {"Partial": False, "Full": True, "Full2": True}
    v = d["verdict"]
    assert (v["best"], v["runner_up"]) == ("Full", "Full2") and v["clear_winner"] is True
    assert v["incomplete"] == ["Partial"] and "use Full " in out and "incomplete: Partial" in out


def test_when_no_two_models_finish_everything_they_compare_on_shared_reactions(tmp_path):
    res = tmp_path / "ds" / "result"
    write_model(res, "A", [0.10] * 30)
    write_model(res, "B", [0.50] * 30)
    for name, drop in (("A", "r0"), ("B", "r1")):        # each misses a different reaction
        f = res / name / f"{name}_result.json"
        d = json.loads(f.read_text())
        del d[drop]
        f.write_text(json.dumps(d))
    cr.main(["--result", str(res), "--out", str(tmp_path / "o")])
    v = json.loads((tmp_path / "o" / "rank.json").read_text())["datasets"][0]["verdict"]
    assert v["best"] == "A" and v["basis"] == "the 28 reactions every compared model has" and v["n_shared"] == 28


def keyed_model(result, name, errs):
    d = {"calculation_settings": {}}
    for key, e in errs.items():
        d[key] = {"reference": {"ads_eng": 0.0}, "final": {"median_num": 0}, "0": {"ads_eng": e}}
    (result / name).mkdir(parents=True)
    (result / name / f"{name}_result.json").write_text(json.dumps(d))


def test_d3_runs_line_up_with_plain_runs_across_datasets(tmp_path, capsys):
    """A D3 dataset's results are `<model>_D3`; categories, macro and blind spots still see one model."""
    plain, d3 = tmp_path / "plain" / "result", tmp_path / "d3" / "result"
    for i, (res, suffix) in enumerate(((plain, ""), (d3, "_D3"))):
        for m, scale in (("A", 1.0), ("B", 2.0)):
            keys = {}
            for j in range(6):
                keys[f"Pt16_0.5H2(g) + * -> H*_{i}{j}"] = 0.05 * scale
                keys[f"Pt16_H2O(g) - H2(g) + * -> O*_{i}{j}"] = 0.06 * scale
                keys[f"Pt16_CO(g) + * -> CO*_{i}{j}"] = 0.07 * scale
                keys[f"Pt16_0.5N2(g) + * -> N*_{i}{j}"] = 0.9 * scale
                keys[f"Pt16_H2S(g) - H2(g) + * -> S*_{i}{j}"] = 0.04 * scale
            keyed_model(res, m + suffix, keys)
    cr.main(["--result", str(plain), "--result", str(d3), "--categories", "--out", str(tmp_path / "o")])
    rank = json.loads((tmp_path / "o" / "rank.json").read_text())
    assert rank["categories"]["models"] == ["A", "B"] and rank["categories"]["left_out"] == []
    assert rank["categories"]["fields"]["family"]["blind_spots"] == ["N"]
    assert rank["macro"]["models_in_every_dataset"] == ["A", "B"]
    assert [r["d3"] for r in rank["datasets"][1]["models"]] == [True, True]
    assert "leave out" not in capsys.readouterr().err


def test_a_model_missing_from_one_dataset_is_left_out_and_said(tmp_path, capsys):
    one, two = tmp_path / "one" / "result", tmp_path / "two" / "result"
    write_model(one, "A", [0.1] * 5)
    write_model(one, "B", [0.2] * 5)
    write_model(two, "A", [0.1] * 5)
    cr.main(["--result", str(one), "--result", str(two), "--categories", "--out", str(tmp_path / "o")])
    rank = json.loads((tmp_path / "o" / "rank.json").read_text())
    assert rank["categories"]["left_out"] == ["B"] and rank["macro"]["left_out"] == ["B"]
    assert "leave out B" in capsys.readouterr().err
    assert "leave out (not in every dataset): B" in (tmp_path / "o" / "rank.md").read_text()


def test_a_d3_and_plain_run_of_one_model_in_one_dataset_is_refused(tmp_path):
    res = tmp_path / "ds" / "result"
    write_model(res, "A", [0.1] * 5)
    write_model(res, "A_D3", [0.1] * 5)
    with pytest.raises(SystemExit, match="both a D3 and a non-D3 run"):
        cr.main(["--result", str(res)])


def test_category_blind_spots_need_enough_categories(tmp_path):
    def model(result, name, errs):
        d = {"calculation_settings": {}}
        for key, e in errs.items():
            d[key] = {"reference": {"ads_eng": 0.0}, "final": {"median_num": 0}, "0": {"ads_eng": e}}
        (result / name).mkdir(parents=True)
        (result / name / f"{name}_result.json").write_text(json.dumps(d))
    res = tmp_path / "ds" / "result"
    keys = {}
    for i in range(6):
        keys[f"Pt16_0.5H2(g) + * -> H*_{i}"] = 0.05
        keys[f"Pt16_H2O(g) - H2(g) + * -> O*_{i}"] = 0.06
        keys[f"Pt16_CO(g) + * -> CO*_{i}"] = 0.07
        keys[f"Pt16_0.5N2(g) + * -> N*_{i}"] = 0.9      # every model is worst here
        keys[f"Pt16_H2S(g) - H2(g) + * -> S*_{i}"] = 0.04
    model(res, "A", keys)
    model(res, "B", {k: v * 1.5 for k, v in keys.items()})
    cr.main(["--result", str(res), "--categories", "--out", str(tmp_path / "o")])
    fam = json.loads((tmp_path / "o" / "rank.json").read_text())["categories"]["fields"]["family"]
    assert fam["blind_spots"] == ["N"]
    assert fam["table"]["N"]["A"]["n"] == 6
    mat = json.loads((tmp_path / "o" / "rank.json").read_text())["categories"]["fields"]["material"]
    assert mat["blind_spots"] == []          # one material class: no quartile, no call


def custom_model(result, name, errs: dict):
    d = {"calculation_settings": {}}
    for key, e in errs.items():
        d[key] = {"reference": {"ads_eng": 0.0}, "final": {"median_num": 0}, "0": {"ads_eng": e}}
    (result / name).mkdir(parents=True)
    (result / name / f"{name}_result.json").write_text(json.dumps(d))
    (result / name / f"{name}_anomaly_detection.json").write_text(
        json.dumps({"thresholds": {}, "normal": list(errs), "energy_anomaly": []}))


def test_fallback_compares_every_model_on_the_same_reactions(tmp_path):
    """No model has all 100 reactions; A and C have 99 (each misses a different one), B 25.
    C beats A on the 98 they share, so A must not be recommended off B's 25."""
    res = tmp_path / "ds" / "result"
    custom_model(res, "A", {f"r{i}": 0.10 * (-1) ** i for i in range(99)})
    custom_model(res, "B", {f"r{i}": 0.105 * (-1) ** i for i in range(25)})
    custom_model(res, "C", {f"r{i}": (0.11 if i < 25 else 0.02) * (-1) ** i for i in range(1, 100)})
    cr.main(["--result", str(res), "--out", str(tmp_path / "o")])
    v = json.loads((tmp_path / "o" / "rank.json").read_text())["datasets"][0]["verdict"]
    assert v["best"] == "C" and v["runner_up"] == "A" and v["n_shared"] == 98 and v["incomplete"] == ["B"]
    assert v["clear_winner"] is True


def test_a_tiny_model_neither_wins_nor_shrinks_the_comparison(tmp_path):
    res = tmp_path / "ds" / "result"
    custom_model(res, "Tiny", {f"r{i}": 0.001 for i in range(3)})
    custom_model(res, "A", {f"r{i}": 0.10 for i in range(99)})
    custom_model(res, "B", {f"r{i}": 0.30 for i in range(1, 100)})
    cr.main(["--result", str(res), "--out", str(tmp_path / "o")])
    v = json.loads((tmp_path / "o" / "rank.json").read_text())["datasets"][0]["verdict"]
    assert (v["best"], v["runner_up"], v["n_shared"]) == ("A", "B", 98) and "Tiny" in v["incomplete"]


def test_the_best_must_beat_every_other_model(tmp_path):
    res = tmp_path / "ds" / "result"
    write_model(res, "A", [0.10, -0.10] * 20)
    write_model(res, "B", [0.30, -0.30] * 20)
    write_model(res, "C", [0.05, -0.1502] * 20)       # MAE a hair above A, but wins half the reactions
    cr.main(["--result", str(res), "--out", str(tmp_path / "o")])
    v = json.loads((tmp_path / "o" / "rank.json").read_text())["datasets"][0]["verdict"]
    assert v["best"] == "A" and v["clear_winner"] is False


def test_too_few_common_reactions_gives_no_recommendation(tmp_path):
    res = tmp_path / "ds" / "result"
    custom_model(res, "A", {f"r{i}": 0.1 for i in range(10)})
    custom_model(res, "B", {f"r{i}": 0.3 for i in range(5, 15)})
    cr.main(["--result", str(res), "--out", str(tmp_path / "o")])
    v = json.loads((tmp_path / "o" / "rank.json").read_text())["datasets"][0]["verdict"]
    assert v["clear_winner"] is False and v["n_shared"] == 5


def test_models_matches_the_exact_name_before_its_d3_twin(tmp_path):
    res = tmp_path / "ds" / "result"
    write_model(res, "A", [0.1] * 25)
    write_model(res, "A_D3", [0.2] * 25)
    write_model(res, "B", [0.3] * 25)
    cr.main(["--result", str(res), "--models", "A,B", "--out", str(tmp_path / "o")])
    rows = json.loads((tmp_path / "o" / "rank.json").read_text())["datasets"][0]["models"]
    assert [(r["model"], r["d3"]) for r in rows] == [("A", False), ("B", False)]
