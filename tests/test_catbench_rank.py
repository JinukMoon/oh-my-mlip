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


def test_incomplete_model_is_flagged_and_categories(tmp_path, capsys):
    res = tmp_path / "ds" / "result"
    write_model(res, "Partial", [0.01] * 25)
    write_model(res, "Full", [0.20] * 40)
    cr.main(["--result", str(res), "--out", str(tmp_path / "o")])
    assert "N differs 25 vs 40" in capsys.readouterr().out
    rank = json.loads((tmp_path / "o" / "rank.json").read_text())
    assert [r["complete"] for r in rank["datasets"][0]["models"]] == [False, True]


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
