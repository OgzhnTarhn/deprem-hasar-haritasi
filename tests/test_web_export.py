"""Exercise packaging on small synthetic EPSG 4326 tiles, without model imports."""

import json

import numpy as np
import pytest
from PIL import Image

from hasar.eval.metrics import confusion_matrix, miou
from hasar.fewshot.split import _list_sha256
from hasar.guard import FewshotAccess, TurkeyLockError
from hasar.results import ResultRecord, write_result
from hasar.web_export import MATRICES, export_data
from test_demo import NAMES, make_tile, write_tile


def prepare(tmp_path):
    results = tmp_path / "results"
    folder = results / "fewshot/b"
    pred = tmp_path / "pred"
    pred.mkdir()
    matrices = {}
    for i, name in enumerate(NAMES):
        write_tile(tmp_path, name, i)
        label = make_tile(i)[2]
        prediction = label.copy()
        prediction[:4] = i
        matrices[name] = confusion_matrix(label, prediction)
        np.savez(pred / f"{name}.npz", pred=prediction, entropy=prediction)
    extra = {"run_id": "fewshot_b-demo", "split_sha256": _list_sha256(NAMES), "tiles": len(NAMES)}
    info = {"split": "fewshot/test", "config_hash": "demo", "commit": "abc"}
    write_result(
        folder / "test.json", ResultRecord("[FS-EVENT mIoU]", {"miou_pct": 42.88}, "fewshot_b", extra=extra, **info)
    )
    (folder / "test_done.json").write_text(json.dumps(dict(extra, model="fewshot_b")))
    record = ResultRecord(
        "[FS-EVENT mIoU, eslestirilmis-fark]",
        {"diff_pct": 0.1},
        "fewshot-b",
        extra={"tiles": len(NAMES), "verdict": "equal"},
        **info,
    )
    for suffix in ("a", "zs-ana"):
        write_result(results / f"fewshot/kiyas/b_vs_{suffix}.json", record)
    np.savez(folder / MATRICES, **matrices)
    (results / "arastirma").mkdir()
    (results / "arastirma/turkiye_bloklar.json").write_text(
        json.dumps(
            {
                "tile_centers": [{"name": n, "lat": 38, "lon": 37} for n in NAMES],
                "clusters": [{"nearest_place": "Test", "center_lat": 38, "center_lon": 37}],
            }
        )
    )
    return pred, tmp_path, results, tmp_path / "out", FewshotAccess("fewshot-kilidi", "abc", "test", frozenset(NAMES))


def test_static_package(tmp_path):
    args = prepare(tmp_path)
    folder = args[2] / "fewshot/b"
    f1 = json.loads((folder / "test.json").read_text())
    f1["metric_tag"] = "[FS-EVENT bina-makro-F1]"
    f1["values"] = {"macro_f1_pct": 51.0}
    f1["extra"]["tiles_with_instances"] = 1
    (folder / "test_bina_f1.json").write_text(json.dumps(f1))
    output = export_data(*args)
    manifest = json.loads(output.read_text(encoding="utf-8"))
    assert manifest["sonuc"]["bina"]["tiles_with_instances"] == 1
    assert manifest["sonuc"]["miou_pct"] == 42.88
    assert manifest["kiyas"][1]["diff_pct"] == 0.1
    with np.load(args[2] / "fewshot/b" / MATRICES) as matrices:
        total = sum(matrices[n] for n in NAMES)
    assert manifest["sehirler"][0]["miou_pct"] == pytest.approx(100 * miou(total))
    assert manifest["sahneler"]["zor"] is None
    assert manifest["ornek"] is False
    with Image.open(output.parent / "kare" / NAMES[0] / "tahmin.png") as mask:
        assert mask.mode == "P" and mask.convert("RGBA").getpixel((0, 0))[3] == 0
    with pytest.raises(FileExistsError):
        export_data(*args)


@pytest.mark.parametrize("failure", ["extra", "missing", "wrong", "adapt"])
def test_no_partial_export(tmp_path, failure):
    pred, data, results, out, access = prepare(tmp_path)
    if failure == "extra":
        (pred / "adapt.npz").touch()
    elif failure == "missing":
        (pred / f"{NAMES[0]}.npz").unlink()
    elif failure == "wrong":
        (pred / f"{NAMES[1]}.npz").write_bytes((pred / f"{NAMES[0]}.npz").read_bytes())
    else:
        access = FewshotAccess("fewshot-kilidi", "abc", "adapt", frozenset(NAMES))
    with pytest.raises((ValueError, TurkeyLockError)):
        export_data(pred, data, results, out, access)
    assert not out.exists()
