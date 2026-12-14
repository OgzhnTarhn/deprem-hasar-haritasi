"""Synthetic, CPU-only coverage for Y3 and its previous-pass import."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from hasar.analysis import transductive_run as y3
from hasar.config import Config, config_hash, run_id
from hasar.data.io import tile_paths
from hasar.data.normalize import sar_to_input
from hasar.eval.metrics import ConfusionAccumulator
from hasar.guard import TurkeyAccess, TurkeyLockError
from hasar.results import ResultRecord, read_result, write_result

ACCESS = TurkeyAccess("varyant-kilidi", "abc")
TRAIN = "other_00000001"
TEST = "turkey-earthquake_00000002"
LABEL = np.arange(4, dtype=np.uint8).reshape(2, 2)


@pytest.fixture
def args(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(y3, "load_standard_lists", lambda: ([TRAIN], ["other_00000002"], [TEST]))
    monkeypatch.setattr(y3, "load_config", lambda path: Config())
    monkeypatch.setattr(y3, "turkey_blocks", lambda path: {TEST: ("city", "block")})
    for name, scale in [(TRAIN, 2), (TEST, 1)]:
        paths = tile_paths(tmp_path, name)
        paths.post.parent.mkdir(exist_ok=True)
        tifffile.imwrite(paths.post, LABEL * scale)
    # No training labels, no optical training image and no validation files.
    paths.pre.parent.mkdir()
    paths.target.parent.mkdir()
    tifffile.imwrite(paths.pre, np.zeros((2, 2, 3), dtype=np.uint8), photometric="rgb")
    tifffile.imwrite(paths.target, LABEL)
    ref = ConfusionAccumulator()
    ref.add(LABEL, np.zeros_like(LABEL), TEST)
    ref.save_npz(tmp_path / "turkiye_kare_matrisleri_headline.npz")
    write_result(
        tmp_path / "turkiye.json",
        ResultRecord(
            metric_tag="[ZS-EVENT mIoU]",
            model="ana",
            split="zero_shot/test",
            commit="old",
            config_hash=config_hash(Config()),
            values={"miou_pct": 6.25},
        ),
    )
    return dict(
        config="config",
        data_root=tmp_path,
        runs=tmp_path,
        final_dir=tmp_path,
        out_dir=tmp_path / "out",
        blocks="blocks",
        device="cpu",
        access=ACCESS,
    )


def test_requires_headline_before_io(args):
    (args["final_dir"] / "turkiye.json").unlink()
    with pytest.raises(TurkeyLockError):
        y3.run_transductive_y3(**args)
    assert not args["out_dir"].exists()


def test_one_pass_and_paired_direction(args, monkeypatch):
    calls = []

    def infer(pre, post):
        calls.append(pre.shape)
        np.testing.assert_allclose(post, sar_to_input(LABEL * 2, mode="official"))
        return LABEL

    monkeypatch.setattr(y3, "_predictor", lambda *args: infer)
    paths = y3.run_transductive_y3(**args)
    assert calls == [(3, 2, 2)]
    record = read_result(paths["result"])
    assert record.metric_tag == "[ZS-EVENT mIoU, transduktif-y3]"
    assert record.extra["source"]["count"] == 3
    assert record.extra["source"]["mean"] == 2
    assert record.extra["target"]["mean"] == 4
    assert record.extra["n_boot"] == 10_000
    assert record.values["ci_low_pct"] == pytest.approx(100)
    assert len([k for k in record.values if k.startswith("iou_")]) == 4
    np.testing.assert_array_equal(ConfusionAccumulator.load_npz(paths["matrices"]).per_tile[TEST], np.eye(4))
    diff = read_result(paths["comparison"])
    assert diff.values["diff_pct"] == pytest.approx(93.75)
    assert diff.extra["verdict"] == "farklı"
    with pytest.raises(TurkeyLockError):
        y3.run_transductive_y3(**args)
    assert len(calls) == 1


def test_predictor_loads_once_and_uses_clf_without_tta(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from hasar.eval import final_run, predict

    model = object()
    calls = []
    monkeypatch.setattr(final_run, "_load_model", lambda *args: model)

    def fake_predict(loaded, pre, post, *, tta):
        assert loaded is model and pre.shape == post.shape == (1, 3, 2, 2)
        calls.append(tta)
        clf = torch.zeros(1, 4, 2, 2)
        clf[:, 3] = 1
        return clf, None

    monkeypatch.setattr(predict, "predict", fake_predict)
    infer = y3._predictor(Config(), tmp_path, "cpu")
    image = np.zeros((3, 2, 2), dtype=np.float32)
    np.testing.assert_array_equal(infer(image, image), np.full((2, 2), 3))
    assert calls == [False]


def test_incomplete_blocks_stop_before_prediction(args, monkeypatch):
    monkeypatch.setattr(y3, "turkey_blocks", lambda _: {})
    with pytest.raises(ValueError, match="bloklar"):
        y3.run_transductive_y3(**args)


def test_previous_pass_validates_checkpoint_and_skips_model(args, monkeypatch):
    monkeypatch.setattr(y3, "_predictor", lambda *a: pytest.fail("model loaded"))
    folder = args["runs"]
    model = run_id(Config())
    checkpoint = folder / model / "best.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"weights")
    (folder / "y3-matrices.jsonl").write_text(json.dumps([TEST, np.eye(4, dtype=int).tolist()]))
    meta = dict(
        model=model,
        metric_tag=y3.metric_tag(),
        sha256=hashlib.sha256(b"weights").hexdigest(),
        moments={k: dict(mean=2 * s, std=np.std([1, 2, 3]) * s, count=3) for k, s in [("train", 2), ("test", 1)]},
        tiles=1,
        transductive={"miou": y3.summary(np.eye(4))["miou"]},
        commit="previous",
    )
    (folder / "y3_transduktif.json").write_text(json.dumps(meta))
    paths = y3.run_transductive_y3(**args, previous=folder)
    assert read_result(paths["result"]).extra["inference_commit"] == "previous"
    checkpoint.write_bytes(b"different")
    args["out_dir"] = folder / "other"
    with pytest.raises(ValueError, match="model"):
        y3.run_transductive_y3(**args, previous=folder)
