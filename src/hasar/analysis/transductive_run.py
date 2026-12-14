"""Phase 7 Y3. Only the separate transductive record may use unlabeled Turkey SAR moments."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from hasar.analysis.transductive import MomentAccumulator, Moments, metric_tag, restandardize
from hasar.config import Config, config_hash, load_config, run_id
from hasar.data.events import load_standard_lists, make_zero_shot_split
from hasar.data.io import read_sar, read_tile
from hasar.data.normalize import normalize_optical, sar_to_input
from hasar.eval.bootstrap import block_bootstrap, turkey_blocks
from hasar.eval.compare import compare_models, compare_record
from hasar.eval.metrics import ConfusionAccumulator, summary
from hasar.guard import TurkeyAccess, TurkeyLockError
from hasar.results import ResultRecord, read_result, write_result


def _moments(root: Path, names: tuple[str, ...], access: TurkeyAccess | None) -> Moments:
    acc = MomentAccumulator()
    for name in names:
        post = read_sar(root, name, access)
        acc.add(post, post != 0)
    return acc.result()


def _predictor(cfg: Config, runs: Path, device: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    # Keep CPU reporting and synthetic tests independent of the optional torch installation.
    import torch

    from hasar.eval.final_run import _load_model
    from hasar.eval.predict import predict

    model = _load_model(cfg, runs, device)

    def infer(pre: np.ndarray, post: np.ndarray) -> np.ndarray:
        optical = torch.from_numpy(pre).unsqueeze(0).to(device)
        sar = torch.from_numpy(post).unsqueeze(0).to(device)
        clf, _ = predict(model, optical, sar, tta=False)
        return clf[0].argmax(dim=0).cpu().numpy()

    return infer


def _previous_pass(
    folder: Path, model: str, checkpoint: Path, source: Moments, target: Moments
) -> tuple[ConfusionAccumulator, str]:
    """Import the local single pass, checking its provenance before recomputing the statistics."""
    meta = json.loads((folder / "y3_transduktif.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256()
    with checkpoint.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if meta["model"] != model or meta["metric_tag"] != metric_tag() or meta["sha256"] != digest.hexdigest():
        raise ValueError("Y3 kaydı ile ana model uyuşmuyor.")
    for key, moments in (("train", target), ("test", source)):
        old = meta["moments"][key]
        if old["count"] != moments.count or not np.allclose(
            [old["mean"], old["std"]], [moments.mean, moments.std], rtol=1e-10, atol=1e-10
        ):
            raise ValueError("Y3 SAR momentleri uyuşmuyor.")
    acc = ConfusionAccumulator()
    with (folder / "y3-matrices.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            name, values = json.loads(line)
            cm = np.asarray(values)
            if name in acc.per_tile or cm.shape != (4, 4) or cm.dtype.kind != "i" or (cm < 0).any():
                raise ValueError(f"Geçersiz Y3 matrisi: {name}")
            acc.per_tile[name] = cm
            acc.total += cm
    if len(acc.per_tile) != meta["tiles"] or not np.isclose(
        summary(acc.total)["miou"], meta["transductive"]["miou"], rtol=0, atol=1e-12
    ):
        raise ValueError("Y3 matrisleri kayıtlı sonuçla uyuşmuyor.")
    return acc, meta["commit"]


def run_transductive_y3(
    config: Path | str,
    data_root: Path | str,
    runs: Path | str,
    final_dir: Path | str,
    out_dir: Path | str,
    blocks: Path | str,
    *,
    access: TurkeyAccess,
    device: str = "cuda",
    previous: Path | None = None,
) -> dict[str, Path]:
    """Evaluate the locked split once, or validate a previous pass without loading a model."""
    final, out, root = Path(final_dir), Path(out_dir), Path(data_root)
    if not (final / "turkiye.json").is_file() or access is None:
        raise TurkeyLockError("Y3 için başlık kaydı ve Türkiye erişimi gerekli.")
    paths = {
        "matrices": out / "y3_transduktif_kare_matrisleri.npz",
        "result": out / "y3_transduktif.json",
        "comparison": out / "y3_vs_ana.json",
    }
    if any(path.exists() for path in paths.values()):
        raise TurkeyLockError("Y3 çıktısı zaten mevcut. Tekrar çıkarım yapılmadı.")
    headline = read_result(final / "turkiye.json")
    cfg = load_config(config)
    if cfg.experiment != "ana" or config_hash(cfg) != headline.config_hash or headline.metric_tag != "[ZS-EVENT mIoU]":
        raise TurkeyLockError("Ana model yapılandırması veya başlık kaydı uyuşmuyor.")
    split = make_zero_shot_split(*load_standard_lists())
    reference = ConfusionAccumulator.load_npz(final / "turkiye_kare_matrisleri_headline.npz")
    groups = turkey_blocks(blocks)
    if set(reference.per_tile) != set(split.test) or set(groups) != set(split.test):
        raise ValueError("Başlık matrisleri, Türkiye bölmesi ve bloklar aynı kareleri kapsamalı.")
    target = _moments(root, split.train, None)
    source = _moments(root, split.test, access)
    if previous is None:
        infer = _predictor(cfg, Path(runs), device)
        acc = ConfusionAccumulator()
        for name in split.test:
            pre, post, label = read_tile(root, name, access)
            sar = sar_to_input(restandardize(post, source, target), mode="official")
            acc.add(label, infer(normalize_optical(pre), sar), name)
        inference_commit = access.commit
    else:
        acc, inference_commit = _previous_pass(
            previous, run_id(cfg), Path(runs) / run_id(cfg) / "best.pt", source, target
        )
    if set(acc.per_tile) != set(reference.per_tile) or any(
        not np.array_equal(cm.sum(axis=1), reference.per_tile[name].sum(axis=1)) for name, cm in acc.per_tile.items()
    ):
        raise ValueError("Y3 kareleri veya etiket sayıları ana sonuçla uyuşmuyor.")

    sampling = {"n": 10_000, "seed": 0}
    ci = block_bootstrap(acc.per_tile, groups, **sampling)
    paired = compare_models(reference.per_tile, acc.per_tile, groups, **sampling)
    values = {f"{k}_pct": v * 100 for k, v in summary(acc.total).items() if k.startswith("iou_") or k == "miou"}
    values.update(ci_low_pct=ci.low * 100, ci_high_pct=ci.high * 100)
    record = ResultRecord(
        metric_tag=metric_tag(),
        values=values,
        model=headline.model,
        split=headline.split,
        commit=access.commit,
        config_hash=headline.config_hash,
        seed=ci.seed,
        extra={
            "tiles": len(split.test),
            "train_tiles": len(split.train),
            "n_boot": ci.n,
            "source": asdict(source),
            "target": asdict(target),
            "inference_commit": inference_commit,
            "headline_commit": headline.commit,
            "access": asdict(access),
        },
    )
    comparison = compare_record(paired, "ana", "Y3", access.commit, headline.config_hash, seed=ci.seed)
    comparison = replace(comparison, metric_tag="[ZS-EVENT mIoU, transduktif-y3-eslestirilmis-fark]")
    out.mkdir(parents=True, exist_ok=True)
    acc.save_npz(paths["matrices"])
    write_result(paths["comparison"], comparison)
    write_result(paths["result"], record)
    return paths
