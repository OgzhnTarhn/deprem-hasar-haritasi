"""Publish a static, test-only data bundle from the single saved few-shot B pass."""

from __future__ import annotations

import json
from collections import defaultdict
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageColor

from hasar.data.io import read_geo_meta, read_tile, tile_paths
from hasar.demo import WGS84, tile_footprint_lonlat
from hasar.eval.bootstrap import turkey_blocks
from hasar.eval.metrics import TOTAL_KEY, confusion_matrix, miou
from hasar.fewshot.split import _list_sha256
from hasar.guard import FewshotAccess, TurkeyLockError
from hasar.results import read_result

PALETTE = {"saglam": "#3B8F6B", "hasarli": "#E9A23B", "yikik": "#B4232F"}
ATTRIBUTION = [
    "Optik görüntü © Maxar Open Data (CC BY-NC 4.0)",
    "SAR © Capella ve Umbra (CC BY 4.0)",
    "BRIGHT (CC BY-SA 4.0)",
]
MATRICES = "turkiye_fewshot_kare_matrisleri.npz"


@cache
def _transform(epsg: int | None):
    if epsg == WGS84:
        return None
    if not epsg:
        raise ValueError("Görüntünün koordinat sistemi eksik.")
    try:
        from pyproj import Transformer
    except ImportError as exc:
        raise RuntimeError("Koordinat dönüşümü için uv sync --group arastirma gerekli.") from exc
    return Transformer.from_crs(epsg, WGS84, always_xy=True).transform


def _mask(path: Path, values: np.ndarray) -> None:
    image = Image.fromarray(values)
    image.putpalette([0, 0, 0] + [n for color in PALETTE.values() for n in ImageColor.getrgb(color)])
    image.save(path, transparency=0, bits=2)


def _images(dest, pre, post, label, pred, entropy):
    dest.mkdir(parents=True)
    optical = Image.fromarray(pre)
    optical.save(dest / "once.webp", quality=80)
    optical.thumbnail((256, 256))
    optical.save(dest / "kucuk.webp", quality=80)
    Image.fromarray(post).save(dest / "sonra.webp", quality=80)
    _mask(dest / "tahmin.png", pred)
    _mask(dest / "etiket.png", label)
    uncertainty = Image.fromarray(entropy)
    uncertainty.thumbnail((512, 512))
    uncertainty.save(dest / "belirsizlik.webp", quality=85)


def _ratio(counts):
    total = int(sum(counts))
    return int(counts[1] + counts[2]) / total if total else None


def _feature(name, city, block, ring, matrix):
    counts = matrix.sum(axis=0)[1:]
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": {
            "ad": name,
            "sehir": city,
            "blok": block,
            "piksel": dict(zip(PALETTE, counts.tolist(), strict=True)),
            "hasar_orani": _ratio(counts),
            "etiket_hasar_orani": _ratio(matrix.sum(axis=1)[1:]),
        },
    }


def _summaries(features, matrices):
    groups = defaultdict(list)
    for feature in features:
        groups[feature["properties"]["sehir"]].append(feature)
    cities = []
    destroyed = {}
    for city, tiles in sorted(groups.items()):
        coords = np.array([p for f in tiles for p in f["geometry"]["coordinates"][0]])
        bounds = [coords.min(axis=0), coords.max(axis=0)]
        matrix = np.sum([matrices[f["properties"]["ad"]] for f in tiles], axis=0)
        destroyed[city] = int(matrix[3].sum())
        cities.append(
            {
                "ad": city,
                "adet": len(tiles),
                "merkez": np.mean(bounds, axis=0).tolist(),
                "sinir": [b.tolist() for b in bounds],
                "miou_pct": miou(matrix) * 100,
            }
        )
    # Groups and tiles are ordered by name, so ties are stable.
    main = max(sorted(destroyed), key=destroyed.get)
    hero = max((f["properties"]["ad"] for f in groups[main]), key=lambda n: matrices[n][3].sum())
    hard = min((c for c in cities if c["adet"] >= 30), key=lambda c: c["miou_pct"], default=None)
    scenes = {
        "sehir": main,
        "kare": hero,
        "zor": hard["ad"] if hard else None,
        "yanlis": max(matrices, key=lambda n: matrices[n][:3, 3].sum()),
        "kacan": max(matrices, key=lambda n: matrices[n][3, :3].sum()),
        "kurallar": {
            "sehir": "Etikette en çok yıkık pikseli olan şehir",
            "kare": "Seçilen şehirde etikette en çok yıkık pikseli olan kare",
            "zor": "En az 30 karesi olan şehirler içinde mIoU değeri en düşük şehir",
            "yanlis": "En fazla yanlış yıkık pikseli",
            "kacan": "En fazla kaçırılan yıkık pikseli",
        },
    }
    return cities, scenes


def _results(root, names):
    folder = root / "fewshot" / "b"
    done = json.loads((folder / "test_done.json").read_text(encoding="utf-8"))
    test = read_result(folder / "test.json")
    digest = _list_sha256(names)
    if (
        done["model"] != "fewshot_b"
        or test.model != done["model"]
        or done["tiles"] != len(names)
        or done["split_sha256"] != digest
        or test.extra["split_sha256"] != digest
        or test.extra["run_id"] != done["run_id"]
        or test.metric_tag != "[FS-EVENT mIoU]"
        or test.split != "fewshot/test"
    ):
        raise ValueError("Sonuçlar kilitli B testiyle eşleşmiyor.")
    score = {**test.values, "metric_tag": test.metric_tag, "kaynak": "results/fewshot/b/test.json"}
    if (folder / "test_bina_f1.json").exists():
        f1 = read_result(folder / "test_bina_f1.json")
        count = f1.extra.get("tiles_with_instances")
        if (
            f1.extra["run_id"] != done["run_id"]
            or f1.extra["split_sha256"] != digest
            or f1.model != test.model
            or f1.split != test.split
            or f1.metric_tag != "[FS-EVENT bina-makro-F1]"
            or type(count) is not int
            or not 0 < count <= len(names)
        ):
            raise ValueError("Bina F1 kaydı farklı bir koşuya ait.")
        score["bina"] = {
            **f1.values,
            "tiles_with_instances": count,
            "metric_tag": f1.metric_tag,
            "kaynak": "results/fewshot/b/test_bina_f1.json",
        }
    comparisons = []
    for stem in ("b_vs_a", "b_vs_zs-ana"):
        relative = f"fewshot/kiyas/{stem}.json"
        record = read_result(root / relative)
        if record.split != "fewshot/test" or record.extra["tiles"] != len(names) or record.model != "fewshot-b":
            raise ValueError(f"Kıyas kaydı B testiyle eşleşmiyor: {relative}")
        comparisons.append(
            {
                **record.values,
                "ad": stem,
                "metric_tag": record.metric_tag,
                "karar": record.extra["verdict"],
                "kaynak": "results/" + relative,
            }
        )
    with np.load(folder / MATRICES, allow_pickle=False) as archive:
        if set(archive.files) - {TOTAL_KEY} != set(names):
            raise ValueError("Kare matrisleri kilitli bölmeyle eşleşmiyor.")
        matrices = {name: archive[name] for name in names}
    return score, comparisons, matrices


def export_data(pred_dir: Path, data: Path, results: Path, out: Path, access: FewshotAccess) -> Path:
    """Create a new directory only when all predictions agree with their saved matrices."""
    if not isinstance(access, FewshotAccess) or access.purpose != "test" or not access.allowed:
        raise TurkeyLockError("Yalnız kilitli test kareleri paketlenebilir.")
    names = sorted(access.allowed)
    if {p.stem for p in pred_dir.glob("*.npz")} != set(names):
        raise ValueError("Tahmin klasöründe eksik veya test dışı kare var. Yalnız fewshot_tahmin/b kullanın.")
    if out.exists():
        raise FileExistsError(f"{out} zaten var. Yeni bir çıktı klasörü seçin.")
    score, comparisons, matrices = _results(results, names)
    blocks = turkey_blocks(results / "arastirma/turkiye_bloklar.json")
    features = []
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        bundle = Path(tmp) / "data"
        for name in names:
            pre, post, label = read_tile(data, name, access)
            with np.load(pred_dir / f"{name}.npz", allow_pickle=False) as saved:
                pred, entropy = saved["pred"], saved["entropy"]
            if any(x.dtype != np.uint8 or x.shape != label.shape for x in (pred, entropy)) or pred.max() > 3:
                raise ValueError(f"Tahmin biçimi geçersiz: {name}")
            # Integrity check only. Published scores always come from saved results.
            if not np.array_equal(confusion_matrix(label, pred), matrices[name]):
                raise ValueError(f"Tahmin B testinin kayıtlı matrisiyle eşleşmiyor: {name}")
            label = np.where(label < 4, label, 0).astype(np.uint8)
            meta = read_geo_meta(tile_paths(data, name).pre)
            ring = tile_footprint_lonlat(meta, _transform(meta.epsg))
            features.append(_feature(name, *blocks[name], ring, matrices[name]))
            _images(bundle / "kare" / name, pre, post, label, pred, entropy)
        cities, scenes = _summaries(features, matrices)
        manifest = {
            "surum": 1,
            "ornek": False,
            "sonuc": score,
            "kiyas": comparisons,
            "sehirler": cities,
            "palet": PALETTE,
            "sahneler": scenes,
            "atif": ATTRIBUTION,
        }
        for file, obj in (
            ("manifest.json", manifest),
            ("tiles.geojson", {"type": "FeatureCollection", "features": features}),
        ):
            (bundle / file).write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        bundle.rename(out)
    return out / "manifest.json"
