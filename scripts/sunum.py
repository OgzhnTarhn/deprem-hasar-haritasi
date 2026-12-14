"""Build a portable interactive briefing from recorded results. No model or network access."""

import base64
import json
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parents[1]


def read(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def number(value: float) -> str:
    return f"{value:.2f}".replace(".", ",")


def difference(name: str, tag: str) -> str:
    record = read(name)
    if record["metric_tag"] != tag:
        raise ValueError(name)
    v = record["values"]
    sign = "+" if v["diff_pct"] > 0 else ""
    return f"{sign}{number(v['diff_pct'])} puan · %95 aralık [{number(v['low_pct'])}, {number(v['high_pct'])}]"


def encoded(file: Path) -> str:
    return base64.b64encode(file.read_bytes()).decode("ascii")


def build() -> Path:
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    movie = ROOT / "docs/gorseller/harita-demo.mp4"
    poster = encoded(ROOT / "docs/gorseller/ornek-giris.png")
    video = ""
    if movie.is_file():
        video = f'<video controls playsinline poster="data:image/png;base64,{poster}" '
        video += f'src="data:video/mp4;base64,{encoded(movie)}"></video>'
    zero = read("ana/turkiye.json")
    if zero["metric_tag"] != "[ZS-EVENT mIoU]":
        raise ValueError(zero["metric_tag"])
    split = read("fewshot/bolme.json")
    rows = []
    for arm in ("a", "b"):
        record = read(f"fewshot/{arm}/test.json")
        if record["metric_tag"] != "[FS-EVENT mIoU]" or record["extra"]["split_sha256"] != split["sha256"]["test"]:
            raise ValueError(arm)
        rows.append(record["values"])
    body = []
    for key, label in [
        ("iou_background_pct", "Arka plan"),
        ("iou_intact_pct", "Sağlam"),
        ("iou_damaged_pct", "Hasarlı"),
        ("iou_destroyed_pct", "Yıkık"),
        ("miou_pct", "mIoU"),
    ]:
        cells = "".join(f'<td><span style="--value:{r[key]:.3f}%">{number(r[key])}</span></td>' for r in rows)
        body.append(f'<tr><th scope="row">{label}</th>{cells}</tr>')
    html = Template((ROOT / "scripts/sunum.html").read_text(encoding="utf-8")).substitute(
        zero=number(zero["values"]["miou_pct"]),
        baseline=difference("kiyas/ana_vs_referans.json", "[ZS-EVENT mIoU, eslestirilmis-fark]"),
        delta=difference("fewshot/kiyas/b_vs_a.json", "[FS-EVENT mIoU, eslestirilmis-fark]"),
        count=len(split["test"]),
        body="".join(body),
        poster=poster,
        video=video,
    )
    file = output / "sunum.html"
    file.write_text(html, encoding="utf-8")
    return file


if __name__ == "__main__":
    print(build())
