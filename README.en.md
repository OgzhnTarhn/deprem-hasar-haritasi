# Earthquake damage mapping

[Türkçe](README.md) · [Download demo and presentation](https://github.com/OgzhnTarhn/deprem-hasar-haritasi/releases/tag/v0.1.0) · [Results](README.md#sonuçlar) · [Model card](docs/model-karti.md) · [How to cite](CITATION.cff)

Can a model trained on earlier disasters distinguish intact, damaged and destroyed buildings after an earthquake it has never seen? This project pairs pre-event optical imagery with post-event synthetic aperture radar (SAR). It evaluates DamageFormer on the February 2023 earthquakes in Türkiye and lets readers inspect the errors on an interactive map.

**[▶ Map demo · 26 seconds](https://github.com/OgzhnTarhn/deprem-hasar-haritasi/raw/refs/heads/main/docs/gorseller/harita-demo.mp4)** · MP4 with Turkish captions · [Still image](docs/gorseller/ornek-giris.png)

<a href="https://github.com/OgzhnTarhn/deprem-hasar-haritasi/raw/refs/heads/main/docs/gorseller/harita-demo.mp4">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/gorseller/ornek-giris.png">
    <img src="docs/gorseller/harita-onizleme.gif" width="100%" alt="Open the full demo. A slider compares pre-event optical imagery with synthetic radar imagery and damage predictions.">
  </picture>
</a>

The video shows how to open a tile, compare predictions with reference labels and inspect the uncertainty layer.

*The demo and screenshots use synthetic buildings. They do not show damage at real addresses.*

## What the experiments show

| Experiment | Evaluation scope | Finding |
|---|---|---|
| [Zero-shot](results/ana/turkiye.json) | Türkiye was held out of training, validation and model selection. | Fine-tuning improved the overall score over the [reference](results/kiyas/ana_vs_referans.json). Most of the gain came from intact buildings. |
| [SAR augmentation](results/kiyas/varyant_vs_ana.json) | Same event, same initial weights, different radar augmentation. | The primary comparison met the protocol’s definition of a tie. |
| [Few-shot adaptation](results/fewshot/kiyas/b_vs_a.json) | Separate adaptation and test regions within Türkiye, with a geographic buffer. | Model B placed more weight on damage errors and outperformed A. The largest class gain was for destroyed buildings. Intermediate damage remained difficult. |

The [generated results](README.md#sonuçlar) use **ZS-EVENT** for the entire held-out event and **FS-EVENT** for the geographic test subset. The two headline scores cannot be compared directly. The [matched baseline](results/fewshot/kiyas/b_vs_zs-ana.json) uses the same subset as B. Its difference includes extra training as well as local labels and class weighting.

The [analyst simulation](results/analiz/y2_butce.json) covers only cached scenes with building labels and assumes perfect corrections. The [transductive analysis](results/analiz/y3_vs_ana.json) uses unlabeled test-event radar statistics and is reported separately.

## Run the interactive demo

Use Node.js 22 and npm in a fresh clone. The sample needs no GPU or private dataset.

```bash
cd web
npm ci
npm run dev
```

Open the local address printed by Vite. Select **Haritayı keşfet** to explore the map. Press `/` to search, then Enter to open a tile. Use **Tahmin ve etiketi karşılaştır** to compare the prediction and reference. The external basemap needs an internet connection.

![Sample map with filters, a tile inspector and a comparison slider](docs/gorseller/ornek-kare.png)

For the real map, follow the [export instructions](README.md#b-modelinin-web-haritası) with the original imagery and saved B predictions. The exporter checks predictions against the stored confusion matrices. Run `npm run dev:real` or `npm run build:real` from `web/`. The browser uses static assets and runs no inference.

## Verify the research code

Run the following commands from the repository root in a fresh uv environment.

```bash
uv sync --locked
uv pip install --torch-backend cpu --extra train -r pyproject.toml
uv run --no-sync pytest -q
uv run --no-sync hasar readme --check
```

These checks use synthetic inputs and recorded results. Keep the [protocol](docs/protokol.md) locks intact. Training and final evaluation are complete.

## Limits and attribution

The map is a research tool. Do not use it for structural safety, evacuation, demolition or insurance decisions. A tile's damage ratio describes pixels classified as buildings. It is not a count of damaged structures.

[Code license](LICENSE) · [Contributing](CONTRIBUTING.md) · [Changes](CHANGELOG.md) · [Data and redistribution notes](docs/veri-lisans.md)

The work uses [BRIGHT](https://github.com/ChenHongruixuan/BRIGHT), including optical and SAR imagery from multiple providers. The real image package is excluded. The demo release includes the video, offline presentation, PDF and SHA-256 checksums. It does not include model weights. The sample basemap credits [OpenFreeMap](https://openfreemap.org/), [OpenMapTiles](https://openmaptiles.org/) and [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
