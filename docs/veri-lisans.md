# Veri ve Lisans Tablosu

[Depo lisansı](../LICENSE) kodu kapsar. Aşağıdaki envanter, kullanılan kaynakları ve
ilk planda değerlendirilen seçenekleri ayırır. Kaynakların dağıtım koşulları ayrıca incelenmelidir.

## 1. Eğitim ve test verisi

| Kaynak | İçerik | Lisans | Kullanım | Durum |
|---|---|---|---|---|
| [BRIGHT veri kartı](https://huggingface.co/datasets/Kullervo/BRIGHT) | 14 olay, 4.246 çift, optik + SAR + etiket | Veri kartı: CC BY-SA 4.0 | Eğitim (13 olay), test (Türkiye) | ✅ Kart okundu (araştırma raporu) |
| BRIGHT SAR alt kaynağı | Capella Open Data, Umbra Open Data | CC BY 4.0 (Umbra'da değiştirilmiş CC BY 4.0) | BRIGHT içinde | Doğrulanacak (Faz 2): torchgeo eklentisi bu atfı veriyor |
| BRIGHT optik alt kaynağı | Çoğunlukla Maxar Open Data | CC BY-NC 4.0 (Maxar) | BRIGHT içinde | Doğrulanacak (Faz 2): BRIGHT kartındaki CC BY-SA ile Maxar'ın NC şartı arasındaki ilişki not edilecek |
| Ukrayna, Myanmar, Meksika optiği | HF zip'inde var; [BRIGHT README'si](https://github.com/ChenHongruixuan/BRIGHT) bu olayların optiğinin dağıtılamadığını yazıyor | Belirsiz | Eğitim | HF kopyası eğitimde kullanıldı. Kaynak görüntüler paylaşılmıyor. |
| BRIGHT bölme listeleri | `bda_benchmark/dataset/splitname/standard_ML/*.txt` | Apache-2.0 (depo) | Bölme (ADR-0001) | [Sabit kaynak kaydı](../third_party/bright/SOURCE.md) |

## 2. Model ağırlıkları

| Kaynak | İçerik | Lisans | Kullanım | Durum |
|---|---|---|---|---|
| Zenodo 14037769 (güncel sürüm 15479555) | ImageNet `vssm_tiny_0230_ckpt_epoch_262.pth`, md5 `d64653bba8f6e5c0d6f4ac6275e1be61` | CC BY 4.0 | ChangeMamba ön kontrolü | ✅ Faz 4'te API'den doğrulandı (7 Kasım 2026); eski kayıt adresi 404 verir, indirme 15479555'ten |
| Zenodo 14037769 / 15479555 | `ckpt_ChangeMamba_bright_standard_ML_split.pth` | CC BY 4.0 | **Kullanılmaz** (Türkiye'yi gördü, ADR-0003); `hasar.models.weights` bu adı reddeder | – |
| [Zenodo 15349462](https://zenodo.org/records/15349462) | Türkiye zero-shot checkpoint'leri: UNet, SiamCRNN, SiamAttnUNet, DeepLabV3+, DamageFormer | CC BY 4.0 | Yeniden üretim ve DamageFormer başlangıcı. DeepLabV3+ kıyas dışında | ✅ |
| Swin-T ImageNet ağırlıkları | DamageFormer yedeği için | timm / Microsoft (MIT) | Yalnız yedeğe geçilirse | Doğrulanacak (Faz 4) |
| MaRS, DINOv3 | SAR ve optik temel modeller | Belirsiz / kullanım kısıtlı | **Kullanılmaz** (ADR-0003) | – |

## 3. Kod

| Kaynak | Lisans | Kullanım |
|---|---|---|
| BRIGHT deposu (`ChenHongruixuan/BRIGHT`) | Apache-2.0 | DamageFormer, bölme mantığı, metrik formülü; `third_party/bright/` |
| ChangeMamba deposu (`ChenHongruixuan/ChangeMamba`) | Apache-2.0 | ChangeMamba-MMBDA, `selective_scan` çekirdeği; `third_party/changemamba/` |

Üçüncü taraf kod alındığı commit'le, lisans dosyasıyla ve `PATCHES.md` değişiklik listesiyle saklanır (ADR-0006).

## 4. Aday analiz katmanları (Seçenek A sonuçlarında kullanılmadı)

| Kaynak | İçerik | Lisans | Kullanım | Durum |
|---|---|---|---|---|
| HOT/OSM yıkık binalar (HDX `hotosm_tur_destroyed_buildings`) | Gönüllülerin hava görüntüsünden işaretlediği yıkık binalar | ODbL (OpenStreetMap) | Y1 ikinci referans | Doğrulanacak (Faz 7) |
| ARIA DPM, Türkiye 2023 | Sentinel-1 koheransından hasar vekil haritası, 30 m | NASA verisi; "modified Copernicus Sentinel data" atfı | Y1 üçüncü referans, Y2 tabanı | Doğrulanacak (Faz 7) |
| USGS ShakeMap, 6 Şubat 2023 | Yer ivmesi (PGA) ızgarası | ABD kamu malı | N3, A2 (KN1'de seçilirse) | Doğrulanacak |
| Sentinel-1 SLC / HyP3 koheransı | 14 olay için öncesi ve sonrası | Copernicus açık veri; atıf gerekli | A1 (KN1'de seçilirse) | Fizibilite Faz 2 |

## 5. Demo (Faz 9)

| Kaynak | Lisans | Not |
|---|---|---|
| BRIGHT Türkiye kareleri | §1 | Demo yalnız bunlarla kesin yapılabilir |
| Maxar Open Data, `Kahramanmaras-turkey-earthquake-23` | CC BY-NC 4.0 | BRIGHT dışı bölgeler (DM2) için yalnız öncesi optik; ticari olmayan kullanım |
| Capella / Umbra açık verisinde Türkiye | – | 6 Kasım 2026 taramasında bulunamadı |

## 6. Depo ve dağıtım sınırları

- [Proje](../LICENSE), [BRIGHT kodu](../third_party/bright/LICENSE) ve
  [ChangeMamba kodu](../third_party/changemamba/LICENSE) için lisans metinleri depoda tutulur.
- README ekranlarında [sentetik örnekler](../web/fixtures/generate.mjs) kullanılır.
  Alt harita [OpenFreeMap](https://openfreemap.org/), [OpenMapTiles](https://openmaptiles.org/)
  ve [OpenStreetMap katkıcılarına](https://www.openstreetmap.org/copyright) atıf içerir.
- Gerçek görüntü paketi, galeri PNG'leri ve ağırlıklar Git dışında kalır. BRIGHT veri kartındaki
  CC BY-SA 4.0 kaydı, alt kaynakların koşullarını tek başına açıklamaz. Özellikle Maxar'ın
  ticari olmayan kullanım şartı ile Capella ve Umbra atıfları dağıtım öncesi teyit edilmelidir.
- [v0.1.0 tanıtım paketinde](surum.md) görüntü veri seti ve model ağırlıkları bulunmaz.
  Hongruixuan Chen ve diğerlerinin [BRIGHT başlangıç ağırlığı](https://doi.org/10.5281/zenodo.15349462)
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) kaydıyla sunuluyor. Hazırlanan model arşivlerinde
  kaynak ve yapılan değişiklikler belirtilir. Bu arşivlerin dağıtımı ayrı bir karardır.
