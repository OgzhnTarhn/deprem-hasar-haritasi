# Faz Planı

Bu planın süreleri ve maliyetleri ilk tahminlerdir. Gerçekleşen adımlar [durum kaydında](durum.md),
deney koşulları [protokolde](protokol.md) yer alır. Tamamlanmış eğitim adımları tarihsel kayıttır.

## Genel bakış

| Faz | Ad | Hafta | CU | Tür | Kilit / karar |
|---|---|---|---|---|---|
| 0 | Belgeler ve protokol taslağı | 1 | 0 | Belge | |
| 1 | Depo iskeleti | 1–2 | 0 | Kod | |
| 2 | Veri katmanı | 2–3 | 0 | Kod + araştırma | |
| 3 | Metrik ve yeniden üretim | 3–4 | 5–8 | Kod + Colab | |
| 4 | Model, eğitim motoru, ön kontrol | 4–5 | 10–15 | Kod + Colab | `protokol-kilidi` |
| 5 | Kontrol fine-tune | 5–6 | ≤ 15 hedef; ölçülmedi | Colab | İki kilitten sonra |
| 6 | Türkiye değerlendirmesi ve kıyas | 6–7 | Ölçülmedi | Colab + yerel | KN1 eğitim öncesinde kapandı |
| 7 | Analizler | 7–10 | 2–5 | Kod (CPU ağırlıklı) | KN2 |
| 8 | SAR varyantı fine-tune | Ana sonrası aynı akış | ≤ 15 hedef; ölçülmedi | Colab | KN3 |
| 9 | Demo ve ürünleştirme | 14–16 | < 2 | Kod + belge | |
| Ek | Türkiye few-shot A/B | Zero-shot sonrası | Ölçülmedi | Kod + Colab | `fewshot-kilidi` |

Faz 5, 6 ve 8 bitti (22 Kasım 2026); sonuçlar [durum.md](durum.md) ve `results/` altında.
İki fine-tune ve ön kontroller için aylık 100 CU içinde kalma hedefi var. Koşu başına ≤ 15 CU
ölçülmedi; kapı 8 eğitim projeksiyonunu ölçer. Ön kontrol bu projeksiyonun dışındadır.

## Yenilik paketi ve fikir havuzu

Rakip projeler model skoruna odaklanıyor. Bu projenin yeniliği, tek doğru yapılmış eğitimin üstüne kurulan
değerlendirme işleri. Planlı olanlar:

| # | Yenilik | Soru | Ek tam eğitim | Faz |
|---|---|---|---|---|
| Y1 | **Referans anlaşmazlığı haritası** | Aynı binalarda BRIGHT optik yorum etiketi, HOT/OSM yıkık bina katmanı ve öğrenmesiz radar haritası (ARIA DPM) ne kadar anlaşıyor; model kime göre "yanlış"? HOT/OSM de optik yoruma dayandığı için çerçeve "iki optik yorum + bir radar sinyali". | 0 | 7 |
| Y2 | **Analist bütçeli önceliklendirme** | Uzman binaların yalnız %5, %10 veya %20'sini kontrol edebiliyorsa model hangilerini göstermeli? Taban: rastgele sıra ve DPM sırası. | 0 | 7 |
| Y3 | **Etiketsiz SAR uyarlaması** | Türkiye'nin yalnız SAR istatistikleriyle giriş yeniden standartlaştırılırsa ne değişir? Ayrı transdüktif tablo; yenilik iddiası taşımaz. | 0 | 7 |
| Y4 | **Tek fikirli varyant** | A4 SAR radyometrik dayanıklılığı KN1’de, 21 Kasım 2026’da seçildi. Diğer fikirler: [fikir-havuzu.md](fikir-havuzu.md). | 1 | 6, 8 |

KN1 sonucu (21 Kasım 2026): A4 seçildi; dayanak yalnız 13 olayın SAR ölçeği ve hazır DamageFormer
doğrulaması. Topluluk 1.3 kapsamı dışında. Varyantın ana modelin Türkiye sonucundan önce kilitlenmesi sürer.
Karar: [ADR-0007](adr/0007-ana-model-hazir-damageformer-fine-tune.md). Diğer adaylar fikir havuzunda saklanır.

---

## Faz 0: Belgeler ve protokol taslağı (Hafta 1, belge)

Kod yazılırken sessizce karara dönüşecek belirsizlikleri önceden yazıya geçirmek.

- `docs/adr/` ve şablon; geriye dönük ADR'ler: zero-shot bölme, ChangeMamba ana ve DamageFormer yedek, SAR
  normalizasyonu, başlık metriği yolu, DINOv3/MaRS ve `standard_ML` checkpoint dışlaması, modüler kod yapısı.
- `docs/protokol.md` taslağı (önceden kayıt). İçinde olacaklar:
  - Başlık mIoU'nun tam hesabı: karışıklık matrisi olay boyunca mı biriktiriliyor, arka plan ortalamaya giriyor
    mu, değerlendirmede nodata nasıl işleniyor, tam kare mi kayan pencere mi. BRIGHT değerlendirici kodu okunarak
    yazılır.
  - Pikselden binaya geçiş kuralı (Faz 2 araştırmasıyla kesinleşir).
  - Bootstrap: mekânsal blok veya şehir birimi, eşleştirilmiş fark, yeniden örnek sayısı, aralık türü.
  - Tek "eşit" kuralı (ör. eşleştirilmiş farkın %95 aralığı 0'ı içeriyorsa veya fark 1,0 puanın altındaysa).
  - İkincil satırlar ve ayar kaynakları.
- Veri ve lisans tablosu (`docs/veri-lisans.md`): BRIGHT, Zenodo, HOT/OSM, ARIA DPM, Maxar Open Data; Ukrayna,
  Myanmar ve Meksika optiğinin kaynak notu.
- Risk kaydı (`docs/riskler.md`): Colab imajı değişir, HF kopyası kalkar, Zenodo checkpoint'i yeni kodla yüklenmez,
  ChangeMamba ONNX'e çıkmaz, dış katman taşınır; her biri için tetik ve yedek.
- SAR temelleri notu (`docs/sar-temelleri.md`): çift sekme, layover, gölge, benek, Capella/Umbra farkı.

**Çıkış:** Belgeler var; protokol taslağında yalnız Faz 2–3'te ölçülecek maddeler "açık" olarak işaretli.

## Faz 1: Depo iskeleti (Hafta 1–2)

Hedef düzen ve ilkeler: [rapor, Bölüm 2](../reports/Eksik%20belgeler,%20modüler%20yapı%20ve%20yenilik%20değerlendirmesi.md).

- `pyproject.toml` (uv; torch sabitlenmez), `src/hasar/` alt paketleri (`data`, `models`, `train`, `eval`,
  `analysis`, `preflight`), `configs/ana.yaml`, `tests/`, `notebooks/`, `results/`, `third_party/`.
- `config.py` (dataclass şeması, config hash), `results.py` (sonuç JSON şeması, `metric_tag` zorunlu, atomik yazma),
  `guard.py` (Türkiye karelerine tek erişim yolu; `protokol-kilidi` etiketi ve temiz çalışma ağacı denetimi).
- `models/base.py` model sözleşmesi ve `models/registry.py`.
- `ruff`, `pytest`, `nbstripout`, GitHub Actions (CPU, veri yok).

**Çıkış:** CI yeşil; `uv run pytest` ve `uv run ruff check .` temiz; guard, şema ve config hash testleri geçer.

## Faz 2: Veri katmanı (Hafta 2–3)

- Hugging Face'ten indirme ve `.done` işaretli açma.
- Olay adı ayrıştırma (`CLAUDE.md` tuzakları), zero-shot bölme üreticisi: Türkiye eğitim ve doğrulamada bulunursa hata.
- Nodata maskesi; SAR ortalama ve standart sapması yalnız eğitim kümesinden.
- Optik, SAR ve etikete aynı kırpma, flip, rot90; `seed + step` ile sonsuz örnekleyici.
- Sentetik GeoTIFF'lerle testler.
- **Araştırma ve sayım (Türkiye etiketine bakmadan, yalnız meta veri):**
  - BRIGHT'ın bina örnek etiketleri var mı; yoksa bağlı bileşenle bitişik binaların birleşme oranı (13 olayda).
  - Türkiye karelerinin şehir ve mekânsal blok dağılımı (bootstrap birimi için; yalnız koordinatlar).
  - BRIGHT SAR uint8 değerlerinin ölçeği: doğrusal genlik mi, dB mi (A3 için).
  - **A1 fizibilitesi:** 14 olayın kaçı için uygun Sentinel-1 öncesi/sonrası çift var (2–3 gün).

**Çıkış:** Testler geçer; kare sayıları ve sınıf dağılımı `results/veri/bolme.json`'da; araştırma sonuçları protokol
taslağına ve `fikir-havuzu.md`'ye işlendi.

## Faz 3: Metrik ve yeniden üretim (Hafta 3–4, ilk Colab, ~5–8 CU)

- Resmî değerlendiriciyle aynı olay düzeyi mIoU, sınıf başına IoU, bina düzeyi makro F1; blok ve eşleştirilmiş
  bootstrap.
- Zenodo 15349462'deki hazır zero-shot checkpoint'lerin çıkarımı: Türkiye için SiamCRNN, UNet, DamageFormer;
  denetim için bir başka deprem. Aynı checkpoint'lerin 13 olaydaki doğrulama çıktıları da kaydedilir (B2 topluluk
  adayı için).
- Metriğin uç durum testleri (kusursuz 1,0; hep arka plan = arka plan piksel oranı / 4, doğrulama kümesinin etiket dağılımından).

**Çıkış:** Türkiye'de 38,32 / 37,82 / 37,20 `[ZS-EVENT mIoU]` ±0,3 içinde (eğitim yok, sonuç belirlenimci olmalı).
Tutmazsa sonraki faza geçilmez.

## Faz 4: Model, eğitim motoru ve ön kontrol (Hafta 4–5, ~10–15 CU)

- Güncel model hazır DamageFormer zero-shot; md5 yükleme denetimi var, özel çekirdek gerekmiyor.
- **ONNX denemesi** (10 dakika): ChangeMamba dışa aktarılabiliyor mu? Sonuç risk kaydına ve Faz 9 planına.
- Eğitim döngüsü: AdamW, warmup ve kosinüs, bf16, EMA, gradyan kırpma, atomik kayıt, tam durumla devam, JSONL log.
- Doğrulama yalnız 13 olayda; eğitim kodunda Türkiye'yi değerlendirmenin yolu yok.
- SAR `official` biçimde kalır. A4 yalnız varyantın eğitiminde uygulanır; değerlendirmede yoktur.
- 7 hücreli ince notebook (`tasarim.md` Bölüm 8) ve 11 ön kontrol kapısı.
- `docs/protokol.md` son hâli.

**Çıkış:** İki yapılandırma ve protokol 1.3 kullanıcı tarafından aynı commit’te iki etiketle kilitlenir.
Defterde her koşunun bütün ön kontrol kapıları geçmeden o koşunun eğitimi başlamaz.

## Faz 5: Kontrol fine-tune

- `configs/ana.yaml`: hazır DamageFormer zero-shot başlangıcı, 4.000 adım; SAR artırımı yok.
- Kullanıcı protokol 1.3'ü içeren commit'e `protokol-kilidi`ni taşır; aynı commit'e `varyant-kilidi` koyar.
- Tek “Run All” önce ana için ön kontrol → fine-tune → `sicaklik` → `final`, sonra varyant için aynı sırayı izler.
  Defter `origin/main` kullanır; dal değişiklikleri oraya alınmış olmalı.
- Kopmada `last.pt` ile devam eder; `DONE` varsa eğitim atlanır. `best.pt` son adımın EMA'sıdır.

**Çıkış:** Ana `DONE`, doğrulama kaydı ve kilitliyse tek `final`. ≤ 15 CU hedefi ölçülmedi; kapı 8 ölçer.

## Faz 6: Türkiye değerlendirmesi ve kıyas

KN1 eğitimden önce kapandı: A4 seçildi (21 Kasım 2026). İki tasarım da ana modelin Türkiye sonucundan önce kilitli.
Her koşu `sicaklik` için yalnız 13 olayın doğrulamasını kullanır; ardından Türkiye'de bir kez `final` çalışır.
`turkiye.json` varsa tekrar çalışmaz; yarım iş önbellekten devam eder.

**Çıkış:** `results/ana/turkiye.json`, varyant sonrası `results/varyant/turkiye.json`.
Birincil kıyas `hasar kiyas` ile varyant − ana; ikincil kıyaslar hazır DamageFormer referansına karşı.
Eşleştirilmiş blok bootstrap ve protokol §9 “eşit” kuralı kullanılır. ChangeMamba 41,28 `[ZS-EVENT mIoU]` yalnız bağlamdır.

## Faz 7 — Analizler

[Seçenek A](faz7-uygulama-plani.md) tamamlandı. Y2 ve SAR hata galerisi, bina etiketleriyle eşleşen
ana önbellek karelerini kullanıyor. Sensör bilgisi doğrulanamadığı için kırılım şehir bazında.
Y3 için önceki transdüktif geçişin matrisleri kullanıldı. [Bulgular](bulgular.md) ayrı raporlandı.
Y1 ve ek eğitim kapsam dışı.

## Faz 8: SAR varyantı fine-tune

- Aynı defter ana sonrası `configs/varyant.yaml` için ön kontrol → fine-tune → `sicaklik` → `final` çalıştırır.
- Ortak başlangıç ve reçete korunur; tek fark eğitimde SAR radyometrik artırımıdır (A4).
- 4.000 adım; kayıt noktası son adımın EMA'sı. ≤ 15 CU hedefi ölçülmedi; kapı 8 ölçer.
- Topluluk 1.3 kapsamı dışında. **KN3:** README ve demoya girecek bulgular.

**Çıkış:** İki fine-tune ve referans birlikte raporlanır. Fark protokolün “eşit” kuralına göre yazılır;
Türkiye sonucuna göre model veya ayar seçilmez.

## Faz 9 — Yerel web haritası

[Çalıştırma kılavuzu](../README.md#b-modelinin-web-haritası) iki yolu açıklar.
Verisiz kurulumda temsili görüntüler üretilir. Gerçek veri modunda few-shot B test tahminleri
kayıtlı matrislerle karşılaştırılarak dışa aktarılır. Svelte ve MapLibre statik paketi okur.
Tarayıcıda model çalışmaz. [Arayüz kontrolleri](ui-yol-haritasi.md) yerel sürüm içindir.

Model kartı ve [dışa aktarım denemesi](durum.md#ürünleştirme-ve-sınırlar) hazır.
[Sürüm rehberi](surum.md) model paketlerinin kapsamını açıklar. Canlı yayın ve eğitilmiş modelin bina başına gecikme ölçümü açık konulardır.

## Ek deney: Türkiye few-shot A/B (protokol 1.4 §15)

Zero-shot sonuçları kesinleştikten sonra eklendi ([ADR-0008](adr/0008-turkiye-few-shot-ek-deneyi.md),
[tasarım](superpowers/specs/2026-11-23-turkiye-few-shot-design.md)). Soru: Türkiye etiketlerinin küçük bir kısmı ve
hasar sınıflarına kayıp ağırlığı, hasarlı ve yıkık sınıflarındaki açığı kapatır mı?

- **Bölme:** `hasar fewshot-bolme` yalnız koordinattan `results/fewshot/bolme.json`'u üretir. Her şehirden 2 km
  bloklarla karelerin ~%20'si uyarlamaya, 0,5 km tampon atılır, kalanı test olur.
- **Kilit:** `fewshot-kilidi` protokolü, iki yapılandırmayı ve bölmeyi dondurur. Eğitim yalnız uyarlama, değerlendirme
  yalnız test karelerini okur (`FewshotAccess`).
- **Kollar:** İkisi de ana koşunun `best.pt`'sinden (sha256 kilitli), 4.000 adım, lr 2e-5, son adımın EMA'sı; her
  adımda yarı Türkiye uyarlama, yarı 13 olay (`MixedStepSampler`). Tek fark: A düz kayıp, B hasar ağırlıklı kayıp.
- **Değerlendirme:** `hasar fewshot-test` iki kol da bitince her model için bir kez; `hasar fewshot-kiyas` B − A
  (birincil), A ve B − zero-shot ana, sınıf bazlı B − A. Metrik etiketi `[FS-EVENT mIoU]`.

**13 Aralık 2026'da tamamlandı.** `results/fewshot/{a,b}/test.json` ve `results/fewshot/kiyas/` kayıtlarından
[README tablosu](../README.md) ve [sınıf ve bina kıyasları](bulgular.md#türkiye-few-shot-sonuçları) üretildi.
