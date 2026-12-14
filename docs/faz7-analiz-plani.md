# Faz 7 Analiz Planı (Tekrar Eğitim Yok)

Bu belge, [docs/bulgular.md](bulgular.md#faz-7-analizler-türkiye-önbelleğinden) içinde bekleyen (`⏳`) Faz 7 analizlerini **hiç tekrar eğitim yapmadan (0 eğitim, 0 Colab CU)** tamamlamak için gereken kalan işleri, yerel disk/kod envanterini ve seçilebilir yol haritalarını özetler.

---

## 1. Genel Bakış ve İş Yükü Özeti

Faz 7 kapsamındaki dört kalemin hiçbiri yeni bir model eğitimi gerektirmez; analizler kayıtlı Türkiye tahmin önbellekleri, mevcut ağırlıklar ve dış referans katmanları üzerinden yürür.

| Kalem | Ne Ölçer? | Hazır Kod | Kalan İş | Veri / Ön Koşul | Donanım ve Tahmini Süre | Zorluk |
|---|---|---|---|---|---|---|
| **Ön Hazırlık** | Önbellek, örnekler, CLI bağlantısı | `hasar ornekler`, `guard.require_final_access` | `cli.py` içine `hasar analiz` alt komutu + sentetik test | `data/ornekler/`, Drive'dan `final_cache/` (+ Y3 için `ana/best.pt`), temiz ağaç | CPU · ~20–45 dk | Düşük |
| **Y2** | Bina düzeyi belirsizlik, risk-kapsam (AURC), analist bütçesi | `analysis/uncertainty.py`, `analysis/runner.py` (~%90 hazır) | CLI bağlantısı, çalıştırma, `results/analiz/y2_*.json` kaydı ve yorumlama | `final_cache/ana-708fdc1f5ecb/` + `data/ornekler/` (DPM eklenecekse Y1 sonrası) | Yerel CPU · ~30–60 dk | Küçük |
| **SAR Hata Galerisi** | En kötü kare panelleri ve Capella / Umbra kırılımı | `analysis/gallery.py`, `analysis/runner.py` (~%80 hazır) | Meta veriden sensör eşlemesi taraması (`group_summary`); yoksa şehir/blok kırılımı + layover/gölge/izole hasar yorumu | `final_cache/ana-708fdc1f5ecb/` + `data/bright/` | Yerel CPU · ~1–2 saat | Küçük–Orta |
| **Y3** | Türkiye etiketsiz SAR istatistikleriyle yeniden standartlaştırma (ayrı transdüktif tablo) | `analysis/transductive.py` (~%75 hazır) | 13 olay + Türkiye SAR momentlerini toplayan ve `ana/best.pt` ile tek çıkarım yapan betik + eşleştirilmiş bootstrap kıyası | `data/bright/` + `kosular/ana-708fdc1f5ecb/best.pt` (eğitim yok) | Yerel RTX 4060 (~4 dk çıkarım) · ~1–2 saat | Küçük–Orta |
| **Y1** | BRIGHT, HOT/OSM ve ARIA DPM referans anlaşmazlığı | `analysis/agreement.py` (~%45 hazır) | Dış katman indirme, lisans teyidi, `pyproj`/`rasterio` ile yeniden projeksiyon ve bina/kare hizalama boru hattı (`scripts/analiz/`) | HDX `hotosm_tur_destroyed_buildings`, NASA ARIA DPM 2023 Türkiye 30 m GeoTIFF, `data/ornekler/` | Yerel CPU · ~3–5 saat (+ opsiyonel 1–2 saat manuel 100–200 bina denetimi) | En Büyük |

---

## 2. Yerel Envanter ve Teknik Ön Koşullar

### 2.1 Kodda Hazır Olanlar vs. Eksikler
- **Hazır modüller (`src/hasar/analysis/`):**
  - `uncertainty.py`: `BuildingRecord`, `building_records`, `risk_coverage` (AURC), `analyst_budget` (`belirsizlik`, `hasar-olasiligi`, `dpm`, `rastgele`).
  - `gallery.py`: `panel`, `rank_tiles`, `group_summary`.
  - `transductive.py`: `MomentAccumulator`, `restandardize`, `metric_tag` (`[ZS-EVENT mIoU, transduktif-y3]`).
  - `agreement.py`: `Agreement`, `crs_to_pixel`, `rasterize_polygons_crs`, `sample_points_mask`, `dpm_flags`, `agreement`.
  - `runner.py`: `run_cache_analyses` (`y2_butce.json`, `y2_risk_kapsam.json`, `galeri/index.json` + PNG panellerini üretir).
- **Hazır birim testleri:** `tests/test_analysis_uncertainty.py`, `tests/test_analysis_gallery.py`, `tests/test_analysis_transductive.py`, `tests/test_analysis_agreement.py`, `tests/test_analysis_runner.py`.
- **Kodda eksik olanlar:**
  - `src/hasar/cli.py` içinde `hasar analiz` alt komutu henüz bağlı değil (`runner.py` şu an yalnız Python API'si üzerinden çağrılıyor; [docs/colab.md](colab.md#L148-L153)).
  - `agreement.py` docstring'inde ve `runner.py` içinde adı geçen `scripts/analiz/` klasörü (Y1 dış katman yeniden projeksiyon betiği ve Y3 çıkarım betiği) henüz oluşturulmamış.

### 2.2 Yerel Disk Durumu (14 Aralık 2026 itibarıyla)
- **Yerelde var olanlar:**
  - `data/bright/` (BRIGHT görüntü ve etiketleri açılmış durumda; `data/cache/` içinde zip arşivleri mevcut).
  - `data/fewshot_tahmin/a/` ve `data/fewshot_tahmin/b/` (her birinde 641 adet `.npz`; içinde `uint8` `pred`, `entropy`, `bina` dizileri var).
  - `data/kosular/fewshot_a-aeef6de3acc1/best.pt` ve `data/kosular/fewshot_b-e5384860f7dc/best.pt`.
  - `results/ana/` (`turkiye.json`, `turkiye_bina_f1.json`, `turkiye_kalibrasyon.json`, `turkiye_kare_matrisleri_*.npz`) ve `results/varyant/`.
  - Yerel GPU: **NVIDIA GeForce RTX 4060 Laptop GPU** (`torch 2.14.1+cu126`, CUDA aktif).
- **Yerelde eksik olanlar (eğitim gerekmez):**
  - `data/ornekler/` (1.001 bina örneği JSON dosyaları) — `uv run hasar ornekler --dest data/ornekler --cache data/cache` komutuyla ~2 dakikada indirilebilir.
  - `data/final_cache/ana-708fdc1f5ecb/` (zero-shot `ana` modelinin float16 `clf` ve `clf_tta` tahmin önbelleği) — [notebooks/ana_egitim.ipynb](file:///c:/deprem-hasar-haritasi/notebooks/ana_egitim.ipynb) bu önbelleği Drive'da `MyDrive/deprem-hasar/final_cache/` altına kopyalamıştı.
  - `data/kosular/ana-708fdc1f5ecb/best.pt` (yalnız **Y3** transdüktif yeniden çıkarım için gerekli) — Drive'da `MyDrive/deprem-hasar/kosular/` altında.
  - **Y1 dış katmanları:** HDX `hotosm_tur_destroyed_buildings` ve NASA ARIA DPM 2023 Türkiye (30 m GeoTIFF).
  - **Capella / Umbra sensör eşlemesi:** BRIGHT veya GeoTIFF üst verisinde sensör/uydu alanı bulunup bulunmadığı yerel dosyalardan doğrulanmalı.

### 2.3 Kilit, Guard ve Lisans Kuralları
1. **Guard çağrısı:** [docs/colab.md](colab.md#L152) içindeki örnek `require_turkey_access(".")` çağrısı `HEAD`'in tam `protokol-kilidi` üzerinde olmasını şart koşar. Şu an `HEAD` daha ileride olduğu için `final` sonrası analizlerde [src/hasar/guard.py](file:///c:/deprem-hasar-haritasi/src/hasar/guard.py) içindeki `require_final_access(".")` (`protokol-kilidi` + `varyant-kilidi` atasal kontrolü) kullanılmalıdır.
2. **Temiz çalışma ağacı:** Tüm `guard` fonksiyonları izlenmeyen dosya dahil temiz git çalışma ağacı ister. Bu nedenle analizler çalıştırılmadan önce `output/` klasörü temizlenmeli veya `.gitignore` içine eklenmelidir.
3. **Lisans ve Git kuralı:** `results/analiz/galeri/*.png` görselleri Maxar Open Data (CC BY-NC 4.0) optik görüntüleri içerdiği için git'e girmez; yalnız `results/analiz/*.json`, `galeri/index.json` ve [docs/bulgular.md](bulgular.md) güncellemeleri depoya alınır.
4. **Metrik etiketi disiplini:** Zero-shot `ana` önbelleğinden çıkan sonuçlar `[ZS-EVENT ...]` etiketini taşır; Y3 sonuçları ayrı `[ZS-EVENT mIoU, transduktif-y3]` tablosunda raporlanır. Olası bir few-shot B yan analizi yapılırsa `[FS-EVENT ...]` etiketiyle ayrı tutulur ve karıştırılmaz.

---

## 3. İş Kalemlerinin Ayrıntılı Dökümü

### Adım 0 — Ön Hazırlık (~20–45 dk)
1. `output/` temizliği (silme veya `.gitignore` güncellemesi) ile git çalışma ağacını temizle.
2. `uv run hasar ornekler --dest data/ornekler --cache data/cache` ile 1.001 karelik bina örnek etiketlerini indir.
3. Drive'dan `MyDrive/deprem-hasar/final_cache/` (ve Y3 yapılacaksa `kosular/ana-708fdc1f5ecb/best.pt`) klasörünü `data/` altına indir.
4. İsteğe bağlı ama önerilen: `src/hasar/cli.py` içine `hasar analiz` alt komutunu ve sentetik CLI testini ekle.

### Kalem 1 — Y2: Bina Belirsizliği, Risk-Kapsam (AURC) ve Analist Bütçesi (~30–60 dk, 0 GPU)
- `runner.run_cache_analyses` doğrudan `y2_butce.json` ve `y2_risk_kapsam.json` çıktılarını üretir.
- Sıralamalar: `belirsizlik` (flip-TTA entropisi), `hasar-olasiligi`, `rastgele` (100 tekrar) ve Y1 verisi sağlanırsa `dpm`.
- Çıktılar `results/analiz/` altına yazılır ve bulgular [docs/bulgular.md](bulgular.md) dosyasına işlenir.

### Kalem 2 — SAR Hata Galerisi ve Kırılım (~1–2 saat, 0 GPU)
- `runner.run_cache_analyses` en düşük `building_miou` skorlu `k` kare için 4 sütunlu karşılaştırma panelleri (`galeri/*.png`) ve `galeri/index.json` üretir.
- Ek iş: BRIGHT / GeoTIFF meta verilerinden Capella vs. Umbra eşlemesi taranır; eşleme bulunursa `gallery.group_summary` ile sensör kırılımı çıkarılır, bulunamazsa şehir ve blok kırılımı raporlanır.
- Seçilen hatalı karelerde layover, gölge ve izole hasarlı bina örnekleri görsel olarak incelenip [docs/bulgular.md](bulgular.md) altına yazılır.

### Kalem 3 — Y3: Transdüktif SAR Yeniden Standartlaştırma (~1–2 saat, ~4 dk yerel RTX 4060 çıkarım, 0 eğitim)
- `BrightDataset` / `MomentAccumulator` ile 13 eğitim olayının hedef SAR momentleri (`mean`, `std`) ve Türkiye'nin etiketsiz SAR momentleri toplanır (kural 1'in ikinci istisnası).
- `ana/best.pt` (`ana-708fdc1f5ecb`, config hash ve sıcaklık bilgisiyle) Türkiye kareleri üzerinde `transductive.restandardize` uygulanmış SAR girdisiyle **bir kez** çalıştırılır.
- Sonuçlar `[ZS-EVENT mIoU, transduktif-y3]` etiketiyle ayrı tabloda kaydedilir (`results/analiz/y3_transduktif.json`) ve `ana/turkiye_kare_matrisleri_headline.npz` ile eşleştirilmiş bootstrap kıyası yapılır.

### Kalem 4 — Y1: Referans Anlaşmazlığı (BRIGHT + HOT/OSM + ARIA DPM) (~3–5 saat + opsiyonel manuel denetim, 0 GPU)
- En kapsamlı kalemdir; dış veri ve coğrafi hizalama boru hattı gerektirir:
  1. [docs/veri-lisans.md](veri-lisans.md#4-analiz-katmanları-faz-7) içindeki HDX `hotosm_tur_destroyed_buildings` ve NASA ARIA DPM (2023 Türkiye, 30 m) kaynaklarının URL ve lisans durumlarını doğrula ve indir.
  2. `scripts/analiz/y1_anlasmazlik.py` betiğini yaz: dış katmanları her Türkiye karesinin CRS'ine `pyproj` / `rasterio` ile dönüştür, `agreement.rasterize_polygons_crs` / `dpm_flags` / `agreement` ile bina düzeyi 2×2 tablolarını, Cohen's kappa ve `model_vs_majority` oranlarını hesapla.
  3. İsteğe bağlı olarak Y2 `BuildingRecord` listesine `dpm` değerlerini ekleyerek DPM tabanlı analist bütçesi sıralamasını da üret.
  4. ([docs/fazlar.md](fazlar.md#L152) gereği tam kapsam istenirse) 100–200 anlaşmazlık binasını elle denetleyip raporla.

---

## 4. Seçenekler ve Maliyet Karşılaştırması

| Seçenek | Kapsam | Tahmini Süre | Eğitim / Colab CU | Dış Veri Gereksinimi |
|---|---|---|---|---|
| **Seçenek A — Hızlı Kazanım** | Ön Hazırlık + Y2 + SAR Hata Galerisi + Y3 | ~2–4 saat | 0 eğitim / 0 CU (Y3 yerel GPU ~4 dk) | Yalnız Drive'dan `final_cache` + `ana/best.pt` ve `hasar ornekler` |
| **Seçenek B — Tam Faz 7** | Seçenek A + Y1 (HOT/OSM & ARIA DPM + `dpm` tabanı) | ~6–9 saat (+ 1–2 saat opsiyonel manuel denetim) | 0 eğitim / 0 CU | Seçenek A + HDX HOT/OSM + NASA ARIA DPM |
| **Seçenek C — Drive'sız Yerel Yan Analiz** | Yerelde hazır olan `data/fewshot_tahmin/b/` ile belirsizlik/AURC + hata galerisi | ~1–2 saat | 0 eğitim / 0 CU | Dış Drive gerekmez; yalnız `hasar ornekler` (sınırlama: `p_damage` ve flip-TTA yok, `[FS-EVENT ...]` ayrı başlık) |

---

## 5. Başlamadan Önce Netleştirilecek Sorular

1. **Google Drive'da `MyDrive/deprem-hasar/final_cache/` (ve `kosular/ana-708fdc1f5ecb/best.pt`) dosyaları hâlâ duruyor mu** ve bunları yerel `data/` altına indirebilir miyiz?
2. **Hangi kapsamla ilerleyelim:** **Seçenek A** (Y2 + Galeri + Y3), **Seçenek B** (Tam Faz 7, Y1 dahil) yoksa **Seçenek C** (Drive'sız yalnız yerel `fewshot_tahmin/b` analizi)?
