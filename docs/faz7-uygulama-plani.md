# Faz 7 · Seçenek A uygulama planı

Kapsam Y2, SAR hata galerisi ve ayrı Y3 deneyidir. Y1 kapsam dışıdır. Eğitim, yeni başlık değerlendirmesi ve eşik ayarı yapılmaz. `CLAUDE.md`, [protokol](protokol.md), [bulgular](bulgular.md) ve [analiz planı](faz7-analiz-plani.md) temel alınır.

## Aşama 1 — Kod ve sentetik doğrulama

- [x] Çıktıları ve lisanslı galeri PNG'lerini Git dışında tut.
- [x] Mevcut önbellek sözleşmesini koru. Gruplar verildiğinde şehir veya sensör kırılımını üret.
- [x] Y3 için yalnız SAR okuyan moment hesabını, tek geçişli çıkarımı, matris kaydını ve eşleştirilmiş kıyası uygula.
- [x] İki komutu temiz ağaç ve etiket denetimine bağla. Analiz kayıtlarını README'de ayrı göster.
- [x] Sentetik testleri, tam test takımını ve Ruff denetimini çalıştır. Gerçek analiz çalıştırmadan dur.

### Aşama 1 doğrulama kaydı

| Denetim | Sonuç |
|---|---|
| `uv run pytest -q` | Geçti. Mevcut bağımlılık ve zamanlayıcı uyarıları sürüyor. |
| `uv run ruff check .` | Geçti. |
| `uv run hasar readme --check` | Geçti. Analiz bloğu gerçek kayıtlar oluşana kadar boş. |
| `git diff --check` ve `git check-ignore` | Geçti. Veri, çıktı ve galeri PNG yolları dışarıda. Sahnelenen dosya yok. |
| `uv run ruff format --check` | Değişen dokuz Python dosyası geçti. Depo genelinde önceden var olan altı biçim farkına dokunulmadı. |

Ek biçim farkları `src/hasar/train/loop.py` ile `tests/` altındaki `test_cli.py`, `test_dataset.py`, `test_guard_fewshot.py`, `test_train_fewshot.py` ve `test_train_run_preflight.py` dosyalarında. Bu aşamada gerçek veri analizi, eğitim, commit veya push yapılmadı.

**Onay noktası** — Kullanıcı Aşama 1'in kaydedilmesini ve gönderilmesini onayladı. [Analiz planı](faz7-analiz-plani.md) ve uygulama planı aynı belge commit'ine alındı.

## Aşama 2 — Mevcut kapsamda tamamlandı

- [x] `uv run hasar ornekler --dest data/ornekler --cache data/cache` ile örnekleri indir. Kilitli kare listesiyle karşılaştır.
- [x] Tüm Türkiye SAR başlıklarını ve piksel ölçeklerini tara. Güvenilir sensör eşlemesi yoksa şehir kümelerini kullan ve sınırlamayı yaz.
- [x] Önbellek ile örnek listesinin kesişimini say. Yerel envanterde 607 önbellek ve 542 eşleşen kare var. Tam Y2 için kilitli 1.001 kare gerekir. Eksik kapsamı açıkça alt küme olarak göster. Tahminleri yeniden üretme.
- [x] `hasar analiz` ile 12 panelli galeri, kırılım, bina düzeyinde risk-kapsam, AURC ve analist bütçesi üret. Piksel ön incelemesini bina sonucu yerine kullanma.
- [x] Önceki yerel Y3 tek geçişinin matrislerini, model özetini, bölmeyi ve momentleri doğrula. Uyuşmazlıkta dur. Doğrulanmış matrislerle yeniden çıkarım yapmadan Y3 kayıtlarını üret.
- [x] Her iki komutta da `require_final_access` çalışır. İlk komutun çıktısını `data/` altında geçici bir dizinde tut. İkinci kontrol geçtikten sonra doğrulanmış dosyaları mevcut sonuçları ezmeden `results/analiz/` altına aktar.
- [x] README'yi JSON'lardan üret. Bulgularda kapsamı, olumsuz sonuçları ve Y1'in durumunu belirt. Durum belgesinde Faz 9 Svelte/MapLibre B haritasını doğrula. Kısmi Y2'yi tam olarak işaretleme.
- [x] `uv run pytest -q`, `uv run ruff check .`, `uv run hasar readme --check`, `git status` ve sahnelenen dosyaları kontrol et.

### Uygulanan Aşama 2 komutları

Aşama 1 altı imzasız commit ile origin/main dalına gönderildi. İki erişim denetimi de temiz db675a6 üzerinde geçti. Aşağıdaki komutlar işlem kaydıdır. Yeniden çalıştırmak gerekmez.

```powershell
uv run hasar ornekler --dest data/ornekler --cache data/cache
uv run hasar analiz --cache data/final_cache/ana-708fdc1f5ecb --data data/bright --instances data/ornekler --final-dir results/ana --out data/faz7-y2-cikti --blocks results/arastirma/turkiye_bloklar.json --gallery-k 12
uv run hasar analiz-y3 --config configs/ana.yaml --data data/bright --runs data/kosular --final-dir results/ana --out data/faz7-y3-cikti --blocks results/arastirma/turkiye_bloklar.json --device cpu --previous data/faz7-analiz
```

`--previous` bu çalışma alanındaki önceki tek geçişi kullanır. Ağırlığın SHA-256 değeri, koşu, etiket, momentler, matris kapsamı, sınıf toplamları ve kayıtlı mIoU doğrulanır. Bu seçenek olmadan komut yeni bir Y3 geçişi yapar. Yerel koşuda seçenek kaldırılmamalıdır.

Her iki komutun çıktıları doğrulandıktan sonra mevcut dosyalar ezilmeden `results/analiz/` altına kopyalandı. README yeniden üretildi. Aşağıdaki kontroller geçti.

- `galeri/kirilim.json` gruplarının toplamı, `y2_butce.json` içindeki kullanılan kare sayısıyla eşleşir.
- `y3_transduktif_kare_matrisleri.npz` başlık matrisleriyle aynı kareleri içerir. `y3_transduktif.json` ve `y3_vs_ana.json` kayıtları yalnız analiz tablosunda yer alır.
- Kalıcı sonuç ve belgeler yalnız doğrulanmış JSON kayıtlarına dayanır. Kısmi Y2 ve galeri kapsamı açıkça yazılır.


### Aşama 2 doğrulama kaydı

- [Y2](../results/analiz/y2_butce.json) ve [galeri](../results/analiz/galeri/index.json) yalnız 542 ortak kareyi kapsıyor. Kilitli listeyle eşleşen örnek dosyalarının tamamı indirildi. Kısıt, yerel tahmin önbelleğinin kapsamıdır.
- [SAR üst verisi](../results/analiz/galeri/sar_ustveri.json) sensör belirlemeye yetmedi. [Şehir kırılımı](../results/analiz/galeri/kirilim.json) ve [kare gözlemleri](../results/analiz/galeri/gozlemler.json) kaydedildi.
- [Y3](../results/analiz/y3_transduktif.json) matrisleri önceki geçişle kare kare eşleşti. [Eşleştirilmiş fark](../results/analiz/y3_vs_ana.json) kararı eşit. Model yüklenmedi.
- Tam pytest takımı, `ruff check`, README güncellik denetimi ve `git diff --check` geçti. PNG panelleri ve `data/` Git dışında kaldı. Y3'ün kare başına karışıklık matrisleri kıyasın yeniden hesaplanabilmesi için sonuçlara dahil edildi.
