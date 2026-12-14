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

**Onay noktası** — Kullanıcı açıkça isteyene kadar commit veya push yok. Sonraki commit'ler atomik, Türkçe ve imzasız olacak. İzlenmeyen `docs/faz7-analiz-plani.md` dahil çalışma ağacının durumu onay sırasında ayrıca kontrol edilecek.

## Aşama 2 — Yalnız onay ve temiz commit sonrasında

- [ ] `uv run hasar ornekler --dest data/ornekler --cache data/cache` ile örnekleri indir. Kilitli kare listesiyle karşılaştır.
- [ ] Tüm Türkiye SAR başlıklarını ve piksel ölçeklerini tara. Güvenilir sensör eşlemesi yoksa şehir kümelerini kullan ve sınırlamayı yaz.
- [ ] Önbellek ile örnek listesinin kesişimini say. Yerel envanterde 607 önbellek ve 542 eşleşen kare var. Tam Y2 için kilitli 1.001 kare gerekir. Eksik kapsamı açıkça alt küme olarak göster. Tahminleri yeniden üretme.
- [ ] `hasar analiz` ile 12 panelli galeri, kırılım, bina düzeyinde risk-kapsam, AURC ve analist bütçesi üret. Piksel ön incelemesini bina sonucu yerine kullanma.
- [ ] Önceki yerel Y3 tek geçişinin matrislerini, model özetini, bölmeyi ve momentleri doğrula. Uyuşmazlıkta dur. Doğrulanmış matrislerle yeniden çıkarım yapmadan Y3 kayıtlarını üret.
- [ ] Her iki komutta da `require_final_access` çalışır. İlk komutun çıktısını `data/` altında geçici bir dizinde tut. İkinci kontrol geçtikten sonra doğrulanmış dosyaları mevcut sonuçları ezmeden `results/analiz/` altına aktar.
- [ ] README'yi JSON'lardan üret. Bulgularda kapsamı, olumsuz sonuçları ve Y1'in durumunu belirt. Durum belgesinde Faz 9 Svelte/MapLibre B haritasını doğrula. Kısmi Y2'yi tam olarak işaretleme.
- [ ] `uv run pytest -q`, `uv run ruff check .`, `uv run hasar readme --check`, `git status` ve sahnelenen dosyaları kontrol et.

### Aşama 2 komutları

Bu komutlar yalnız onay sonrası uygulanır. Her komuttan önce hedef dizinin boş olduğunu ve Git ağacının temiz olduğunu doğrula. Sensörler güvenilir biçimde belirlenirse ilk analiz komutuna `--groups data/faz7-sensorler.json` ekle. Eşleme, uzantısız kare adını sensör adına bağlayan bir JSON nesnesidir.

```powershell
uv run hasar ornekler --dest data/ornekler --cache data/cache
uv run hasar analiz --cache data/final_cache/ana-708fdc1f5ecb --data data/bright --instances data/ornekler --final-dir results/ana --out data/faz7-y2-cikti --blocks results/arastirma/turkiye_bloklar.json --gallery-k 12
uv run hasar analiz-y3 --config configs/ana.yaml --data data/bright --runs data/kosular --final-dir results/ana --out results/analiz --blocks results/arastirma/turkiye_bloklar.json --device cuda --previous data/faz7-analiz
```

`--previous` bu çalışma alanındaki önceki tek geçişi kullanır. Ağırlığın SHA-256 değeri, koşu, etiket, momentler, matris kapsamı, sınıf toplamları ve kayıtlı mIoU doğrulanır. Bu seçenek olmadan komut yeni bir Y3 geçişi yapar. Yerel koşuda seçenek kaldırılmamalıdır.

Y2 çıktılarını aktardıktan sonra `uv run hasar readme` ve `uv run hasar readme --check` çalıştır. Kontrol ölçütleri şunlardır.

- `galeri/kirilim.json` gruplarının toplamı, `y2_butce.json` içindeki kullanılan kare sayısıyla eşleşir.
- `y3_transduktif_kare_matrisleri.npz` başlık matrisleriyle aynı kareleri içerir. `y3_transduktif.json` ve `y3_vs_ana.json` kayıtları yalnız analiz tablosunda yer alır.
- Kalıcı sonuç ve belgeler yalnız doğrulanmış JSON kayıtlarına dayanır. Kısmi Y2 ve galeri kapsamı açıkça yazılır.
