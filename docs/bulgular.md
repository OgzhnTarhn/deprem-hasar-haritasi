# Bulgular

Olumlu ve olumsuz bütün bulgular burada toplanır (kural 6). Belgede elle yazılmış sonuç sayısı yoktur (kural 5):
her bulgu, sayısını taşıyan `results/` dosyasını ve metrik etiketini gösterir. Ana ölçümler kilitli `final` ve
`fewshot-test` adımlarından gelir. Y2 ve galeri yalnız erişilebilen alt kümeyi kapsar.
Y3 ayrı bir transdüktif analizdir. [Model kartı](model-karti.md) kullanım sınırlarını açıklar.

## Faz 3: Yeniden üretim

- ✅ **Hat doğru.** SiamCRNN, UNet ve DamageFormer'ın Türkiye zero-shot checkpoint'leri yayımlanan
  `[ZS-EVENT mIoU]` değerlerine ±0,3 içinde (`results/yeniden-uretim/<model>_test.json`, `extra.within_tolerance`).
  Veri okuma, ön işleme ve olay düzeyi matris yolu resmî değerlendiriciyle aynı.
- ✅ **Olumsuz bulgu, DeepLabV3+.** Zenodo 15349462'deki "zero-shot" DeepLabV3+ checkpoint'i yayımlanan değerin
  çok üstünde çıktı (`results/yeniden-uretim/deeplabv3plus_test.json`). En olası açıklama ağırlığın Türkiye'yi
  görmüş olması; kural 2 gereği topluluk adaylarından ve bütün analizlerden çıkarıldı (protokol §6,
  `docs/durum.md` Faz 3).
- ✅ 13 olay doğrulaması (`results/yeniden-uretim/<model>_val.json`, `[VAL13 mIoU, repro]`): B2 topluluk adayı
  için başlangıç noktası.

## Faz 4: Ön kontrol

- ✅ Yerel GPU'da kapı 1–4, 6, 7, 10, 11 geçti (yedek modelle; `docs/durum.md` Faz 4).
- ✅ **CUDA belirsizliği.** Kesintisiz iki koşu bile parametrelerde ~1e-4, BatchNorm istatistiklerinde birkaç yüzde
  farklı. Devam testi bu yüzden `atol` 1e-3 ve kayıplarda %1 ile ölçülür; BatchNorm yalnız raporlanır
  (protokol §14, sürüm 1.0).
- ⏳ Kapı 5, 8, 9 Colab A100'de.

## Faz 5–6: Ana model

- ✅ **Fine-tune işe yaradı.** Ana model Türkiye'de hazır DamageFormer referansını geçti; eşleştirilmiş farkın %95
  aralığı 0'ı içermiyor (`results/kiyas/ana_vs_referans.json`, `[ZS-EVENT mIoU, eslestirilmis-fark]`). Başlık
  `results/ana/turkiye.json` (`[ZS-EVENT mIoU]`), referans `results/yeniden-uretim/damageformer_test.json`.
- ✅ **Açık problem: hasar sınıfları.** Kazancın neredeyse tamamı sağlam sınıfından geldi; hasarlı ve yıkık IoU
  çok düşük kaldı (`results/ana/turkiye.json` sınıf IoU'ları, bina düzeyi `turkiye_bina_f1.json`). Model
  Türkiye'de hasarı hâlâ neredeyse ayıramıyor. Bu gözlem aşağıdaki ek deneyin gerekçesiydi.
- ✅ **Bağlam.** ChangeMamba'nın yayımlanmış 41,28 `[ZS-EVENT mIoU]` değeri ananın aralığının içinde; eşleştirilmiş
  kıyas yapılamadığı için yalnız bağlamdır.
- ✅ 13 olay doğrulaması `results/ana/val13.json` (`[VAL13 mIoU, ema]`) referansla aynı düzeyde; dağılım içi ölçüm
  Türkiye'deki farkı öngörmedi.
- ✅ Sıcaklık `results/ana/sicaklik.json` (yalnız 13 olay); kalibrasyon `turkiye_kalibrasyon.json`; ikincil
  satırlar `turkiye_<satır>.json` (bina-maskeli, bina-oylama, flip-tta, nodata-yok).

## Faz 7: Analizler (Türkiye önbelleğinden)

### Y2 · Bina belirsizliği ve inceleme bütçesi ✅ Alt küme

[Önbellekteki](../results/analiz/y2_butce.json) 607 karenin 542 tanesi
[kilitli 1.001 karelik listede](../results/arastirma/turkiye_bina_kareleri.json).
Bu kesişimde 61.132 bina değerlendirildi. Galeri de aynı karelerle sınırlıdır. Önbelleğin hangi parçalarının indirildiği kapsamı
belirledi. Sonuçlar tüm Türkiye test kümesine genellenemez.

Flip-TTA olasılıklarının entropisini her bina içinde ortaladık. En az belirsiz binalardan
başlayan [risk-kapsam eğrisinde](../results/analiz/y2_risk_kapsam.json) AURC **0,1595**,
tam kapsamda bina sınıflandırma hatası %21,66 oldu.

Tablo, incelemeye ayrılan binaların sınıfını analistin hatasız düzelttiği varsayımıyla
hesaplanan `[ZS-EVENT bina-makro-F1, analist-butce]` [sonuçlarını](../results/analiz/y2_butce.json) gösterir.

| İncelenen pay | Belirsizlik | Hasar olasılığı | Rastgele |
|---|---:|---:|---:|
| %5 | 35,56 | 37,06 | 35,20 |
| %10 | 41,31 | 43,45 | 39,82 |
| %20 | 50,79 | 55,47 | 48,25 |

Her bütçede hasar olasılığına göre sıralama en yüksek makro F1’i verdi.
Belirsizlik sıralaması da rastgele incelemenin üzerinde kaldı. Bu farklar için güven aralığı hesaplanmadı.

### SAR hata galerisi ✅ Alt küme

[Üst veri taramasında](../results/analiz/galeri/sar_ustveri.json) 1.114 GeoTIFF’in hiçbirinde
Capella veya Umbra adı bulunmadı. 7 farklı piksel ölçeği sensör kimliğini doğrulamıyor.
Bu nedenle [kırılım](../results/analiz/galeri/kirilim.json) en yakın şehir kümesine göre yapıldı.
Puan, şehirdeki karelerin matrislerini topladıktan sonra sağlam, hasarlı ve yıkık sınıflarının
piksel IoU değerlerinin ortalamasıdır.

| Şehir kümesi | Kare | [ZS-EVENT mIoU, bina-siniflari-alt-kume] |
|---|---:|---:|
| Antakya | 66 | 18,98 |
| İslahiye | 65 | 22,95 |
| Osmaniye | 86 | 23,05 |
| Kahramanmaraş | 76 | 23,59 |
| Gaziantep | 82 | 23,99 |
| Adıyaman | 78 | 24,00 |
| Malatya | 89 | 26,73 |

[En düşük puanlı 12 karenin](../results/analiz/galeri/index.json) 7 tanesinde hasarlı veya yıkık
piksel etiketi yok. [Kare gözlemlerine](../results/analiz/galeri/gozlemler.json) göre Kahramanmaraş
510 karesinde SAR piksellerinin %81,61 kadarı sıfır.
Antakya 1053 karesinde ise 489.339 hasarlı veya yıkık pikselin
415.427 tanesi sağlam sınıfına atandı. Bu örnekler, düşük puanın farklı
hata türlerini bir araya getirdiğini gösteriyor. Tek başına görüntüden radar gölgesi veya
geometrik çakışma kaynaklı hata tanısı konamaz. Lisans nedeniyle PNG panelleri yerelde tutulur.

### Y3 · Transdüktif SAR ✅ Tam test kümesi

Türkiye’nin etiketsiz SAR dağılımını yalnız eğitim bölmesindeki SAR ortalaması ve
standart sapmasına eşleyen önceki tek geçişin 1.114 kare matrisi doğrulandı.
Yeni çıkarım yapılmadı. Bu deney başlık sonucuna katılmadı.

| Ölçüm | Puan | %95 güven aralığı |
|---|---:|---:|
| [Ana](../results/ana/turkiye.json) [ZS-EVENT mIoU] | 40,4363 | 39,54 – 41,41 |
| [Y3](../results/analiz/y3_transduktif.json) [ZS-EVENT mIoU, transduktif-y3] | 40,4408 | 39,51 – 41,43 |
| [Y3 − ana](../results/analiz/y3_vs_ana.json) [ZS-EVENT mIoU, transduktif-y3-eslestirilmis-fark] | +0,0044 | -0,0576 – 0,0713 |

Şehir katmanlı 10.000 tekrarlı eşleştirilmiş blok bootstrap aralığı sıfırı
içeriyor. Protokol §9 kararı **eşit**. SAR dağılımını eşlemenin ölçülebilir bir kazanımı görülmedi.

**Y1** isteğe bağlıdır. HOT/OSM ve ARIA DPM karşılaştırması Seçenek A kapsamında yürütülmedi.

## Faz 8: Varyant

- ✅ **Olumsuz sonuç: SAR artırımı başlık metriğini değiştirmedi.** Varyant − ana "eşit"; aralık 0'ı içeriyor
  (`results/kiyas/varyant_vs_ana.json`, protokol §9). Varyant da referansı geçti
  (`results/kiyas/varyant_vs_referans.json`).
- ✅ **Gözlem, bulgu değil.** Varyantta hasarlı ve yıkık sınıflarda küçük artış var (`results/varyant/turkiye.json`,
  `turkiye_bina_f1.json`); bu sınıf farkları için anlamlılık testi yapılmadı.

## Türkiye few-shot sonuçları

**Hasar sınıflarına daha fazla ağırlık veren B, düz kayıpla eğitilen A'yı 1,05 puan geçti**
`[FS-EVENT mIoU]`. En büyük fark yıkık sınıfında görüldü. Hasarlı sınıfındaki artışa rağmen B'nin
bu sınıftaki IoU'su yalnız 3,24 oldu. Model kısmi hasarı ayırt etmekte hâlâ zorlanıyor.

### Aynı karelerde piksel sonuçları

[Kilitli bölmede](../results/fewshot/bolme.json) 303 kare uyarlamaya ayrıldı,
170 kare tampon olarak dışarıda bırakıldı. A, B ve ana modelin kayıtlı matrisleri aynı 641 test
karesinde eşleştirildi. Ana modelin bu alt kümedeki sonucu `[FS-EVENT mIoU, zs-ana]` etiketi taşır.
A ve B'nin `[FS-EVENT mIoU]` puanları arka plan dahil dört sınıfın IoU ortalamasıdır.

| Model ve kaynak | Arka plan IoU | Sağlam IoU | Hasarlı IoU | Yıkık IoU | mIoU | %95 güven aralığı |
|---|---:|---:|---:|---:|---:|---:|
| [Ana model](../results/fewshot/kiyas/zs_ana.json) | 91,41 | 68,05 | 2,83 | 0,29 | 40,65 | 39,54 – 41,77 |
| [A · düz kayıp](../results/fewshot/a/test.json) | 93,68 | 76,56 | 2,23 | 18,05 | 47,63 | 45,18 – 50,56 |
| [B · hasar ağırlıklı kayıp](../results/fewshot/b/test.json) | 93,66 | 76,35 | 3,24 | 21,45 | 48,68 | 46,29 – 50,98 |

### Eşleştirilmiş farklar

Her tekrarda, her şehirden aynı 2 km'lik bloklar iki model için birlikte örneklendi.
10.000 tekrardan elde edilen %95 güven aralıkları farklara aittir. [Protokolün](protokol.md) §9
kuralı, mutlak fark en az bir puansa ve aralık sıfırı dışlıyorsa “farklı” kararı verir.
Farklar yuvarlamadan önce hesaplandı.

| Kıyas ve kaynak | Ölçü | Fark (puan) | %95 güven aralığı | Karar |
|---|---|---:|---:|---|
| [B − A (birincil)](../results/fewshot/kiyas/b_vs_a.json) | mIoU | +1,05 | 0,29 – 1,72 | farklı |
| [A − ana](../results/fewshot/kiyas/a_vs_zs-ana.json) | mIoU | +6,98 | 4,39 – 9,68 | farklı |
| [B − ana](../results/fewshot/kiyas/b_vs_zs-ana.json) | mIoU | +8,03 | 5,21 – 10,20 | farklı |
| [B − A](../results/fewshot/kiyas/b_vs_a_siniflar.json) | Hasarlı IoU | +1,01 | 0,33 – 1,50 | farklı |
| [B − A](../results/fewshot/kiyas/b_vs_a_siniflar.json) | Yıkık IoU | +3,41 | 1,04 – 5,42 | farklı |

B − A kıyasında yalnız sınıflandırma kaybındaki ağırlıklar değişti. Sağlam ve arka plan IoU'su
biraz geriledi. Hasarlı ve yıkık sınıflarındaki artış bu kaybı karşıladı. A − ana farkı Türkiye
uyarlama etiketleri ile ek 4.000 eğitim adımının ortak etkisini içerir. B − ana farkında
sınıf ağırlıkları da değişti. Etiketlerin tek başına katkısı bu deneyden hesaplanamaz.

### Bina düzeyinde sonuçlar

Bina bazında etiket bulunan 577 karede 62.636 bina değerlendirildi.
`[FS-EVENT bina-makro-F1]` üç bina sınıfının F1 ortalamasıdır. Bir binadaki çoğunluk tahmini
arka plan olduğunda o bina kaçırılmış sayıldı.

| Model ve kaynak | Sağlam F1 | Hasarlı F1 | Yıkık F1 | Makro F1 | Kaçırılan bina |
|---|---:|---:|---:|---:|---:|
| [A](../results/fewshot/a/test_bina_f1.json) | 94,26 | 2,49 | 25,45 | 40,73 | 3.983 |
| [B](../results/fewshot/b/test_bina_f1.json) | 94,20 | 4,44 | 32,48 | 43,71 | 3.951 |

B'nin bina düzeyindeki en belirgin kazanımı da yıkık sınıfında. Bina F1 farkları için
eşleştirilmiş güven aralığı hesaplanmadı. Bu satırlar gözlem olarak yorumlanmalı.

### Sonucun kapsamı

Deney, zero-shot ölçümünde hasarlı ve yıkık sınıflarındaki düşük başarı görüldükten sonra tasarlandı.
Uyarlama ile test aynı depremin aynı şehirlerinden geliyor. 0,5 km tampon yakın çevre benzerliğini
azaltsa da tamamen gidermez. Sonuçlar yeni bir depremdeki başarıyı ölçmez. Her kol bir kez eğitildiği
için güven aralıkları farklı eğitim tohumlarından kaynaklanabilecek değişimi kapsamaz.
