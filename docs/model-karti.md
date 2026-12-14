# DamageFormer model kartı

Bu çalışma, afet öncesi optik görüntü ile afet sonrası SAR görüntüsünden piksel düzeyinde bina hasarı
tahmin eder. [ADR-0007](adr/0007-ana-model-hazir-damageformer-fine-tune.md) ile ana mimari olarak
BRIGHT DamageFormer seçildi. [README](../README.md) ölçüm tablolarını, [bulgular](bulgular.md)
ise sınıf sonuçlarını ve karşılaştırmaların sınırlarını içerir.

## Model

| Özellik | Açıklama |
|---|---|
| Mimari | `bright_damageformer`, [BRIGHT model sarmalayıcısı](../src/hasar/models/bright_baselines.py) |
| Başlangıç | Ana model ve SAR varyantı Türkiye'yi görmemiş BRIGHT DamageFormer ağırlığından başladı. A ve B ana modelin son EMA ağırlıklarından başladı. |
| Girdi | Afet öncesi RGB ve üç kanala kopyalanan afet sonrası tek bantlı SAR. İki girdi de ImageNet istatistikleriyle normalize edildi. |
| Çıktı | `loc` bina ve arka planı ayırır. `clf` her pikseli arka plan, sağlam, hasarlı veya yıkık olarak sınıflandırır. |

## Eğitim ve değerlendirme

**Zero-shot.** [Ana model](../configs/ana.yaml) ve [SAR varyantı](../configs/varyant.yaml)
BRIGHT'taki 13 olayın 2.795 eğitim karesini kullandı. Doğrulama aynı olaylardan 337 kareyle yapıldı.
Türkiye'nin 1.114 karesi yalnız testte kullanıldı. Ana model hazır referansı geçti.
SAR artırımı [ana modelle eşit sonuç verdi](../results/kiyas/varyant_vs_ana.json)
`[ZS-EVENT mIoU, eslestirilmis-fark]`. Kazancın çoğu sağlam sınıfından geldi.

**Few-shot.** [A](../configs/fewshot_a.yaml) ve [B](../configs/fewshot_b.yaml) her adımda
örneklerin yarısını Türkiye uyarlama bölgesinden, yarısını önceki olaylardan aldı. A düz kayıp kullandı.
B hasarlı ve yıkık piksellerin sınıflandırma hatalarına daha yüksek ağırlık verdi.
[Kilitli test bölgesinde](bulgular.md#türkiye-few-shot-sonuçları) B'nin `[FS-EVENT mIoU]` puanı daha yüksek çıktı.
En büyük iyileşme yıkık sınıfında görüldü. Hasarlı sınıfındaki başarı iki kolda da düşük kaldı.

Her koşuda AdamW, 2e-5 başlangıç öğrenme oranı, 512 piksel kare kırpma, etkin parti boyutu 8 ve
4.000 adım kullanıldı. Kayıt noktası son adımın EMA ağırlıklarıydı. Her model kendi test bölgesinde
bir kez değerlendirildi. Başlık puanı, `argmax(clf)` tahminlerinin tüm test karelerinde biriktirilen
karışıklık matrisinden hesaplanan dört sınıfın ortalama IoU'sudur. Test zamanı artırımı uygulanmadı.
Güven aralıkları şehir bazında 2 km'lik blokların yeniden örneklenmesiyle hesaplandı.

## Analiz kapsamı ve kullanım

- [Y2](../results/analiz/y2_butce.json) ana modelin önbelleğiyle bina etiketi bulunan karelerin
  kesişiminde uzman incelemesini simüle etti. İncelenen binaların hatasız düzeltildiği varsayımıyla
  hasar olasılığına göre sıralama her bütçede en yüksek bina makro F1 değerini verdi.
  [Kapsam ve varsayımlar](bulgular.md) nedeniyle sahadaki zaman kazancı bilinmiyor.
- [Y3](../results/analiz/y3_vs_ana.json) etiketsiz Türkiye SAR dağılımını kullandı.
  Eşleştirilmiş fark protokole göre eşit çıktı. Transdüktif sonuç ayrı raporlanır.
- [Web haritası](../README.md#b-modelinin-web-haritası) B kolunun kayıtlı test tahminlerini
  incelemek içindir. Haritadaki hasar oranı bina olarak sınıflandırılan piksellerden hesaplanır.
  Bina adedini veya bir yapının güvenliğini göstermez.

## Kullanılmaması gereken yerler

- **Bina bazında kesin karar** (yıkım, tahliye, sigorta ödemesi): piksel mIoU'su sınırlı; hasarlı sınıfı en zayıf
  sınıf olarak bilinir.
- Eğitimde olmayan sensör veya çözünürlükler (BRIGHT SAR'ı Capella ve Umbra, ~0,3–1 m); Sentinel-1 gibi 10 m
  verilerde çalışması beklenmez.
- Referans BRIGHT'ın optik yorumudur. HOT/OSM ve radar tabanlı DPM ile anlaşmazlık analizi
  (Y1) kapsam dışında kaldı. Hata yorumları yalnız BRIGHT etiketleri için geçerlidir.

## Bilinen sınırlar ve riskler

- SAR geometrisi: yüksek binalarda bindirme (layover) ve gölge, hasar izini optik ayak izinden kaydırır
  (`docs/sar-temelleri.md`).
- İlk 13 olayda üç deprem var (Haiti, Fas, Noto). A ve B ayrıca Türkiye depreminden uyarlama kareleri gördü.
  Tampon bölgeye rağmen aynı şehirlerin farklı bölgeleri birbirine benzeyebilir. Bu yüzden uyarlama
  sonuçları yeni bir afete doğrudan genellenemez.
- Sıcaklık kalibrasyonu yalnız zero-shot deneyinde, 13 olay üzerinden yapıldı. Few-shot testinde uygulanmadı.

## Lisans

Kod Apache-2.0 üçüncü taraf kod içerir. Model çıktıları BRIGHT'tan (CC BY-SA 4.0) ve Maxar Open Data'dan
(CC BY-NC 4.0) türediği için bu şartlara tabidir; ayrıntı `docs/veri-lisans.md`.
