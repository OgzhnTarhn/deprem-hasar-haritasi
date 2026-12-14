# Deprem Hasar Haritası

Deprem öncesi optik görüntü ile deprem sonrası radarı (SAR) birlikte kullanan DamageFormer,
bina hasarını piksel düzeyinde tahmin ediyor. Etkileşimli haritada tahminleri referans etiketlerle
karşılaştırabilir, yanlış alarmları ve kaçırılan yıkımları inceleyebilirsiniz.

[Sürümü indir](https://github.com/OgzhnTarhn/deprem-hasar-haritasi/releases/tag/v0.1.0) · [Paket rehberi](docs/surum.md) · [Yerelde çalıştır](#hızlı-başlangıç) · [Sonuçlar](#sonuçlar) · [Model kartı](docs/model-karti.md) ·
[Mimari](docs/proje-haritasi.md#bugünkü-veri-akışı) · [English](README.en.md) · [Katkı](CONTRIBUTING.md) · [Atıf](CITATION.cff) · [Değişiklikler](CHANGELOG.md)

**[▶ Harita demosu · 26 saniye](https://github.com/OgzhnTarhn/deprem-hasar-haritasi/raw/refs/heads/main/docs/gorseller/harita-demo.mp4)** · Türkçe altyazılı MP4 · [Sabit görsel](docs/gorseller/ornek-giris.png)

<a href="https://github.com/OgzhnTarhn/deprem-hasar-haritasi/raw/refs/heads/main/docs/gorseller/harita-demo.mp4">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/gorseller/ornek-giris.png">
    <img src="docs/gorseller/harita-onizleme.gif" width="100%" alt="Tam demoyu aç. Sürgüyle deprem öncesi optik görüntü ve deprem sonrası radar üzerindeki tahminler karşılaştırılıyor.">
  </picture>
</a>

Video, bir karede tahmin ve referans etiketinin nasıl karşılaştırıldığını ve belirsizlik katmanının nasıl açıldığını gösterir.

*Demo ve ekran görüntülerindeki binalar temsilidir. Gerçek hasar durumunu göstermez.*

| Araştırma sorusu | Verinin kullanımı | Sonuç |
|---|---|---|
| Model yeni bir afete genelleniyor mu? | Zero-shot deneyinde Türkiye eğitim ve model seçimi dışında tutuldu. | [Ana ve varyant](#sonuçlar) |
| Aynı afetin başka bölgelerinden etiket alırsak ne değişir? | Few-shot A ve B ayrı uyarlama ve test bölgeleri kullandı. Gerçek veri haritası B'yi gösterir. | [Türkiye'ye uyarlama](#türkiyeye-uyarlama) |
| İnceleme sırası ve radar ölçeği sonucu nasıl etkiliyor? | Y2 bir alt kümeyi, Y3 etiketsiz SAR istatistiklerini kullanır. | [Analizler](docs/bulgular.md#faz-7-analizler-türkiye-önbelleğinden) |

> **Kullanım sınırı** · Bu bir araştırma aracıdır. Tahminler bina güvenliği, tahliye, yıkım veya sigorta kararları için kullanılamaz.

## Kısaca sonuç

- **Fine-tune işe yaradı.** Hazır DamageFormer'ı kısa, kontrollü bir fine-tune'la güncelledik; model Türkiye'yi hiç
  görmeden referansı geçti ve eşleştirilmiş farkın %95 aralığı 0'ı içermiyor (aşağıdaki tabloda
  `kiyas/ana_vs_referans.json` satırı).
- **SAR dayanıklılığı fikri başlık metriğini değiştirmedi.** SAR artırımlı varyant ana modelle "eşit" çıktı
  (`kiyas/varyant_vs_ana.json`). Olumsuz sonucu da olduğu gibi yazıyoruz.
- **Türkiye'ye uyarlama en çok yıkık sınıfında işe yaradı.** Zero-shot deneyinde kazancın çoğu sağlam
  binalardan gelmişti. [Ek deneyde](docs/bulgular.md#türkiye-few-shot-sonuçları) hasar hatalarına daha yüksek
  ağırlık veren B, düz kayıpla eğitilen A'yı geçti. Hasarlı sınıfı iki modelde de zayıf kaldı.

## Deney tasarımı

- **Sızıntısız test.** Türkiye'ye erişim kodda kilitli: veri katmanı bir erişim belirteci olmadan Türkiye karesi
  okumaz, belirteç yalnız git etiketli (`protokol-kilidi`, `varyant-kilidi`) temiz bir commit'te verilir. Her model
  Türkiye'de bir kez değerlendirildi; Türkiye sonucuna göre ne ayar ne kayıt noktası seçildi.
- **Önceden kayıtlı protokol.** Metrik yolu, kıyaslar ve "eşit" kuralı eğitimden önce
  [docs/protokol.md](docs/protokol.md)'de yazıldı ve kilitlendi.
- **Önce yeniden üretim.** Hazır BRIGHT checkpoint'lerinin yayımlanan değerlerini kendi değerlendirme hattımızla
  tolerans içinde tutturduk; hat doğru olmadan model eğitilmedi. Bu sırada "zero-shot" diye yayımlanan DeepLabV3+
  ağırlığının Türkiye'yi görmüş olabileceğini saptadık ve ağırlığı kıyas dışında bıraktık.
- **Kontrollü deney.** Ana ve varyant aynı checkpoint'ten, aynı tohum ve örnek sırasıyla eğitildi; tek fark SAR
  artırımı. Fark bu yüzden fikrin kendisine aittir.
- **Dürüst istatistik.** Bütün farklar şehir bloklarına göre eşleştirilmiş bootstrap ile, %95 aralıklarıyla verilir;
  her sayının yanında metrik türü yazar ve README'deki her sayı `results/` dosyasından üretilir.
- **Ön kontroller.** On bir ön kontrol kapısı (bellek, hız, maliyet projeksiyonu, devam testi) Colab
  eğitiminden önce çalışır; defter kopmalara dayanıklıdır, yarıda kalan iş kaldığı yerden sürer.
- **Mühendislik düzeni.** Mantık `src/hasar/` paketinde, defter ince; yapılandırma hash'i koşu kimliğinin parçası;
  veri gerektirmeyen kısa testler CI'da CPU'da koşar.

Ayrıntılar: tasarım [docs/tasarim.md](docs/tasarim.md) · görsel genel bakış [docs/proje-haritasi.md](docs/proje-haritasi.md) ·
bulgular [docs/bulgular.md](docs/bulgular.md) · ders kitabı [docs/dersler.md](docs/dersler.md) ·
güncel durum [docs/durum.md](docs/durum.md) · Colab'da çalıştırma [docs/colab.md](docs/colab.md)

## Sonuçlar

Her sayı `results/**/*.json` dosyasından `hasar readme` ile üretilir ve yanında metrik türünü taşır. Tabloyu okumak için:

- `ana/turkiye.json` ve `varyant/turkiye.json`: iki fine-tune'un Türkiye başlık sonucu `[ZS-EVENT mIoU]`, %95 aralıklı.
  Aynı klasörlerdeki `turkiye_<satır>.json` dosyaları önceden ilan edilmiş ikincil satırlardır.
- `kiyas/*.json`: eşleştirilmiş farklar. Birincil kıyas varyant − ana; ana − referans ve varyant − referans ikincildir.
  Fark protokol §9'daki "eşit" kuralıyla yorumlanır.
- `yeniden-uretim/*.json` (`repro`): hazır BRIGHT checkpoint'leri; bu projenin modeli değildir. DeepLabV3+ satırı
  **olumsuz bulgudur**: Türkiye'yi görmüş sayıldı ([docs/bulgular.md](docs/bulgular.md)).
- `[VAL13 mIoU]` satırları 13 olayın doğrulamasıdır; Türkiye başarısını ölçmez.

<!-- sonuclar:basla -->
Bu tablo `hasar readme` ile results/ dosyalarından üretildi; elle düzenlemeyin.

| Model | Bölme | Metrik | Değer | Kaynak |
| --- | --- | --- | --- | --- |
| bright_damageformer | zero_shot/test | [ZS-EVENT mIoU] | 40,44 [39,54; 41,41] | `ana/turkiye.json` |
| bright_damageformer | zero_shot/test | [ZS-EVENT mIoU] | 40,35 [39,43; 41,35] | `varyant/turkiye.json` |
| bright_damageformer | zero_shot/val | [VAL13 mIoU, sicaklik] | 74,55 | `ana/sicaklik.json` |
| bright_damageformer | zero_shot/test | [ZS-EVENT mIoU, bina-maskeli] | 40,48 [39,59; 41,43] | `ana/turkiye_bina-maskeli.json` |
| bright_damageformer | zero_shot/test | [ZS-EVENT mIoU, bina-oylama] | 40,67 [39,71; 41,71] | `ana/turkiye_bina-oylama.json` |
| bright_damageformer | zero_shot/test | [ZS-EVENT bina-makro-F1] | 30,76 | `ana/turkiye_bina_f1.json` |
| bright_damageformer | zero_shot/test | [ZS-EVENT mIoU, flip-tta] | 40,76 [39,81; 41,81] | `ana/turkiye_flip-tta.json` |
| bright_damageformer | zero_shot/test | [ZS-EVENT mIoU, kalibrasyon] | 40,44 | `ana/turkiye_kalibrasyon.json` |
| bright_damageformer | zero_shot/test | [ZS-EVENT mIoU, nodata-yok] | 40,16 [39,25; 41,14] | `ana/turkiye_nodata-yok.json` |
| BrightBaseline | zero_shot/val | [VAL13 mIoU, ema] | 74,55 | `ana/val13.json` |
| ana − referans | zero_shot/test | [ZS-EVENT mIoU, eslestirilmis-fark] | 3,24 [2,27; 4,20] | `kiyas/ana_vs_referans.json` |
| varyant − ana | zero_shot/test | [ZS-EVENT mIoU, eslestirilmis-fark] | -0,09 [-0,19; 0,04] | `kiyas/varyant_vs_ana.json` |
| varyant − referans | zero_shot/test | [ZS-EVENT mIoU, eslestirilmis-fark] | 3,15 [2,15; 4,17] | `kiyas/varyant_vs_referans.json` |
| bright_damageformer | zero_shot/val | [VAL13 mIoU, sicaklik] | 74,45 | `varyant/sicaklik.json` |
| bright_damageformer | zero_shot/test | [ZS-EVENT mIoU, bina-maskeli] | 40,47 [39,57; 41,45] | `varyant/turkiye_bina-maskeli.json` |
| bright_damageformer | zero_shot/test | [ZS-EVENT mIoU, bina-oylama] | 40,68 [39,68; 41,84] | `varyant/turkiye_bina-oylama.json` |
| bright_damageformer | zero_shot/test | [ZS-EVENT bina-makro-F1] | 30,88 | `varyant/turkiye_bina_f1.json` |
| bright_damageformer | zero_shot/test | [ZS-EVENT mIoU, flip-tta] | 40,69 [39,73; 41,78] | `varyant/turkiye_flip-tta.json` |
| bright_damageformer | zero_shot/test | [ZS-EVENT mIoU, kalibrasyon] | 40,35 | `varyant/turkiye_kalibrasyon.json` |
| bright_damageformer | zero_shot/test | [ZS-EVENT mIoU, nodata-yok] | 40,07 [39,14; 41,08] | `varyant/turkiye_nodata-yok.json` |
| BrightBaseline | zero_shot/val | [VAL13 mIoU, ema] | 74,45 | `varyant/val13.json` |
| bright_damageformer | zero_shot/test | [ZS-EVENT mIoU, repro] | 37,20 | `yeniden-uretim/damageformer_test.json` |
| bright_damageformer | zero_shot/val | [VAL13 mIoU, repro] | 74,48 | `yeniden-uretim/damageformer_val.json` |
| bright_deeplabv3plus | zero_shot/test | [ZS-EVENT mIoU, repro] | 65,16 | `yeniden-uretim/deeplabv3plus_test.json` |
| bright_siamcrnn | zero_shot/test | [ZS-EVENT mIoU, repro] | 38,32 | `yeniden-uretim/siamcrnn_test.json` |
| bright_siamcrnn | zero_shot/val | [VAL13 mIoU, repro] | 73,32 | `yeniden-uretim/siamcrnn_val.json` |
| bright_unet | zero_shot/test | [ZS-EVENT mIoU, repro] | 37,82 | `yeniden-uretim/unet_test.json` |
| bright_unet | zero_shot/val | [VAL13 mIoU, repro] | 70,69 | `yeniden-uretim/unet_val.json` |
<!-- sonuclar:bitir -->

## Türkiye'ye uyarlama

İki kol da ana modelden başladı. A her sınıfa aynı ağırlığı verdi. B, hasarlı ve yıkık piksellerdeki
hatalara daha yüksek ağırlık verdi. **B − A** bu değişikliğin etkisini ölçüyor. En büyük artış yıkık
sınıfında görüldü. [Sınıf ve bina sonuçları](docs/bulgular.md#türkiye-few-shot-sonuçları) bu farkı ayrıntılandırıyor.

Tablodaki `zs-ana`, ana modelin yalnız aynı test karelerindeki sonucudur. A ile arasındaki fark Türkiye
etiketlerini ve ek eğitimi birlikte kapsar. `VAL13` satırları önceki olaylardaki doğrulamayı gösterir.
Köşeli parantezlerde %95 güven aralıkları yer alır. [Protokol §15](docs/protokol.md) ve
[ADR-0008](docs/adr/0008-turkiye-few-shot-ek-deneyi.md) deneyin kapsamını açıklar.

<!-- fewshot:basla -->
### Few-shot ek deneyi (Türkiye uyarlama etiketleri kullanılır; zero-shot ile ve 41,28 ile kıyaslanmaz)

Bu tablo `hasar readme` ile results/ dosyalarından üretildi; elle düzenlemeyin.

| Model | Bölme | Metrik | Değer | Kaynak |
| --- | --- | --- | --- | --- |
| fewshot_a | fewshot/test | [FS-EVENT mIoU] | 47,63 [45,18; 50,56] | `fewshot/a/test.json` |
| fewshot_b | fewshot/test | [FS-EVENT mIoU] | 48,68 [46,29; 50,98] | `fewshot/b/test.json` |
| fewshot_a | fewshot/test | [FS-EVENT bina-makro-F1] | 40,73 | `fewshot/a/test_bina_f1.json` |
| fewshot_a | zero_shot/val | [VAL13 mIoU, ema] | 74,24 | `fewshot/a/val13.json` |
| fewshot_b | fewshot/test | [FS-EVENT bina-makro-F1] | 43,71 | `fewshot/b/test_bina_f1.json` |
| fewshot_b | zero_shot/val | [VAL13 mIoU, ema] | 73,99 | `fewshot/b/val13.json` |
| fewshot-a − zs-ana | fewshot/test | [FS-EVENT mIoU, eslestirilmis-fark] | 6,98 [4,39; 9,68] | `fewshot/kiyas/a_vs_zs-ana.json` |
| fewshot-b − fewshot-a | fewshot/test | [FS-EVENT mIoU, eslestirilmis-fark] | 1,05 [0,29; 1,72] | `fewshot/kiyas/b_vs_a.json` |
| fewshot-b − fewshot-a | fewshot/test | [FS-EVENT IoU, eslestirilmis-fark] | hasarlı 1,01 [0,33; 1,50] · yıkık 3,41 [1,04; 5,42] | `fewshot/kiyas/b_vs_a_siniflar.json` |
| fewshot-b − zs-ana | fewshot/test | [FS-EVENT mIoU, eslestirilmis-fark] | 8,03 [5,21; 10,20] | `fewshot/kiyas/b_vs_zs-ana.json` |
| zs-ana | fewshot/test | [FS-EVENT mIoU, zs-ana] | 40,65 [39,54; 41,77] | `fewshot/kiyas/zs_ana.json` |
<!-- fewshot:bitir -->

<!-- analiz:basla -->
### Faz 7 analizleri (başlık sonucundan ayrı)

Bu tablo `hasar readme` ile results/ dosyalarından üretildi; elle düzenlemeyin.

| Model | Bölme | Metrik | Değer | Kaynak |
| --- | --- | --- | --- | --- |
| bright_damageformer (542 kare) | zero_shot/test | [ZS-EVENT bina-makro-F1, analist-butce] | AURC 0,1595<br>belirsizlik %5 → 35,56 · %10 → 41,31 · %20 → 50,79<br>hasar-olasiligi %5 → 37,06 · %10 → 43,45 · %20 → 55,47<br>rastgele %5 → 35,20 · %10 → 39,82 · %20 → 48,25 | `analiz/y2_butce.json` |
| bright_damageformer | zero_shot/test | [ZS-EVENT mIoU, transduktif-y3] | 40,44 [39,51; 41,43] | `analiz/y3_transduktif.json` |
| Y3 − ana | zero_shot/test | [ZS-EVENT mIoU, transduktif-y3-eslestirilmis-fark] | 0,00 [-0,06; 0,07] | `analiz/y3_vs_ana.json` |
<!-- analiz:bitir -->

## Hızlı başlangıç

### Örnek harita

Temiz bir depo kopyasında Node.js 22 ve npm yeterli. Proje kökünden çalıştırın.

```bash
cd web
npm ci
npm run dev
```

Terminalde gösterilen yerel adresi açın. **Haritayı keşfet** ile bir şehir seçin.
`/` tuşuna basıp kare numarası yazın. Enter ile açın ve **Tahmin ve etiketi karşılaştır**
düğmesini deneyin. Örnekler yerelde üretilir. Alt harita internet bağlantısı kullanır.

![Örnek haritada şehir filtresi, hasar katmanı, maske saydamlığı ve kare ayrıntıları](docs/gorseller/ornek-kare.png)

[Arayüz ve klavye rehberi](docs/ui-yol-haritasi.md) · Alt harita [OpenFreeMap](https://openfreemap.org/),
[OpenMapTiles](https://openmaptiles.org/) ve [© OpenStreetMap katkıcıları](https://www.openstreetmap.org/copyright).

### Python testleri

Proje kökünde [uv](https://docs.astral.sh/uv/) ile CI'daki CPU ortamını kurun.
Aşağıdaki adımlar BRIGHT verisini indirmez. Mevcut GPU ortamınızı korumak için temiz bir kopya kullanın.

```bash
uv sync --locked
uv pip install --torch-backend cpu --extra train -r pyproject.toml
uv run --no-sync pytest -q
uv run --no-sync hasar readme --check
```

Ham veriyle çalışacaklar için [veri ve lisans notları](docs/veri-lisans.md) ile
[deney protokolü](docs/protokol.md) geçerlidir.

<details>
<summary>İsteğe bağlı veri indirme ve bölme özeti</summary>

```bash
uv run hasar indir --root data/bright --cache data/cache
uv run hasar veri-ozet --root data/bright
```

</details>

Eğitim Colab'da, ince defterlerle yapılır; adımlar [docs/colab.md](docs/colab.md)'de.

- **Zero-shot (bitti):** [notebooks/ana_egitim.ipynb](notebooks/ana_egitim.ipynb) önce ana, sonra varyant için ön kontrol →
  fine-tune → `sicaklik` → `final` çalıştırdı. Artık tarihî defterdir.
- **Few-shot da tamamlandı.** [Colab defteri](notebooks/fewshot.ipynb) iki kolu eğitti ve her birini kilitli
  test bölgesinde bir kez değerlendirdi. `uv run hasar fewshot-kiyas` kayıtlı matrislerden kıyasları üretir.
- **GPU:** A100 hedeflenir; Colab L4 verirse defter onu da kabul eder ve kapı 8 maliyeti çalışan karta göre hesaplar.
- **Kilitler:** etiketleri kullanıcı yönetir; defter `origin/main` kullanır.

Sonuç tabloları `uv run hasar readme` ile yenilenir (`--check` güncel olup olmadığını denetler).

## B modelinin web haritası

Yerelde `web/public/data/manifest.json` ve `tiles.geojson` hazırsa `web/` klasöründe
`npm ci` ve ardından `npm run dev:real` çalıştırın. Üretim için `npm run build:real` kullanın.
Bu komutlar B'nin kayıtlı test paketini bekler. Veri olmadan tasarımı incelemek için `npm run dev`
ayrı ve açıkça işaretlenmiş örnek görünümü açar.

İlk aktarımı temiz bir Git çalışma dizininde, `fewshot-kilidi` etiketi varken proje kökünden yapın.
BRIGHT görüntüleri `data/bright/`, B tahminleri `data/fewshot_tahmin/b/` altında olmalı.
Çıktı klasörü yeni olmalı. Komut her tahmini kayıtlı test matrisiyle doğrular ve model çalıştırmaz.

```bash
uv run --group arastirma hasar demo --pred data/fewshot_tahmin/b --data data/bright --results results --out web/public/data
```

Görseller ve derleme çıktıları Git dışında tutulur. Haritayı başka bir bilgisayarda çalıştırmak için
paketi ayrıca taşıyın veya `VITE_DATA_URL` ile paketin bulunduğu dizini gösterin.

## Değişmez kurallar (özet)

1. Zero-shot deneyinde Türkiye eğitim, doğrulama, seçim ve ayar dışında tutulur.
   Kilitli final, hazır modellerin yeniden üretimi, etiketsiz Y3 analizi ve few-shot deneyi
   [protokolde](docs/protokol.md) ayrı tanımlanır. Few-shot eğitimine yalnız uyarlama kareleri girer.
2. Türkiye'yi görmüş ağırlık (`*_standard_ML_split.pth`, MaRS) başlangıç olamaz.
3. İki zero-shot eğitimi (kontrol ve SAR varyantı) ve iki few-shot kolu; her biri bir kez.
4. Her sayının yanında metrik türü yazılır; sayılar dosyadan gelir; olumsuz sonuç da yazılır.

## Lisans ve atıf

[Kod lisansı](LICENSE) Apache-2.0. [BRIGHT](https://github.com/ChenHongruixuan/BRIGHT) ve
[ChangeMamba](https://github.com/ChenHongruixuan/ChangeMamba) kaynakları `third_party/` altında tutulur.
[Veri kartı](https://huggingface.co/datasets/Kullervo/BRIGHT) CC BY-SA 4.0 belirtir.
Eğitimde Hugging Face kopyası kullanıldı. BRIGHT ekibi Ukrayna, Myanmar ve Meksika optiklerini
yeniden dağıtamadığını belirtiyor. Maxar Open Data için ticari olmayan kullanım şartı ayrıca
dikkate alınmalıdır. Gerçek görüntüler Git dışında tutulur. [Tanıtım paketinde](docs/surum.md) video, sunum ve PDF bulunur. Model ağırlıkları bu pakete dahil değildir.
[Kaynaklar ve dağıtım sınırları](docs/veri-lisans.md).
