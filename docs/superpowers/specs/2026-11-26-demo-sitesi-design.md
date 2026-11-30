# Demo sitesi: "Hikâye + keşif konsolu" — tasarım

Tarih: 26 Kasım 2026. Durum: kullanıcı onayı bekliyor. Mevcut `hasar demo` sayfasının yerine geçer.

## 1. Niyet

Projenin sonucunu ilk bakışta profesyonel duran, güvenilir ve gezilebilir bir web sayfasıyla göstermek. Bugünkü
`hasar demo` çıktısı çalışıyor ama tasarımı yok: düz bir Leaflet sayfası ve dört küçük resimli açılır pencere.
Kullanıcı istiyor ki sayfa "ödev" gibi değil, gerçek bir ürün gibi dursun. Sayfanın gösterdiği tek model few-shot
**B** (hasar ağırlıklı kayıp) olacak. Zero-shot karşılaştırma düğmesi olmayacak (kullanıcı kararı, 26 Kasım).

Kitle: sayfa CV ve portföy bağlantısı olarak paylaşılacak, mülakatta ekran paylaşımıyla da gösterilecek
(Claude'un varsayımı; kullanıcı kitleyi belirtmedi). Bu iki kullanım şunu gerektiriyor: ilk 5 saniyede
"ne, nerede, ne kadar iyi" anlaşılmalı. Teknik biri de iki tıkla yöntemi ve sınırları görebilmeli.

## 2. Hedefler, hedef olmayanlar, karşı hedefler

**Hedefler**
- Tek sayfada iki kip. **Hikâye**, kaydırdıkça ilerleyen bir anlatım. **Konsol** (`#kesfet`), tam ekran ve serbest
  gezilen harita. Konsol, "Haritayı keşfet" düğmesiyle açılır. Her iki kip de aynı görsel dili kullanır.
- Açık tema: krem kâğıt zemin, serif başlık, tek vurgu rengi.
- Haritada Türkiye few-shot **test** bölgesinin 641 karesinin tamamı.
- Her kare için önce/sonra sürgüsü, tahmin, gerçek etiket ve belirsizlik katmanları.
- Sayfadaki her sayı `results/**/*.json` dosyalarından gelir ve yanında metrik etiketi yazar.
- Statik site: sunucu yok, GPU yok, model çalışmaz. Ücretsiz barındırılır.
- Masaüstünde ve 375 px telefonda düzgün çalışır.

**Hedef olmayanlar**
- Modeli tarayıcıda ya da sunucuda canlı çalıştırmak. Ziyaretçinin hizalı optik ve SAR görüntü çifti olmaz,
  ayrıca tahmin zaten aynı çıkar (26 Kasım konuşması).
- Zero-shot ile few-shot arasında geçiş, A kolunun haritası, varyant modeli.
- Kullanıcı hesabı, yükleme, yorum, çok dillilik. Metinler tek dosyada tutulur; İngilizce sonra eklenebilir.

**Karşı hedefler** (çalışsa da başarısızlık sayılır)
- Uyarlama (`adapt`, 303) ya da tampon (`buffer`, 170) karelerinden birinin sayfada görünmesi. Model uyarlama
  karelerinin etiketini gördü. Bu kareler gösterilirse model olduğundan iyi görünür.
- Elle yazılmış bir sonuç sayısı. Etiketsiz bir sayı. `[FS-EVENT mIoU]` sayısını 41,28 ya da `[ZS-EVENT mIoU]` ile
  yan yana koyup kıyaslamak.
- Örnek kareleri "güzel görünene" göre elle seçmek. Örnekler dosyaya yazılı bir kuralla seçilir. Sayfada modelin
  yanıldığı örnekler de olmalıdır.
- Hazır şablon görüntüsü: varsayılan Leaflet görünümü, sistem yazı tipi, gölgeli Bootstrap kartları.
- Tahmini Türkiye için ikinci kez üretmek (bkz. §5.1).

## 3. Kısıtlar

- **Türkiye kilidi (kural 1).** Few-shot test her kol için yalnız bir kez çalışır (`test_done.json` koruması).
  Demo, tahminleri o tek çalışmanın kaydından okur.
- **Lisans ve atıf.** Atıf her iki kipte de görünür kalır.
  - Afet öncesi optik görüntü: Maxar Open Data, CC BY-NC 4.0, ticari olmayan kullanım.
  - SAR: Capella ve Umbra, CC BY 4.0.
  - BRIGHT: CC BY-SA 4.0.
  - Altlık harita: OpenFreeMap ve © OpenStreetMap katkıcıları.
- **Git kuralı.** Veri ve büyük çıktılar git'e girmez. Sitenin görüntüleri (~250 MB) depoya commit edilmez.
- **CI veri görmez.** Python testleri sentetik kalır. Web testleri küçük, sahte bir veri paketiyle çalışır.
- **Kod işbölümü.** Kodu konsey yazar: dışa aktarım ve backend Codex'te, web arayüzü Gemini'de. Claude planlar
  ve denetler.

## 4. Değerlendirilen yaklaşımlar

### 4.1 Görsel yön (kullanıcıyla taslak üzerinden seçildi)

| Yön | Karar |
|---|---|
| A · Koyu analist konsolu (harita tam ekran, cam paneller) | Tek başına değil. Konsol kipi olarak B'nin içine girdi |
| **B · Hikâye anlatan sayfa (açık, gazete düzeni, kaydırmalı)** | **Seçildi** (kullanıcı, 26 Kasım) |
| C · Tam ekran tek kare karşılaştırma | Sürgüsü B'nin "Kare" sahnesine ve konsoldaki tam ekran kare görünümüne girdi |

Bunlara ek olarak kullanıcı şunları istedi:
- Açık tema.
- Konsol kaydırmanın sonuna bağlanmasın, bir düğmeyle açılsın.
- Bütün yapı tutarlı olsun.

Taslaklar `.superpowers/brainstorm/` altında (git dışında).

### 4.2 Nasıl kurulacağı (Claude'un kararı)

| Yaklaşım | Artı | Eksi | Karar |
|---|---|---|---|
| 1. Bugünkü gibi Python içinde tek HTML şablonu | Yeni araç gerekmez | JS ve CSS Python dizesinde kalır; bileşen, test ve derleme yoktur; profesyonel görünüm zorlaşır | Elendi |
| 2. Streamlit veya Gradio | Hızlı kurulur | Sunucu gerekir, görünümü hazır şablon gibidir, kaydırmalı anlatım yapılamaz | Elendi |
| **3. Python veri paketini üretir, ayrı bir statik web uygulaması onu okur** | Tasarım serbestliği; web tarafı veri olmadan sahte paketle geliştirilir ve test edilir; sorumluluklar ayrıdır | İkinci bir araç zinciri (Node) eklenir | **Seçildi** |

## 5. Kararlar

### 5.1 Ön koşul: few-shot testi tahmin görüntüsünü de kaydetsin (bu akşamki koşudan önce)

`run_fewshot_test` bugün yalnız karışıklık matrislerini yazıyor. Tahmin haritası kaydedilmiyor (tasarım
2026-11-23 §9.8: "önbellek dosyası yok"). Test her kol için bir kez çalışabildiği için demo görüntüleri ya o tek
geçişte kaydedilir ya da hiç kaydedilmez. Tahmini sonradan yeniden üretmek Türkiye'de ikinci bir çıkarım olur.
Bu da kural 1'in ruhuna aykırıdır.

**Karar:**
- `run_fewshot_test` isteğe bağlı bir `pred_dir` parametresi alır, CLI'da `fewshot-test --pred-dir`.
- Verilirse her test karesi için `<pred_dir>/<ad>.npz` dosyası `np.savez_compressed` ile yazılır. İçinde iki dizi
  bulunur:
  - `pred`: `uint8`, `(H, W)`, `argmax(clf)`; metrikte kullanılan dizinin aynısı.
  - `entropy`: `uint8`, `(H, W)`, tam çözünürlük. Değer, 4 sınıflı `clf` olasılıklarının entropisinin `log(4)`'e
    bölünüp 255 ile çarpılmasıyla bulunur. TTA ve bina maskesi uygulanmaz, yani metrikle aynı olasılıklar kullanılır.
  - `bina`: `uint8`, `(H, W)`; `loc` başının bina olasılığı × 255. Sayfada şu an kullanılmıyor. Test bir kez
    çalıştığı için ileride "bina maskesi" katmanı eklenebilsin diye saklanır (Claude'un kararı).
  - Boyut: sıkıştırılmış dosya kare başına ~0,5–0,8 MB, kol başına ~0,5 GB. Drive'a sığar.
- Dosyalar metrik hesabından sonra yazılır. Hiçbir sayı bu dosyalardan hesaplanmaz.
- `test_done.json` korumasında bir değişiklik yoktur.
- Defter `--pred-dir` olarak Drive'da `fewshot_tahmin/<kol>/` klasörünü verir. İki kol için de yazılır; kollar
  simetrik kalsın diye. Defterdeki Drive yolu `DRIVE / "fewshot_tahmin" / <kol>` olur.
- Defter, Colab oturumunun başında depoyu bir kez çeker. Bu yüzden bu değişiklik akşamki Run All'dan önce
  push edilmiş olmalıdır.
- Kilitli dosyalar (protokol, iki yapılandırma, `bolme.json`) değişmez. §9.5 kod düzeltmelerinin etiketten sonra
  da gelebileceğini söylüyor. Yine de bu değişiklik defterin test hücresi çalışmadan önce `main`'de olmalı.
- 2026-11-23 tasarımının §9'una tek satırlık not düşülür: "test geçişi demo için tahmin ve entropi görüntüsü yazar;
  metrik yolu değişmez."
- Testler sentetiktir. Dosyalar doğru adla, doğru tür ve boyutta yazılmalı. `pred_dir` verilmediğinde hiçbir dosya
  yazılmamalı. Matrisler `pred_dir` ile ve onsuz aynı çıkmalı.

### 5.2 Veri paketi (`hasar demo`, yeniden yazılır)

Komut: `hasar demo --pred <fewshot_tahmin/b> --data <BRIGHT kökü> --out <klasör>`.
- Model içe aktarılmaz.
- Kare listesi yalnız `results/fewshot/bolme.json` içindeki `test` listesidir.
- `--pred` klasöründe `test` dışında bir ad varsa komut hata verir. Bir test karesinin tahmini eksikse de hata verir.
- Türkiye karelerini okumak için `require_fewshot_access(purpose="test")` kullanılır (Claude'un kararı). Bugünkü
  `require_turkey_access` çalışmaz, çünkü HEAD'in tam olarak `protokol-kilidi` üzerinde olmasını ister. Few-shot
  test erişimi zaten yalnız test karelerinin okunmasına izin verir; demonun okuduğu kümeyle birebir aynıdır. Yeni
  bir erişim amacı eklenmez, koruma değişmez. Sayfa için hiçbir metrik hesaplanmaz.
- Sonuç dosyaları depodan okunur. Koşudan sonra `results/fewshot/{a,b,kiyas}/` git'e girer: JSON'lar ve
  `turkiye_fewshot_kare_matrisleri.npz`, tıpkı `results/ana/*.npz` gibi. `--results` parametresinin varsayılanı
  `results` olur. Manifest'teki kaynak yolları depoya göredir.

Çıktı düzeni (git dışında; `.gitignore`'a eklenir):

```
<out>/
  manifest.json          # sürüm, sayılar, palet, şehirler, sahne seçimleri, atıflar
  tiles.geojson          # 641 kare: ad, şehir, blok, ayak izi, özet oranlar
  kare/<ad>/
    once.webp            # öncesi optik, 1024 px, WebP kalite 80
    sonra.webp           # sonrası SAR (gri), 1024 px, WebP kalite 80
    tahmin.png           # paletli PNG, 1024 px, arka plan saydam
    etiket.png           # gerçek etiket, aynı palet ve biçim
    belirsizlik.webp     # entropi, 512 px, tek renkli rampa
    kucuk.webp           # öncesi optik, 256 px, listeler için
```

**`manifest.json` alanları:**
- `sonuc`: `results/fewshot/b/test.json` dosyasından `miou_pct`, `ci_low_pct`, `ci_high_pct`, sınıf IoU'ları,
  `metric_tag` ve kaynak yolu. Varsa `test_bina_f1.json` da eklenir.
- `kiyas`: `results/fewshot/kiyas/` altındaki B − A ve B − zs-ana fark kayıtları; her biri değeri, aralığı, eşit
  kararı, etiketi ve kaynak yoluyla.
- `sehirler`: her şehir için test kare sayısı, merkez ve sınırlar. Ayrıca şehir bazında `[FS-EVENT mIoU]`; bu
  değer `turkiye_fewshot_kare_matrisleri.npz` içindeki kare matrislerinin toplamından hesaplanır ve kare sayısıyla
  birlikte yazılır.
- `palet`: sınıf renkleri (§5.4). Python bu paleti PNG'lere, web de lejanta aynı kaynaktan yazar.
- `sahneler`: hikâyede gösterilecek şehir ve kareler; her seçimin yanında kuralı yazar (§5.6).
- `atif`: §3'teki atıf metinleri.

**`tiles.geojson` özellikleri:** her kare için şunlar yazılır:
- `ad`, `sehir`, `blok`;
- tahmin edilen piksel sayıları (`sağlam`, `hasarlı`, `yıkık`);
- `hasar_orani` = (hasarlı + yıkık) / (sağlam + hasarlı + yıkık), tahmine göre;
- etiketten aynı oran, `etiket_hasar_orani`.

Ayak izi, mevcut `tile_footprint_lonlat` ve pyproj ile çıkarılır.

**Testler:** sentetik kareler ve sahte sonuç dosyaları kullanılır. Kontrol edilecekler:
- `adapt` ya da `buffer` adı reddedilir.
- Eksik tahmin hata verir.
- Manifest'teki sayılar kaynak JSON ile birebir aynıdır.
- Şehir mIoU'su elle hesaplanmış bir matris toplamıyla tutar.
- Paletli PNG'de saydamlık doğrudur.

### 5.3 Web uygulaması

- Klasör `web/` (depoda). Araçlar:
  - Vite, Svelte 5 ve TypeScript.
  - Harita: MapLibre GL JS 4.x, OpenFreeMap'in "Positron" stiliyle. Anahtar ve hesap gerekmez.
  - Yazı tipleri `@fontsource` paketleriyle siteye gömülür; Google Fonts isteği yapılmaz.
  - Kaydırma takibi `IntersectionObserver` ile yapılır, ek kütüphane yoktur.
- Veri kaynağı `VITE_DATA_URL` ortam değişkeniyle verilir. Varsayılan `./data/`. Geliştirmede ve CI'da
  `web/fixtures/` altındaki sahte paket kullanılır: 6 kare, 2 şehir, üretilmiş renkli görüntüler.
- Sayfa hiçbir sonuç sayısını kendi içinde tutmaz; hepsini `manifest.json`'dan okur. Sayılar Türkçe ondalık
  virgülle ve iki basamakla yazılır, mevcut `format_number` ile aynı biçimde. Her sayının yanında etiket yer alır.
- URL durumu:
  - `/` hikâyeyi açar.
  - `#kesfet` konsolu açar.
  - `#kesfet/<sehir>` ve `#kesfet/<sehir>/<ad>` ilgili şehri ve kareyi açar. Geri tuşu çalışır, bağlantı
    paylaşılabilir.
- Komutlar: `npm run dev`, `npm run build`, `npm run test` (Vitest), `npm run check` (svelte-check ve tip
  denetimi).
- CI'a ayrı bir `web` işi eklenir: `npm ci`, `check`, `test`, `build` (sahte paketle).

### 5.4 Görsel sistem

Bütün değerler `web/src/styles/tokens.css` içinde CSS değişkeni olarak tutulur. Bileşenlerde ham renk ya da ham
ölçü yazılmaz.

| Belirteç | Değer | Kullanım |
|---|---|---|
| `--paper` | `#FAF8F4` | Sayfa zemini |
| `--surface` | `#FFFFFF` | Kartlar, paneller |
| `--ink` | `#1C1917` | Başlık, ana metin |
| `--ink-2` | `#57534E` | Gövde metni |
| `--ink-3` | `#A8A29E` | Yardımcı metin, etiketler |
| `--line` | `#E7E5E4` | Kenarlıklar, ayırıcılar |
| `--accent` | `#B45309` | Üst başlık, etkin seçim, bağlantı (tek vurgu rengi) |
| `--cta` | `--ink` zemin, `--paper` yazı | Birincil düğme ("Haritayı keşfet") |

- **Hasar sınıfları (paletin tek kaynağı manifest'tir).** Renk körlüğünde açıklıkları farklı kalacak şekilde
  seçildi:
  - sağlam `#3B8F6B`;
  - hasarlı `#E9A23B`;
  - yıkık `#B4232F`;
  - arka plan saydam.
  - Kare dolgusu `hasar_orani` için `#F3E9D9` → `#E9A23B` → `#B4232F` ara geçişli bir rampa kullanır. Hem lejant
    hem rampa sayfada görünür.
- **Yazı tipleri.**
  - Başlıklar: Source Serif 4 (600).
  - Metin ve arayüz: Inter (400/500/600).
  - Sayılar: Inter `tabular-nums`.
  - Etiket rozetleri (`[FS-EVENT mIoU]`): JetBrains Mono, 11 px, `--ink-3`.
  - Üç yazı tipi de Türkçe karakterleri destekler.
- **Ölçek.** 4 px tabanlı aralıklar kullanılır: 4, 8, 12, 16, 24, 32, 48, 64, 96. Köşe yarıçapı kartlarda 10 px,
  düğmelerde tam yuvarlak. Gölge tektir (`0 8px 24px rgb(28 25 23 / .08)`), yalnız yüzen panellerde kullanılır.
- **Hareket.** Geçişler 200–300 ms, `cubic-bezier(.2,.7,.2,1)`. Harita uçuşları 1,6 s. `prefers-reduced-motion`
  açıkken uçuşlar atlamaya dönüşür ve otomatik kayan önizleme durur.
- **Bileşen dili.** Her panel aynı "kâğıt kart"tır: `--surface` zemin, `--line` kenarlık, 10 px köşe. Hikâye
  kartı, konsol paneli ve kare çekmecesi aynı bileşenin çeşitleridir.

### 5.5 Sayfa yapısı

**Üst bar (her iki kipte):**
- Solda yazı logosu "Deprem Hasar Haritası".
- Hikâyede ortada bölüm bağlantıları (Hikâye · Yöntem), sağda küçük bir "Haritayı keşfet →" düğmesi.
- Konsolda solda "← Hikâye", ortada şehir çipleri.

**Hikâye.** Sahneler sırayla, her biri en az bir ekran yüksekliğindedir:
1. **Açılış.** Solda üst başlık "6 ŞUBAT 2023 · KAHRAMANMARAŞ DEPREMLERİ" ve serif ana başlık. Ardından bir giriş
   cümlesi, büyük sonuç sayısı, %95 aralık ve etiket rozeti. Altında üç kısa olgu: "7 şehir · 641 kare · bu
   karelerin hiçbiri eğitimde yok". Sağda öne çıkan karenin kendi kendine yavaşça kayan önce/sonra önizlemesi
   bulunur; üstüne gelinince durur.
2. **Neden radar?** Aynı karenin optik ve SAR hâli yan yana. İki cümleyle SAR'ın bulut ve geceden etkilenmediği,
   ama görüntüsünün okunmasının zor olduğu anlatılır.
3. **Şehirler.** Yapışkan harita sağda, yazı solda kayar. Üç adım vardır:
   - genel bakış: 7 şehir ve test kareleri, `hasar_orani` rampasıyla;
   - öne çıkan şehir;
   - en zor şehir.
   Kartlarda şehrin kare sayısı ve şehir mIoU'su yazar.
4. **Kare.** Tam genişlikte önce/sonra sürgüsü. Üstünde "Tahmin" ve "Gerçek etiket" geçişleri bulunur. Kısa bir
   açıklama eşlik eder.
5. **Nerede yanılıyor?** İki kare, her birinde tahmin ve etiket yan yana: biri yanlış "yıkık" alarmı, biri kaçırılan
   yıkım. Sınıf IoU çubukları (sağlam, hasarlı, yıkık) burada gösterilir. Hasarlı ve yıkık sınıfların hâlâ zor
   olduğu açıkça yazılır.
6. **Nasıl ölçtük.** Kısa yöntem kartı:
   - 13 olayla eğitim, ardından her ilden birkaç mahallenin etiketiyle uyarlama;
   - test bölgesi kilitli ve bir kez değerlendirildi;
   - metrik ne anlama geliyor;
   - B − A ve B − zs-ana farkları, aralıklarıyla ve "eşit" kuralıyla.
   Ayrıca GitHub, README ve protokol bağlantıları. Fark kayıtları B'yi gölgede bırakmasın diye kapalı bir
   "Ayrıntılar" bölmesinde durur (Claude'un kararı; kullanıcı istemezse çıkarılır).
7. **Kapanış.** "Kendi gözünle bak" başlığı, "641 kare, 7 şehir, her katman" açıklaması ve büyük "Haritayı keşfet →"
   düğmesi.

**Altbilgi:** atıflar, lisanslar ve "Tahminler few-shot testinin tek geçişinden okunur; model bu sayfa için
çalıştırılmadı." notu.

**Konsol (`#kesfet`), tam ekran:**
- **Harita:** Positron altlık üzerinde 641 kare çokgeni, `hasar_orani` rampasıyla. Yakınlaşınca, varsayılan olarak
  zoom 15 ve üstünde, kare içinde öncesi optik görüntü ve seçili katman yerinde gösterilir (MapLibre görüntü
  kaynağı, dört köşe).
- **Sol panel (kâğıt kart, 320 px):**
  - sonuç kartı: sayı, aralık, etiket, sınıf IoU çubukları;
  - katmanlar: Tahmin, Gerçek etiket, Belirsizlik, Öncesi optik, Sonrası SAR;
  - lejant;
  - süzgeç: "yalnız hasar tahmini olan kareler" ve `hasar_orani` aralığı;
  - kare adıyla arama.
- **Kare çekmecesi (sağda):** sürgülü önce/sonra, katman geçişleri, kare adı, şehir, piksel oranları (tahmin ve
  etiket), "⤢ tam ekran" düğmesi.
- **Tam ekran kare görünümü:** hikâyedeki sürgü bileşeninin aynısı.
- **Klavye:**
  - `←` / `→`: aynı şehirde önceki ya da sonraki kare;
  - `Esc`: çekmeceyi ya da tam ekranı kapatır;
  - `T`: tahmin katmanı;
  - `E`: etiket katmanı;
  - `F`: tam ekran.

**Telefon (< 768 px):**
- Hikâyede yapışkan harita ekranın üst yarısına geçer, yazı altta kayar.
- Konsolda sol panel alttan açılan bir sayfaya, kare çekmecesi tam ekran kaplamaya dönüşür.
- Sürgü dokunmayla çalışır.

### 5.6 Sahne seçim kuralları (elle seçim yok)

Seçimler `hasar demo` tarafından yapılır ve `manifest.json`'a kuralıyla birlikte yazılır. Bütün oranlar yalnız
test karelerinde hesaplanır. Eşitlikte ad sırası belirleyicidir.

| Sahne | Kural |
|---|---|
| Öne çıkan şehir | Etikette en çok yıkık pikseli olan şehir |
| Öne çıkan kare | O şehirde etikette yıkık pikseli en çok olan kare |
| En zor şehir | Şehir `[FS-EVENT mIoU]` değeri en düşük olan şehir (en az 30 test karesi olanlar arasında) |
| Yanlış alarm karesi | Tahminde yıkık olup etikette yıkık olmayan piksel sayısı en büyük kare |
| Kaçırılan yıkım karesi | Etikette yıkık olup tahminde yıkık olmayan piksel sayısı en büyük kare |
| "Neden radar?" karesi | Öne çıkan kareyle aynı |

### 5.7 Erişilebilirlik ve başarım

- **Erişilebilirlik:**
  - WCAG 2.1 AA kontrastı;
  - her etkileşim klavyeyle yapılabilir;
  - görünür odak halkası (`--accent`, 2 px);
  - sürgü `role="slider"` ve ok tuşlarıyla çalışır;
  - görüntülerin `alt` metni kare adını ve katmanı söyler;
  - renk tek başına bilgi taşımaz: lejantta etiket metni, çekmecede oranlar sayı olarak yazar.
- **Başarım:**
  - görüntüler tembel yüklenir;
  - öne çıkan karenin iki görüntüsü önceden yüklenir;
  - ilk yüklemede JS sıkıştırılmış hâliyle 350 KB'ı geçmez (MapLibre dahil);
  - masaüstü Lighthouse hedefleri: Performans ≥ 85, Erişilebilirlik ≥ 95, En iyi uygulamalar ≥ 95.

### 5.8 Yayın

`npm run build` sonucu `web/dist/` klasörüdür. Veri paketi bu klasöre `data/` olarak kopyalanır ve klasör statik
bir barındırıcıya yüklenir. Barındırıcı seçimi kullanıcıya bırakıldı (§7). Hangisi seçilirse seçilsin görüntüler
`main` dalına girmez. Mevcut `hasar demo`'nun Leaflet şablonu ve testleri kaldırılır; README'deki demo bölümü yeni
akışı anlatır.

## 6. İş sırası

1. **Bu akşamdan önce:** §5.1, tahmin kaydı. Codex yazar; Claude denetler, commit eder, defteri günceller.
   Kullanıcı push etmeden önce onaylar.
2. Few-shot koşusu: kullanıcı yürütür. Ardından `fewshot-kiyas` çalıştırılır, README ve durum güncellenir.
3. §5.2, veri paketi. Codex yazar. Sentetik testlerle bu akşamdan bağımsız geliştirilebilir.
4. §5.3–5.7, web uygulaması. Gemini yazar ve sahte paketle geliştirilir. 3 ve 4 paralel yürüyebilir. Dosyalar
   ayrıktır: `src/hasar/demo.py` ve `tests/` bir tarafta, `web/` diğer tarafta.
5. Gerçek verinin Colab'da ya da yerelde paketlenmesi. Ardından tarayıcıda masaüstü ve telefon doğrulaması
   (konsey tarayıcı ajanı).
6. Yayın (§5.8). Yalnız kullanıcı isteyince yapılır.

## 7. Açık kalanlar (kullanıcının kararı)

- §5.1'in bu akşamki koşudan önce yapılması (bkz. §6 adım 1).
- Barındırıcı: Cloudflare Pages ile doğrudan klasör yükleme (git'e veri girmez) ya da GitHub Pages ile ayrı
  `gh-pages` dalı (görüntüler git geçmişine girer).

## 8. Uygulayıcıya bırakılanlar

- Bileşen ve dosya adları; Svelte durum yönetiminin biçimi.
- Sahte paketin üretim yöntemi.
- MapLibre katman sırası; uçuş kamerası açıları; zoom eşiği (15 civarı).
- Paletli PNG'nin üretim kütüphanesi.
- Hikâye metinlerinin son hâli: anlamı §5.5'teki gibi, Türkçe ve sade. Bütün metinler `web/src/content/tr.ts`
  dosyasında toplanır.
