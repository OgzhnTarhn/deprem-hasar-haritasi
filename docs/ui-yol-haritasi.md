# Web haritası ve doğrulama

## Paylaşım önizlemesi

[Önizleme görseli](../web/paylasim.png) yalnızca temsili veriyi gösterir.
Alan adı belirlendiğinde derleme sırasında `VITE_SITE_URL` değerini uygulamanın
tam dizin adresine ayarlayın. Böylece `og:image` mutlak URL kullanır. Yerel
derlemede göreli yol kullanılır. Bu ayar yayın yapmaz.

[Kurulum](../README.md#hızlı-başlangıç) · [Veri akışı](proje-haritasi.md#bugünkü-veri-akışı) · [Model kartı](model-karti.md)

## Veri kaynakları

| Mod | Kaynak | Gösterim |
|---|---|---|
| Örnek | [Görüntü üreticisi](../web/fixtures/generate.mjs) | Temsili mahalleler ve sınıflar. Performans ölçmek için kullanılmaz. |
| Gerçek | [Dışa aktarım](../src/hasar/web_export.py) | Few-shot B test tahminleri, BRIGHT etiketleri ve [sonuçlar](../results/fewshot/b/) |

Gerçek paket yerelde `web/public/data/` altında veya `VITE_DATA_URL` adresindedir.
Kare numarası ve şehir bağlantıda saklanır. Filtreler, saydamlık ve geçici katman seçimi bağlantıya dahil edilmez.

## Kullanım

- [Genel bakış](../web/src/Story.svelte) optik ve radar görüntülerini karşılaştırır.
  Yanlış alarm ve kaçırılan yıkım örnekleri tahmin ile referans arasındaki farkı gösterir.
- [Keşif](../web/src/Explore.svelte) şehir, kare numarası ve hasar oranıyla süzme sunar.
  Arama Türkçe karakterleri sadeleştirir. Boş sonuçta seçili şehir korunur.
- [Haritada](../web/src/map.ts) koyu tema yalnız alt haritayı değiştirir. Hasar oranı
  hasarlı veya yıkık bina piksellerinin tüm bina piksellerine oranıdır. Binasız kareler ayrıca işaretlenir.

| Tuş | İşlev |
|---|---|
| `/` ve `Enter` | Aramaya geç ve ilk eşleşmeyi aç |
| `T`, `E`, `B` | Tahmin, etiket, belirsizlik |
| `O`, `S` | Öncesi optik ve sonrası SAR |
| `M`, `F` | Maskeyi gizle veya geri getir, tam ekranı aç veya kapat |
| `←`, `→`, `Esc` | Kareler arasında gezin ve açık görünümü kapat |

## Sürüm kontrol listesi

1. Temiz bir kopyada `web/` altında `npm ci`, `npm run check`, `npm test` ve `npm run build` çalıştır.
2. Örnek pakette temsili veri uyarısını ve gerçek puanların gizlendiğini doğrula.
3. Gerçek paketle `npm run build:real` ve `npm run preview` çalıştır. Haritanın, görüntülerin
   ve etiketlerin yüklendiğini doğrula. [Vite eklentisi](../web/vite.config.ts) MapLibre kaynak
   yollarına bağlıdır. Sürüm değişince derlenmiş işçiyi tarayıcıda da kontrol et.
4. Mobilde doğrudan şehir bağlantısını, boş sonuçtan dönüşü ve kare açıkken aramayı dene.
   Masaüstünde sürgüyü, koyu temayı, klavye odağını ve tarayıcı konsolunu kontrol et.

Yerel doğrulama tamamlandı. Web paketi yayımlanmadı.
