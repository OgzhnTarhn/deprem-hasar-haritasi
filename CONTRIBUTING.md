# Katkı rehberi

Küçük bir hata düzeltmesi için [örnek web uygulaması](README.md#hızlı-başlangıç)
veya sentetik Python testleri yeterlidir. BRIGHT verisini ve model ağırlıklarını indirmeyin.

## Bir değişikliği sınama

1. Kendi dalınızda hatayı gösteren küçük bir test veya yeniden üretim adımı hazırlayın.
2. [Kurulum](README.md#python-testleri) sonrasında ilgili kontrolleri çalıştırın.
3. Değişikliği tek amaçlı, kısa Türkçe commit'lere ayırın. PR açıklamasında neyi, nasıl
   sınadığınızı ve bilinen sınırlamaları belirtin. Görseller için örnek modu kullanın.

Proje kökünde Python kontrolleri

```bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest -q
uv run --no-sync hasar readme --check
```

`web/` altında arayüz kontrolleri

```bash
npm ci
npm run check
npm test
npm run build
```

Harita değişiyorsa [mobil, klavye ve harita denetimlerini](docs/ui-yol-haritasi.md) de yapın.

## Araştırma kayıtlarını koruma

- [Protokol](docs/protokol.md) ve [model kartı](docs/model-karti.md) deney kapsamını belirler.
  Test sonuçlarını ayar seçmek için kullanmayın. Kilit etiketlerini taşımayın.
- Modeli yeniden eğitmek veya Türkiye testini yinelemek rutin doğrulama adımı değildir.
  Yeni bir deney önermeden önce veri bölmesini, hipotezi ve maliyeti açıklayın.
- Sonuç tablolarını elle düzenlemeyin. [JSON kayıtlarından](results/) üretmek için
  `uv run --no-sync hasar readme` çalıştırıp farkı inceleyin.
- [Veri ve lisans sınırlarına](docs/veri-lisans.md) uyun. Ham görüntüleri, ağırlıkları,
  yerel veri paketlerini, erişim bilgilerini veya çıktı klasörlerini commit'e eklemeyin.
