# Değişiklik günlüğü

## [v0.1.0](https://github.com/OgzhnTarhn/deprem-hasar-haritasi/releases/tag/v0.1.0) · 14 Aralık 2026

[İndirme ve doğrulama rehberi](docs/surum.md) videoyu, çevrimdışı sunumu ve PDF özetini açıklar. Ağırlıklar tanıtım paketine dahil değildir.

### Harita ve analizler

- Few-shot B test paketine şehir seçimi, arama, katman saydamlığı ve tahmin–etiket karşılaştırması eklendi.
- [Analizlerde](docs/bulgular.md) Y2 ve hata galerisinin kapsamı belgelendi. Y3 başlık tablosundan ayrıldı.
- MapLibre işçisi ayrı paketlendi. Yerel derlemede sıkıştırılmış geometri ve küçük açılış görselleri kullanılmaya başlandı.
- Bina F1 kapsamı sonuç kaydından alınıyor. Kapsam içermeyen eski paketler de açılıyor.

### Deneyler

- [Türkiye uyarlama deneyi](docs/bulgular.md#türkiye-few-shot-sonuçları) için coğrafi tamponlu
  bölme, A ve B kolları, bina ölçümleri ve eşleştirilmiş kıyaslar eklendi.
- [Zero-shot](README.md#sonuçlar) ana model ve SAR varyantı için kilitli test, sıcaklık kalibrasyonu
  ve eşleştirilmiş blok bootstrap sonuçları kaydedildi.

### Tekrar üretilebilirlik

- CPU testleri, web kontrolleri ve derleme GitHub Actions üzerinde çalışıyor.
- Temsili veriyle web kurulumu, araştırma kayıtları ve dağıtım sınırları belgelendi.
