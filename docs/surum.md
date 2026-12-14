# Sürümü indirme ve doğrulama

[GitHub Releases](https://github.com/OgzhnTarhn/deprem-hasar-haritasi/releases) · [Model kartı](model-karti.md) · [Kaynaklar](veri-lisans.md)

## Hangi dosyaya ihtiyacım var?

| Amaç | Dosya |
|---|---|
| Hızlı tanıtım | `harita-demo.mp4` |
| Videolu çevrimdışı sunum | `sunum.html` |
| Tek sayfalık özet | `proje-ozeti.pdf` |
| Türkiye'yi eğitim dışında tutan ana model | `ana-708fdc1f5ecb.zip` |
| Türkiye uyarlaması, düz kayıp | `fewshot_a-aeef6de3acc1.zip` |
| Türkiye uyarlaması, hasar ağırlıklı kayıp | `fewshot_b-e5384860f7dc.zip` |
| İndirilen paketlerin SHA-256 değerleri | `SHA256SUMS` |

Videoda temsili binalar kullanılır. Gerçek görüntüler, test tahminleri, eğitim önbellekleri
ve SAR varyantı ağırlığı sürümde yoktur. Ağırlıklar tek başına gerçek haritayı oluşturmaz.

## Yeni bilgisayarda geri yükleme

Git ve GitHub CLI kurulu bir PowerShell oturumunda aşağıdaki komutlar kaynak kodu, kilitleri
ve sürüm dosyalarını indirir. Yalnız tanıtımı izlemek için Release sayfasından MP4'ü açabilirsiniz.

```powershell
git clone https://github.com/OgzhnTarhn/deprem-hasar-haritasi.git
Set-Location deprem-hasar-haritasi
git fetch --tags
git switch --detach v0.1.0
gh release download v0.1.0 --dir output/indirilen
```

Arşivleri açmadan önce dosya adlarını ve özetleri doğrulayın.

```powershell
Get-Content output/indirilen/SHA256SUMS | ForEach-Object {
    if ($_ -notmatch '^([0-9a-f]{64})  ([a-zA-Z0-9_.-]+)$') { throw 'Geçersiz kayıt' }
    $expected = $Matches[1]
    $file = Join-Path output/indirilen $Matches[2]
    $actual = (Get-FileHash -LiteralPath $file -Algorithm SHA256 -ErrorAction Stop).Hash
    if ($actual -ne $expected) { throw "Doğrulama başarısız $file" }
}
```

Örneğin B modelini geri yüklemek için yeni bir hedef klasör kullanın.

```powershell
Expand-Archive -LiteralPath output/indirilen/fewshot_b-e5384860f7dc.zip -DestinationPath data/kosular
```

Model dizininde `best.pt`, `DONE`, `val13.json`, yapılandırma, kaynak notları ve ağırlığın
SHA-256 değeri bulunur. PyTorch ile açarken `map_location="cpu"` ve `weights_only=True`
kullanın. Parametreler `model` anahtarındadır. Ana koşunun dizin kimliği ile doğrulama
kaydının yapılandırma özeti farklıdır. Ana ağırlık iki few-shot yapılandırmasında kayıtlı
`model.init_sha256` ile doğrulanır.

[Örnek harita](../README.md#hızlı-başlangıç) için model gerekmiyor. Depodaki sonuçları
kontrol etmek için `uv run hasar readme --check` yeterli. Kilitleri taşımayın, eğitim veya
Türkiye değerlendirmesini tekrarlamayın.

## Sürüm hazırlama sırası

1. Git durumunu, uzak ana dalı ve kilit etiketlerini karşılaştır. CI sonucunu kontrol et.
2. README'deki MP4 ve GIF'i indirip özgün dosyaların SHA-256 değerleriyle karşılaştır.
3. Model paketlerini izin verilen dosyalardan hazırla. Her arşivi açıp ağırlığını CPU'da
   model tanımına karşı doğrula. Gerçek görüntüleri ve önbellekleri dışarıda tut.
4. Paketleri ve özet listesini taslak sürüme yükle. Ad, boyut ve SHA-256 eşleşmesini kontrol et.
5. Sürümü yayımla. İndirilen dosyaları tekrar doğrula. Özel dosyaların yedek durumunu
   ayrıca kontrol etmeden yerel kopyayı silme.
