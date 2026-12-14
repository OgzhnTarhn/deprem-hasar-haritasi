# Deprem Hasar Haritası · Canlı sunum

**Ana soru** — Ortalama puan yükseldiğinde model gerçekten daha fazla hasarı ayırt edebiliyor mu?

[Sunum dosyasını üretme](#çevrimdışı-sunum) · [Deney kayıtları](bulgular.md) · [Mimari](proje-haritasi.md#bugünkü-veri-akışı)

## Açılış

Bir mahallede sağlam binaları daha iyi bulmak, ortalama başarıyı artırabilir.
Aynı model, yıkılmış binaları hâlâ gözden kaçırabilir. Bu yüzden önce ortalama iyileşmeyi hangi sınıfın sağladığına baktım.

*Ekranda optik görüntüyle radarı karşılaştırın. Solda yapıların deprem öncesi konumlarını,
sağda radarın yüzeylerden aldığı yankıyı gösterin. Temsili örnek kullandığınızı söyleyin.*

## Yeni bir afette genelleme

DamageFormer'a afet öncesi optik görüntüyü ve afet sonrası radarı birlikte verdim.
Türkiye'yi eğitim ve model seçiminin dışında tuttum. Hazır modelle aynı koşullarda
karşılaştırınca genel puan yükseldi. Sınıflara ayırdığımda en büyük kazancın sağlam
binalarda olduğunu gördüm. Radar parlaklığını eğitim sırasında değiştiren varyant da
önceden belirlediğimiz kurala göre ana modelle eşit çıktı.

*Zero-shot farkının güven aralığını gösterin. Ardından tek başına ortalamanın gizlediği
sınıf farklarını anlatın.*

## Yerel etiketlerin olduğu senaryo

Bu kez aynı depremin bir bölümünde etiketimiz olduğunu varsaydım. Uyarlama ve test bölgeleri
arasına tampon bıraktım. Her iki model aynı veriyi gördü. B kolunda hasarlı ve yıkık
piksellerdeki hatalara daha fazla ağırlık verdim. B'nin en büyük kazanımı yıkık sınıfındaydı.
Kısmi hasarı ayırmak ise iki model için de zordu.

*Sunumda A ile B arasında geçiş yapın. Yıkık ve hasarlı sınıflarını ayrı gösterin.
Tam Türkiye puanını uyarlama testi puanından çıkarmayın.*

## Harita gösterimi ve kapanış

*Videoyu oynatın veya [yerel haritada](../README.md#hızlı-başlangıç) bir kare seçin.
Tahmin ve etiket sürgüsünü hareket ettirin. Aynı çatının iki tarafındaki renkleri karşılaştırın.*

Bu görünümdeki oran, bina olarak işaretlenmiş piksellerin ne kadarının hasarlı veya yıkık
olduğunu söylüyor. Yapı adedi, hasar tespiti ve oturulabilirlik ayrı sorular.
Bu araçla bir analist hatanın nerede olduğunu inceleyebilir. Bir binaya girilip girilemeyeceğine
karar veremez. Sonraki araştırma sorum, kısmi hasar hatalarının ne kadarının radar geometrisiyle
ilişkili olduğu olurdu.

## Mülakatta gelebilecek sorular

**Neden yalnız optik görüntü kullanmadın?** Radar gece ve bulut altında ölçüm yapabilir.
Ancak bina yönü, gölge ve bindirme parlaklığı değiştirir. Tek bir koyu alan yıkımı kanıtlamaz.

**Piksel doğruluğu neden yeterli değil?** Arka plan geniş yer kaplar. Sınıf başına IoU,
her sınıfı kendi birleşim alanıyla değerlendirir. mIoU sınıfları eşit ağırlıklandırır.
Bina düzeyindeki hatayı ayrıca makro F1 ile inceledim.

**Test sızıntısını nasıl önledin?** Ana deneyde Türkiye eğitim, doğrulama ve seçim dışında kaldı.
Few-shot deneyinde yalnız uyarlama listesi eğitime girdi. Protokol, erişim kontrolleri ve kilitli
bölme bu ayrımı korudu. Aynı şehir içindeki mekânsal benzerlik yine de bir sınırlama.

**Neden eşleştirilmiş blok bootstrap?** Komşu kareler bağımlı olabilir. Aynı şehirlerden aynı
blokları birlikte yeniden örneklemek, iki modelin aynı bölgelerdeki farkını ölçer. Aralıklar farklı
eğitim tohumlarından kaynaklanan değişimi kapsamaz.

**B ile ana modelin farkı yalnız ağırlıklandırmadan mı geliyor?** Hayır. Yerel etiketler ve
ek eğitim de değişti. Ağırlıklandırmanın etkisini ayıran karşılaştırma B ile A arasındadır.

**Y2 gerçek bir ekibin performansını ölçüyor mu?** Yalnız erişilebilen örneklerde,
incelenen binaların hatasız düzeltildiğini varsayan bir simülasyon. Gerçek inceleme süreleri ölçülmedi.

**Haritada model ne zaman çalışıyor?** Tarayıcı yalnız kayıtlı tahminleri gösterir.
Aktarım sırasında her tahmini test matrisine karşı kontrol ettim. Model yüklemeye gerek yok.

## Çevrimdışı sunum

Proje kökünde `python scripts/sunum.py` çalıştırın ve `output/sunum.html` dosyasını açın.
A ve B düğmeleri sınıf puanlarını değiştirir. Yazdırma görünümü tek sayfalık özettir.
[Depodaki demo videosu](../docs/gorseller/harita-demo.mp4) dosyaya gömülür. Video yoksa temsili ekran görüntüsü kullanılır.
Sunum yereldir. Model çalıştırmaz ve dışarıya veri göndermez.
