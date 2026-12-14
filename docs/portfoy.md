# Deprem Hasar Haritası

[Çevrimdışı sunum, tek sayfalık özet ve mülakat soruları](sunum.md)

[Proje](../README.md) · [Görsel mimari](proje-haritasi.md#bugünkü-veri-akışı) · [Deney kayıtları](bulgular.md)

## Türkçe özet

Depremden önce çekilmiş optik görüntü ile sonrasındaki radar görüntüsünü eşleştirerek bina
hasarını piksel düzeyinde haritaladım. Önce DamageFormer'ın Türkiye'yi eğitimde görmeden ne
kadar genelleyebildiğini ölçtüm. Ardından Türkiye'den ayrılmış etiketli bölgelerle uyarlama
yaptım. Hasar hatalarına daha yüksek ağırlık vermek özellikle yıkık sınıfında işe yaradı.
Ara hasarı ayırt etmek hâlâ zor. Harita, bu hataların nerede oluştuğunu incelemeyi sağlıyor.

## English summary

I paired pre-earthquake optical imagery with post-earthquake synthetic aperture radar (SAR)
to map building damage at pixel level. I evaluated DamageFormer on a held-out earthquake
in Türkiye, then ran a separate adaptation experiment using geographically separated areas
of the same event. Weighting errors on damaged and destroyed buildings improved detection
of destroyed structures most. Intermediate damage remained difficult to identify. The
interactive map lets readers inspect predictions alongside reference labels.

## CV

**Deprem Hasar Haritası · Python, PyTorch, TypeScript, Svelte, MapLibre**

- BRIGHT üzerinde olay bazlı veri ayrımı ve şehir katmanlı eşleştirilmiş blok bootstrap ile
  DamageFormer deneylerini değerlendirdim.
- Test tahminlerini kayıtlı karışıklık matrisleriyle doğrulayan bir aktarım hattı geliştirdim.
  İnteraktif haritada hata örneklerini, etiketleri ve belirsizliği karşılaştırılabilir hâle getirdim.

**Earthquake Damage Mapping · Python, PyTorch, TypeScript, Svelte, MapLibre**

- Evaluated DamageFormer on BRIGHT with event-level holdouts and paired block bootstrap
  intervals stratified by city.
- Built an export pipeline that checks predictions against saved confusion matrices and
  an interactive map for inspecting errors, reference labels and uncertainty.

## LinkedIn için taslak

Bir hasar modelinin ortalama puanı yükseldiğinde yıkılan binaları da daha iyi buluyor mu?

Deprem Hasar Haritası'nda bu soruyu sınıf bazında inceledim. Türkiye'yi eğitim dışında bıraktığım
deneyde kazancın büyük bölümü sağlam binalardan geldi. Ayrı bir deneyde, Türkiye'den sınırlı
etiketlerle uyarlama yaparken hasar hatalarına daha fazla ağırlık verdim. En belirgin iyileşme
bu kez yıkık sınıfındaydı. Kısmi hasar hâlâ zor bir problem.

Bu yüzden haritada tahminle referansı yan yana incelemeye, yanlış alarmları ve kaçırılan
yıkımları görmeye özellikle yer verdim. Araç araştırma amacı taşıyor. Bir yapının güvenli
olduğuna karar vermek için kullanılamaz.

[Kod, deney protokolü ve yerel demo](https://github.com/OgzhnTarhn/deprem-hasar-haritasi)
