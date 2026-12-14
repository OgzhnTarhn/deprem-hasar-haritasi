export const layers = {
  tahmin: 'Tahmin',
  etiket: 'Gerçek etiket',
  belirsizlik: 'Belirsizlik',
  once: 'Öncesi optik',
  sonra: 'Sonrası SAR',
} as const
export const labels = { saglam: 'Sağlam', hasarli: 'Hasarlı', yikik: 'Yıkık' }
export const github = 'https://github.com/OgzhnTarhn/deprem-hasar-haritasi'
export const copy = {
  event: '6 ŞUBAT 2023 · KAHRAMANMARAŞ DEPREMLERİ',
  intro:
    'Deprem öncesi uydu görüntüleriyle deprem sonrası radar verilerini karşılaştırın. Modelin hangi binalarda hasar öngördüğünü haritada inceleyin.',
  example: 'Görüntüler ve işaretler temsilîdir. Gerçek hasar durumunu göstermez.',
  radar:
    'Radar kendi sinyalini gönderir ve yüzeyden geri dönen yankıyı ölçer. Bu sayede gece ve bulutlu havada da görüntü alabiliriz.',
  sar: 'Sentetik açıklıklı radar (SAR) görüntüsünde parlaklık, sinyalin ne kadar güçlü döndüğünü gösterir. Bir binanın yönü de parlaklığını değiştirir. Bu yüzden tek başına koyu bir alan yıkım anlamına gelmez.',
  ratio:
    'Hasar oranı, bina olarak işaretlenen pikseller içinde hasarlı veya yıkık olanların payıdır. Bina sayısını vermez.',
  method:
    'Model önce 13 afetin verileriyle eğitildi. Ardından Türkiye’de ayrı tutulan bölgelerden az sayıda etiketli örnekle uyarlandı. Test kareleri eğitime girmedi. Aynı şehirdeki yakın bölgeler yine de birbirine benzeyebilir.',
  metric:
    'Her sınıf için tahminle etiketin kesiştiği alanı, ikisinin kapladığı toplam alana böldük. Arka plan, sağlam, hasarlı ve yıkık sınıflarının ortalaması mIoU puanını verir.',
  compare:
    'B, hasar sınıflarına daha çok ağırlık verir. A, tüm sınıfları eşit ağırlıkla kullanır. Ana modelin aynı karelerdeki kaydı, Türkiye’ye uyarlama ve ek eğitimin birlikte etkisini gösterir.',
  interval:
    'Şehir içindeki 2 km’lik blokları yeniden örnekleyerek %95 güven aralığı hesapladık. Farkın mutlak değeri 1 puanın altındaysa veya aralık sıfırı içeriyorsa sonuçları eşit kabul ediyoruz.',
  buildingNote: (count?: number) =>
    `Bina düzeyi F1 yalnızca bina etiketi bulunan ${count ? count + ' karede' : 'karelerde'} hesaplandı. F1 farkları için eşleştirilmiş güven aralığı hesaplanmadı.`,
  falseAlarm:
    'Model bu karede sağlam binaların bir kısmını yanlışlıkla yıkık olarak işaretledi; aynı karede kaçırılan hasar da bulunuyor.',
  missedCollapse: 'Referans etikette yoğun yıkım bulunuyor, ancak modelin tahmini daha düşük kaldı.',
  opacity: 'Maske opaklığı',
  nodata: 'Bina yok',
  themeLight: 'Açık temaya geç',
  themeDark: 'Koyu temaya geç',
}
