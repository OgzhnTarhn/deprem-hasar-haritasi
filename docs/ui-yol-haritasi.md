# UI Yol Haritası

Bu belge, `web/` demo uygulamasının mevcut durumunu, yakın zamanda eklenen arayüz iyileştirmelerini ve önceliklendirilmiş UI geliştirme ile doğrulama iş listesini özetler.

---

## 1. Güncel Durum Özeti

### 1.1 Gerçek Test Verisi (`web/public/data/`)
Codex tarafından B modeli few-shot test çıktıları `web/public/data/` altına gerçek veri paketi olarak kaydedilmiştir (`manifest.json` ve `tiles.geojson`):

- **Başlık Skoru:** `48,68` `[FS-EVENT mIoU]` (%95 eşleştirilmiş blok bootstrap güven aralığı: `46,29 – 50,98`)
- **Sınıf IoU'ları:** Sağlam `76,35` · Hasarlı `3,24` · Yıkık `21,45`
- **Bina Düzeyi Gözlem:** `43,71` `[FS-EVENT bina-makro-F1]` (`62.636` bina, `3.951` kaçırılan; Sağlam `94,20`, Hasarlı `4,44`, Yıkık `32,48`)
- **Kapsam:** `641` kilitli test karesi, `7` şehir:
  - Adıyaman (`118` kare, `50,02` mIoU)
  - Antakya (`68` kare, `44,11` mIoU — öne çıkan şehir)
  - Gaziantep (`102` kare, `45,19` mIoU)
  - Kahramanmaraş (`76` kare, `50,00` mIoU)
  - Malatya (`95` kare, `43,37` mIoU — en zor şehir)
  - Osmaniye (`108` kare, `43,68` mIoU)
  - İslahiye (`74` kare, `48,11` mIoU)

### 1.2 Önceki Arayüz İyileştirmeleri (GPT / Codex — Uncommitted)
Mevcut çalışma ağacındaki 6 dosyada aşağıdaki temel iyileştirmeler yapılmıştır:

- [Compare.svelte](../web/src/Compare.svelte): `Sonra ·` etiketinde vurgu hiyerarşisi düzeltildi (`<b>Sonra · </b>{caption}`).
- [Explore.svelte](../web/src/Explore.svelte): Üst çubukta "Genel bakış" / "B modeli" başlığı eklendi; yan panelde `map-metrics` açılır özeti, şehir/model bağlam başlığı ve `hasar_orani` azalan sıralama seçeneği getirildi.
- [LayerPicker.svelte](../web/src/LayerPicker.svelte): Keşif konsolu için 6 sütunlu `.all` ızgara yerleşimi (üstte 3, altta 2 katman) ve tam ekran diyalogda yatay hizalama eklendi.
- [Story.svelte](../web/src/Story.svelte): Tam ekran önizleme kapatıldığında desteklenmeyen katmanların güvenli biçimde `'tahmin'`e dönmesi sağlandı.
- [Viewer.svelte](../web/src/Viewer.svelte): Tam ekran pencerede `all` katman seçicisi ve `once`/`sonra` tekil görüntü desteği eklendi.
- [explore.css](../web/src/styles/explore.css): Üst çubuk ve şehir çiplerinde `--wash`/`--accent` etkin durumu, `.model-name`, `.map-metrics` ve masaüstü `.drawer .compare` boyutlandırması güncellendi.

---

## 2. Önceliklendirilmiş UI İşleri ve Dalga Planı

### Dalga 1 — Çekirdek Tema, Veri Yardımcıları ve Harita Katmanı (Tamamlandı)

#### P0 — Kritik Altyapı ve Harita Algısı
- [x] **Tema Kalıcılığı ve Erken Başlatma** — [web/src/theme.ts](../web/src/theme.ts), [web/src/main.ts](../web/src/main.ts)
  - **Gerekçe:** Kullanıcının açık/koyu tema seçiminin oturumlar ve modlar arasında kaybolmaması ve ilk boyamada yanlış tema flaşı (FOUC) oluşmaması.
  - **Kabul Kriteri:** `Theme`, `getTheme`, `applyTheme`, `initTheme` (`localStorage` + `prefers-color-scheme`, güvenli `try/catch`, `meta[name="theme-color"]` `#faf8f4`/`#191816`, `themechange` olayı) dışa aktarıldı ve `main.ts` içinde montaj öncesinde `initTheme()` çağrıldı.

- [x] **Koyu Tema Belirteçleri, Semantik Stiller ve İkonlar** — [web/src/styles/tokens.css](../web/src/styles/tokens.css), [web/src/styles/base.css](../web/src/styles/base.css), [web/src/Icon.svelte](../web/src/Icon.svelte)
  - **Gerekçe:** Açık/koyu tema kontrast eşitliği, klavye kısayolları için `<kbd>` görünürlüğü ve tema/opaklık düğmeleri için ikon desteği.
  - **Kabul Kriteri:** `tokens.css` içine `--nodata` (`#b8b8b8` / koyuda `#6b655e`), koyuda `--low: #3a342c` ve `--shadow` eklendi; `base.css` içine `<kbd>`, `.badge`/`.tag-pill` ve `select` odak/hover stilleri eklendi; `Icon.svelte` mevcut yolları koruyarak `sun`, `moon`, `eye`, `eyeOff` ikonlarını ekledi.

- [x] **Sıralama, Fark, Piksel Payı Yardımcıları, İçerik ve Bileşenler** — [web/src/data.ts](../web/src/data.ts), [web/src/data.test.ts](../web/src/data.test.ts), [web/src/content/tr.ts](../web/src/content/tr.ts), [web/src/Score.svelte](../web/src/Score.svelte), [web/src/Legend.svelte](../web/src/Legend.svelte), [web/src/LayerPicker.svelte](../web/src/LayerPicker.svelte)
  - **Gerekçe:** Hasar ve tahmin–etiket farkına göre sıralama, şehir vs. tüm test bölgesi metrik ayrımı ve belirsizlik katmanı ölçek okuması.
  - **Kabul Kriteri:** `SortOrder`, `damageDelta`, `sortTiles`, `pixelShares`, `signed` ve genişletilmiş `Score.bina` alanları eklendi (`data.test.ts` içinde 4/4 birim testi geçti); `tr.ts` metinleri tamamlandı; `Score` isteğe bağlı `city` prop'unu, `Legend` belirsizlik gradyan çubuğunu, `LayerPicker` ise `.all` ızgarasını koruyarak `subset` prop'unu destekledi.

- [x] **Gerçek Dağılıma Uygun Parçalı Renk Rampası, Hover İpucu, Seçim Halesi ve Harita Cilası** — [web/src/map.ts](../web/src/map.ts), [web/src/MapView.svelte](../web/src/MapView.svelte)
  - **Gerekçe:** Gerçek veride hasar oranının `%0–%35` bandında yoğunlaşması nedeniyle düşük hasar farklarının görünür kılınması; karanlık/parlak görüntü üzerinde seçim sınırının seçilebilmesi; panel açılıp kapanırken kameranın zıplamaması ve koyu tema uyumu.
  - **Kabul Kriteri:** `areas` `fill-color` `<0` (`--nodata`), `0` (`--low`), `0.15` (`#f0c475`), `0.30` (`palet.hasarli`), `0.60` (`palet.yikik`) duraklarına güncellendi; `.ramp` üzerinde `%0`, `%15`, `%30`, `%60+` işaretleri ve `Bina yok` göstergesi eklendi; `hover-outline` + tıklamayı engellemeyen `.hover-tip` eklendi; `selection-halo` beyaz dış halesi eklendi; `maskOpacity` (`0.72` varsayılan) ile canlı `raster-opacity` güncellemesi sağlandı; `ResizeObserver` yalnızca `map.resize()` ve `layoutCities()` çağırır hâle getirildi; `MutationObserver` ile `data-theme` izlenip OpenFreeMap `positron` üzerinde poligon/etiket renkleri güncellendi.

---

### Dalga 2 — Hikâye Akışı ve Keşif Konsolu (`story-ui` & `explore-ui`) (Tamamlandı)

#### P1 — Yüksek Kullanıcı Deneyimi Etkisi
- [x] **Hikâye Akışı, Karşılaştırma Sürgüsü ve Tam Ekran İnceleyici** — [web/src/Story.svelte](../web/src/Story.svelte), [web/src/styles/story.css](../web/src/styles/story.css), [web/src/Compare.svelte](../web/src/Compare.svelte), [web/src/Viewer.svelte](../web/src/Viewer.svelte)
  - **Gerekçe:** Açılışta bilimsel şeffaflık (`[FS-EVENT mIoU]` + `%95` aralık), tema geçişinin kalıcı ve senkron olması, kaydırmalı anlatımda konum hissi, hata kartlarında oran/açıklama dürüstlüğü ve tam ekranda kesintisiz kare gezintisi.
  - **Kabul Kriteri:**
    - `Story.svelte` üst çubuğunda `sun`/`moon` tema düğmesi bulunur, `themechange` olayı ve altbilgi `<select>` kontrolüyle senkron çalışır; `.top` sütunları `320px/390px/1280px` kırılımlarında taşmaz.
    - Açılış `.facts` alanında `data.sonuc` verisinden `[FS-EVENT mIoU]` rozeti ve `%95 aralık` gösterilir.
    - `Şehirleri keşfet` kartlarında şehir mIoU rozeti (`{number(item.miou_pct)} mIoU`) yer alır; `.cities` bölümünde adım sayacı (`01 / 03`..), etkin adım vurgusu (`.current`) ve tıklanarak odağa alma çalışır.
    - `Bir kare, iki görüntü` bölümünde `subset={['tahmin', 'etiket', 'belirsizlik']}` kullanılır; tam ekran kapanınca bu üçü dışındaki katmanlar `'tahmin'`e döner.
    - `Nerede yanılıyor?` kartlarında tahmin/etiket hasar oranları ile `falseAlarm`/`missedCollapse` açıklamaları; `Nasıl ölçtük?` içinde dinamik `data.sonuc.bina` (makro F1, değerlendirilen/kaçırılan bina, sınıf F1'leri, `buildingNote`) gösterilir (`falseAlarm` metni doğrulama bulgusuyla `%26,29` vs `%30,09` sayılarıyla tutarlı hâle getirildi).
    - `Compare.svelte` `.tags` ve `.divider` için `pointer-events: none`, `maskOpacity` (`0.72`) ve mantıksal CSS (`inset-inline-*`) kullanır.
    - `Viewer.svelte` isteğe bağlı `onMove`, `position`, `total` ile önceki/sonraki kare gezinmesini, tekil görüntüde katman etiketini ve backdrop tıklamasıyla kapatmayı destekler.

- [x] **Keşif Konsolu Ergonomisi ve Bilgi Mimarisi** — [web/src/Explore.svelte](../web/src/Explore.svelte), [web/src/styles/explore.css](../web/src/styles/explore.css)
  - **Gerekçe:** Masaüstünde kare çekmecesi açıkken aktif katman lejantının görselin yanında görünür kalması, listenin varsayılan olarak yüksek hasarlı kareleri öne çıkarması, maske opaklığının ayarlanabilmesi ve çekmecede sınıf dağılımı + tahmin–etiket farkının okunması.
  - **Kabul Kriteri:**
    - Varsayılan sıralama `damage` olur; `diff` (tahmin–etiket farkı) ve `id` seçenekleri eklenir; `.list-heading select` görünür kenarlık/odak halkası ve `min-block-size: var(--hit)` alır.
    - Üst çubukta `sun`/`moon` tema düğmesi yer alır; `.cities-nav a` dokunma hedefi `min-block-size: var(--hit)` (`44px`) ile mobil uyumludur; masaüstünde `.map-title` erişilebilir gizleme kurallarını (`overflow: hidden; inline-size: 1px; block-size: 1px`) içerir.
    - `.map-metrics` özeti `[FS-EVENT mIoU]` rozeti taşır ve içinde `Score {data} bars city={chosen.city}` ile şehir vs. genel test ayrımı yapılır.
    - Katmanlar panelinde `tahmin`/`etiket` için `maskOpacity` (`0–%100`, `step="0.01"`) sürgüsü ve hızlı aç/kapa düğmesi (`0 ↔ 0.72`) bulunur; `MapView` ve `Compare` bileşenlerine aktarılır.
    - Sağ `.drawer` içinde `Legend` hem masaüstünde hem mobilde her zaman görünür; `pixelShares` 3 parçalı yığılmış sınıf çubuğu ve `damageDelta` + `signed` ile `Fark (Tahmin − Etiket)` satırı gösterilir; `.single button` yüksek kontrastlı koyu ikon stili alır.
    - `hasFilters` aktif değilken `Sıfırla` devre dışı/sadeleşir; "Daha fazla göster" düğmesi kalan kare sayısını yazar; `order === 'diff'` iken listede imzalı fark gösterilir.
    - `T`, `E`, `B`, `O`, `S`, `M`, `F`, `←`, `→`, `Esc` kısayolları çalışır ve `<kbd>` etiketleriyle belgelenir; `Viewer`a `onMove`, `position`, `total` aktarılır; `explore.css` mantıksal CSS (`inset-inline-*`, `border-inline-*`, `float: inline-end`) kullanır.

---

### Dalga 3 — Tam Doğrulama ve Canlı Tarayıcı Denetimi (Tamamlandı)

#### P2 — Kalite Kapıları ve Görsel/Etkileşim Kontrolü
- [x] **Statik Tip, Birim Test ve Derleme Kapıları**
  - **Kabul Kriteri:**
    - `cd web; npm run check` (`svelte-check`) sıfır hata/uyarı ile geçti (`0 errors and 0 warnings`).
    - `cd web; npm test` (`vitest`) tüm testleri geçirdi (`1 passed`, `4 passed (4)` in `src/data.test.ts`).
    - `cd web; npm run build` (sahte/fixture paket) ve `cd web; npm run build:real` (`vite build --mode real`, gerçek `public/data/`) hatasız tamamlandı (`260.06 kB` ve `260.11 kB` birleşik JS gzip `<= 350 KB`).
    - `uv run pytest -q tests/test_web_export.py tests/test_report_readme.py` Python test paketi geçti (`37 passed`).

- [x] **Canlı Tarayıcı Görsel ve Etkileşim Doğrulaması**
  - **Kabul Kriteri:**
    - Masaüstü (`1280×800`, açık ve koyu tema) ve mobil (`390×844`, açık tema) görünümlerinde Hikâye, Keşif Konsolu, Karşılaştırma sürgüsü ve Tam Ekran inceleyici canlı kontrol edildi.
    - Yatay taşma olmadığı (`overflow: false`, `scrollWidth === clientWidth`), tüm denetlenen dokunma hedeflerinin `>= 44×44px` olduğu (`smallTargets: []`), klavye kısayolları ile odak/tema kalıcılığının doğru çalıştığı ve konsol/sayfa hatası bulunmadığı (`consoleErrors: []`, `exceptions: []`) doğrulandı.

---

## 3. Doğrulama Özeti

- **Dalga 1 Ön Kontrolleri (13 Aralık 2026):**
  - `theme-core`: `cd web; npm run check; npm test` → `svelte-check` `0 errors, 0 warnings`; `vitest` `4/4` test geçti (`web/src/data.test.ts`).
  - `map-ui`: `cd web; npm run check` → `svelte-check` `0 errors, 0 warnings`.
- **Dalga 2 ve Doğrulama Sonrası Düzeltmeler (13 Aralık 2026):**
  - `explore-ui` (#12, #17): `Explore.svelte` ve `explore.css` tamamlandı; doğrulama bulgusu üzerine `.cities-nav a`, `.list-heading select` ve `.opacity-control input[type='range']` için `min-block-size: var(--hit)` (`44px`), `#mask-opacity` için `step="0.01"` uygulandı; `svelte-check` `0 errors, 0 warnings`.
  - `story-ui` (#13): `Story.svelte`, `story.css`, `Compare.svelte`, `Viewer.svelte` tamamlandı; `svelte-check` `0 errors, 0 warnings`.
  - `theme-core` (#16): `web/src/content/tr.ts` içindeki `copy.falseAlarm` metni gerçek kare oranlarıyla (`%26,29` vs `%30,09`) tutarlı olacak biçimde güncellendi; `svelte-check` `0 errors, 0 warnings`, `vitest` `4/4` geçti.
- **Dalga 3 Tam Doğrulama Kapısı (`verifier` #18 — 13 Aralık 2026):**
  - **Kaldırılan geçici klasör kontrolü:** `Test-Path c:\deprem-hasar-haritasi\.agents\skills\human-computer-interaction` → `False`.
  - **Tip ve birim testler (`cd web; npm run check; npm test`):** `svelte-check` `0 errors and 0 warnings`; `vitest` `4 passed (4)` (`src/data.test.ts`).
  - **Üretim derlemeleri (`cd web; npm run build; npm run build:real`):**
    - `npm run build` (fixture): `index-*.js` `103.40 kB` (`gzip: 39.11 kB`), `map-*.js` `810.41 kB` (`gzip: 220.95 kB`), toplam JS gzip `260.06 kB <= 350 KB`.
    - `npm run build:real` (gerçek veri): `index-*.js` `103.52 kB` (`gzip: 39.16 kB`), `map-*.js` `810.41 kB` (`gzip: 220.95 kB`), toplam JS gzip `260.11 kB <= 350 KB`.
  - **Python testleri (`uv run pytest -q tests/test_web_export.py tests/test_report_readme.py`):** `37 passed`.
  - **Canlı Chrome CDP doğrulaması (`vite --mode real`, geçici sunucu kapatıldı, `consoleErrors: []`, `exceptions: []`):**
    - Masaüstü (`1280×800`, Açık & Koyu): Hikâye açılış `[FS-EVENT mIoU]` + `%95 aralık 46,29 – 50,98`, 7 şehir mIoU kartı, `01 / 03`–`03 / 03` kaydırma adımları, `Belirsizlik` katmanı, hata oranları + tutarlı `falseAlarm`/`missedCollapse` açıklamaları, bina düzeyi F1 (`43,71 [FS-EVENT bina-makro-F1]`, `62.636` değerlendirilen, `3.951` kaçırılan, `94,20`/`4,44`/`32,48`) ve yeniden yükleme sonrası koyu tema kalıcılığı (`data-theme="dark"`, `localStorage.theme="dark"`).
    - Keşif Konsolu (`#kesfet` & `#kesfet/Antakya`): varsayılan `damage` sıralaması (`%68,43` ilk sırada), 3 sıralama seçeneği (`damage`, `diff`, `id`), parçalı rampa (`%0`, `%15`, `%30`, `%60+`) + `Bina yok`, `48,68 Test mIoU` vs `44,11 Şehir mIoU` (`Antakya · 68 test karesi`), fare ipucu (`Antakya · Kare 1027`), kare çekmecesi (`Kare 1029`: lejant, yığılmış sınıf çubuğu `%31,57`/`%8,99`/`%59,43`, `Fark -16,88 puan`, opaklık `0.72` + `M` geçişi), tam ekran `Viewer` önceki/sonraki (`1 / 68` ↔ `2 / 68`) ve koyu tema uyumu.
    - Mobil (`390×844`, Açık): Hikâye ve Keşif Konsolu yatay taşma yok (`scrollWidth === clientWidth = 390`), tüm kontrol edilen dokunma hedefleri `>= 44px` (`smallTargets: []`), filtre paneli ve kare çekmecesi sorunsuz açılıp kapandı.
