<script lang="ts">
  import { onMount } from 'svelte'
  import { image, route, number, percent, shortId, storySrcset, type Bundle, type Layer, type Tile } from './data'
  import { copy, github, labels } from './content/tr'
  import { getTheme, applyTheme, type Theme } from './theme'
  import Compare from './Compare.svelte'
  import Viewer from './Viewer.svelte'
  import LayerPicker from './LayerPicker.svelte'
  import Legend from './Legend.svelte'
  import Icon from './Icon.svelte'
  import Score from './Score.svelte'
  import MapView from './MapView.svelte'
  import './styles/story.css'

  let { data }: { data: Bundle } = $props()
  const getTile = (name: string) => data.tiles.find((t) => t.properties.ad === name)!
  const hero = $derived(getTile(data.sahneler.kare))
  let layer = $state<Layer>('tahmin')
  let theme = $state<Theme>(getTheme())
  let viewerTile = $state.raw<Tile>()
  let comparison = $state(false)
  let menu = $state(false)
  let active = $state('hikaye')
  let cityIndex = $state(0)
  let citySteps = $derived([
    undefined,
    data.sahneler.sehir,
    ...(data.sahneler.zor ? [data.sahneler.zor] : []),
  ])
  let city = $derived(citySteps[cityIndex])
  let visible = $derived(data.tiles.filter((t) => !city || t.properties.sehir === city))
  const links = [
    ['hikaye', 'Genel bakış'],
    ['sehirler', 'Şehirler'],
    ['sonuclar', 'Sonuçlar'],
    ['yontem', 'Yöntem'],
  ]
  const samples = $derived([
    [data.sahneler.yanlis, 'Yanlış alarm', copy.falseAlarm],
    [data.sahneler.kacan, 'Kaçırılan yıkım', copy.missedCollapse],
  ] as const)
  let trigger: HTMLButtonElement
  onMount(() => {
    theme = getTheme()
    const syncTheme = (e: Event) => {
      const next = (e as CustomEvent<Theme>).detail
      theme = next === 'dark' || next === 'light' ? next : getTheme()
    }
    window.addEventListener('themechange', syncTheme)
    const scenes = new IntersectionObserver(
      (entries) => {
        for (const e of entries)
          if (e.isIntersecting) cityIndex = Number(e.target.getAttribute('data-scene'))
      },
      { rootMargin: matchMedia('(max-width:850px)').matches ? '-68% 0px -20% 0px' : '-42% 0px -42% 0px' },
    )
    const chapters = new IntersectionObserver(
      (entries) => {
        for (const e of entries) if (e.isIntersecting) active = e.target.getAttribute('data-section')!
      },
      { rootMargin: '-20% 0px -70% 0px' },
    )
    document.querySelectorAll('[data-scene]').forEach((el) => scenes.observe(el))
    document.querySelectorAll('[data-section]').forEach((el) => chapters.observe(el))
    return () => {
      window.removeEventListener('themechange', syncTheme)
      scenes.disconnect()
      chapters.disconnect()
    }
  })
  function key(e: KeyboardEvent) {
    if (e.key === 'Escape' && menu) {
      menu = false
      trigger.focus()
    }
  }
</script>

<svelte:window onkeydown={key} />
<svelte:head>
  <title>Deprem Hasar Haritası · 6 Şubat 2023</title>
</svelte:head>
<a class="skip" href="#hikaye">İçeriğe atla</a>
<header class="mast">
  <div class="wrap top">
    <a class="brand" href="#hikaye" onclick={() => (menu = false)}
      ><Icon name="radar" size={33} />Deprem Hasar Haritası</a
    >
    <button
      class="icon menu"
      bind:this={trigger}
      aria-label="Bölümler"
      aria-expanded={menu}
      aria-controls="chapters"
      onclick={() => (menu = !menu)}><Icon name={menu ? 'close' : 'menu'} /></button
    >
    <nav id="chapters" class:open={menu} aria-label="Bölümler">
      {#each links as [id, text]}<a
          href={'#' + id}
          aria-current={active === id ? 'location' : undefined}
          onclick={() => (menu = false)}>{text}</a
        >{/each}
    </nav>
    <div class="top-actions">
      <button
        type="button"
        class="icon theme-toggle"
        aria-label={theme === 'dark' ? copy.themeLight : copy.themeDark}
        title={theme === 'dark' ? copy.themeLight : copy.themeDark}
        onclick={() => applyTheme(theme === 'dark' ? 'light' : 'dark')}
      >
        <Icon name={theme === 'dark' ? 'sun' : 'moon'} size={18} />
      </button>
      <a class="action" href="#kesfet"
        ><Icon name="map" size={18} /><span>Haritayı keşfet</span><span class="brief">Keşfet</span></a
      >
    </div>
  </div>
</header>
<main id="hikaye" tabindex="-1">
  <section class="hero-section wrap" data-section="hikaye">
    <div class="lead">
      <div class="eyebrow">{copy.event}</div>
      <h1>Depremin izini<br /><em>radarla</em> sürmek</h1>
      <p>{copy.intro}</p>
      <div class="facts">
        <div class="fact"><b>{data.sehirler.length}</b><span>şehir</span></div>
        <div class="fact">
          <b>{data.tiles.length}</b><span>{data.ornek ? 'örnek kare' : 'test karesi'}</span>
        </div>
        {#if data.sonuc}
          <div class="fact fact-metric">
            <div class="fact-head">
              <b>{number(data.sonuc.miou_pct)}</b>
              <span class="mono badge">{data.sonuc.metric_tag}</span>
            </div>
            <span>B modeli · %95 aralık {number(data.sonuc.ci_low_pct)} – {number(data.sonuc.ci_high_pct)}</span>
          </div>
        {:else}
          <div class="fact note"><Icon name="info" size={15} /><span>Temsilî veri</span></div>
        {/if}
      </div>
      <div class="hero-links">
        <a class="action" href={route(hero.properties.sehir, hero)}>Kareyi haritada aç <Icon name="arrow" size={19} /></a>
        <a class="read" href="#radar">Neden radar? <Icon name="down" size={17} /></a>
      </div>
    </div>
    <figure class="hero-media">
      <Compare
        tile={hero}
        hero
        expand={() => {
          layer = 'tahmin'
          viewerTile = hero
        }}
      />
      <figcaption class="between">
        <span class="inline"
          ><Icon name="pin" size={16} />{hero.properties.sehir} · Kare {shortId(hero)}</span
        >
        <Legend {data} />
      </figcaption>
    </figure>
  </section>
  <section class="section wrap" id="radar" data-section="hikaye">
    <div class="section-intro">
      <h2>Neden radar?</h2>
      <div class="stack">
        <p>{copy.radar}</p>
        <p>{copy.sar}</p>
      </div>
    </div>
    <div class="pair">
      {#each ['once', 'sonra'] as side}
        <figure>
          <img
            loading="lazy"
            src={image(hero, side === 'once' ? 'once' : 'sonra')}
            srcset={storySrcset(hero, side === 'once' ? 'once' : 'sonra')}
            sizes="(max-width: 600px) 45vw, 520px"
            alt={hero.properties.sehir +
              ' ' +
              shortId(hero) +
              (side === 'once' ? ' optik görüntüsü' : ' radar görüntüsü')}
          />
          <figcaption>
            {side === 'once' ? 'Deprem öncesi · Optik' : 'Deprem sonrası · SAR'}
            {data.ornek ? ' (örnek)' : ''}
          </figcaption>
        </figure>
      {/each}
    </div>
  </section>
  <section class="city-index wrap" id="sehirler" data-section="sehirler" aria-label="Şehir seçimi">
    <h2>Şehirleri keşfet</h2>
    <p class="city-intro">
      {data.ornek
        ? copy.example
        : 'mIoU, şehirdeki tahminlerin referans etiketlerle ne kadar örtüştüğünü gösterir.'}
    </p>
    <div class="city-grid">
      {#each data.sehirler as item}
        {@const preview = data.tiles.filter((t) => t.properties.sehir === item.ad)
          .sort((a,b) => b.properties.piksel.yikik - a.properties.piksel.yikik)[0]}
        <a href={route(item.ad)}>
          <img loading="lazy" alt="" src={image(preview, 'kucuk')} />
          <strong class="city-name">{item.ad}</strong>
          <div class="city-meta">
            <small>{item.adet} kare</small>
            {#if item.miou_pct != null}
              <span class="city-miou">{number(item.miou_pct)} mIoU</span>
            {/if}
          </div>
          <Icon name="arrow" size={19} />
        </a>
      {/each}
      <a class="all-tiles" href="#kesfet">
        <span class="map-symbol"><Icon name="map" size={38} /></span>
        <strong class="city-name">Tüm kareler</strong>
        <div class="city-meta">{data.sehirler.length} şehir · {data.tiles.length} {data.ornek ? 'örnek kare' : 'test karesi'}</div>
        <Icon name="arrow" size={19} />
      </a>
    </div>
  </section>
  <section class="cities wrap" data-section="sehirler" aria-label="Şehirler">
    <div class="map-sticky"><MapView {data} tiles={visible} {city} compact /></div>
    <div>
      {#each citySteps as name, i}
        {@const item = data.sehirler.find((c) => c.ad === name)}
        <article class="chapter" class:current={cityIndex === i} data-scene={i}>
          <button
            type="button"
            class="chapter-step"
            aria-pressed={cityIndex === i}
            aria-describedby={'scene-' + i}
            title={`${name || 'Tüm şehirler'} adımını haritada göster`}
            onclick={() => (cityIndex = i)}
          >
            <span class="step-count mono"
              >{String(i + 1).padStart(2, '0')} / {String(citySteps.length).padStart(2, '0')}</span
            >
            <span class="eyebrow">
              {data.ornek
                ? 'ÖRNEK VERİ'
                : i === 0
                  ? 'TEST BÖLGESİ'
                  : i === 1
                    ? 'YIKIMIN YOĞUNLAŞTIĞI ŞEHİR'
                    : 'MODELİN EN ÇOK ZORLANDIĞI ŞEHİR'}
            </span>
          </button>
          <h2 id={'scene-' + i}>{name || 'Şehirlere yakından bakın'}</h2>
          {#if item}
            <p>
              {item.adet}
              {data.ornek ? 'örnek' : 'test'} karesini haritada inceleyebilirsiniz. Daha koyu karelerde tahmini
              hasar oranı daha yüksektir.
            </p>
            {#if item.miou_pct != null}
              <h3>{number(item.miou_pct)} <span class="mono">[FS-EVENT mIoU]</span></h3>
              <p>
                {i === 1
                  ? 'Gerçek etikette en fazla yıkık piksel bu şehirde.'
                  : 'En az 30 test karesi olan şehirler arasında en düşük puan burada.'}
              </p>
            {/if}
          {:else}
            <p>{copy.ratio}</p>
            {#if data.ornek}<p>{copy.example}</p>{/if}
          {/if}
          <a href={route(name)}>{name ? name + ' haritası' : 'Tüm şehirler'} <Icon name="arrow" /></a>
        </article>
      {/each}
    </div>
  </section>
  <section class="section wrap" data-section="sehirler">
    <div class="between">
      <h2>Bir kare, iki görüntü</h2>
      <LayerPicker bind:layer subset={['tahmin', 'etiket', 'belirsizlik']} />
    </div>
    <div class="between">
      <p>Çizgiyi sürükleyin veya ok tuşlarını kullanın. Sağda seçtiğiniz katmanı göreceksiniz.</p>
      <Legend {data} {layer} />
    </div>
    <div class="wide"><Compare tile={hero} {layer} expand={() => (viewerTile = hero)} /></div>
  </section>
  <section class="section wrap" id="sonuclar" data-section="sonuclar">
    <div class="section-intro">
      <div class="stack">
        <div class="eyebrow">{data.ornek ? 'Örnek veri' : 'DamageFormer · B modeli'}</div>
        <h2>Nerede yanılıyor?</h2>
        {#if data.sonuc}<Score {data} />{/if}
      </div>
      <div class="stack">
        <p>{data.ornek ? copy.example : 'B modeli en iyi sağlam binaları ayırt etti. En düşük puanı hasarlı sınıfında aldı. Aşağıdaki iki karede yıkım tahminini referans etiketle karşılaştırabilirsiniz.'}</p>
        <Score {data} bars onlyBars />
      </div>
    </div>
    <div class="pair errors">
      {#each samples as [name, title, note]}
        {@const tile = getTile(name)}
        <article class="stack error-card">
          <h3>{title}</h3>
          <p class="error-note">{note}</p>
          <div class="error-metrics">
            <div>
              <span class="meta">Tahmin</span>
              <strong>{percent(tile.properties.hasar_orani)}</strong>
            </div>
            <div>
              <span class="meta">Gerçek etiket</span>
              <strong>{percent(tile.properties.etiket_hasar_orani)}</strong>
            </div>
          </div>
          <div class="masks">
            {#each ['tahmin', 'etiket'] as kind}
              {@const caption = kind === 'tahmin' ? 'Tahmin' : 'Gerçek etiket'}
              <figure>
                <div>
                  <img loading="lazy" src={image(tile, 'once')} alt={name + ' optik'} /><img
                    loading="lazy"
                    src={image(tile, kind === 'tahmin' ? 'tahmin' : 'etiket')}
                    alt={name + ' ' + caption}
                  />
                </div>
                <figcaption>{caption}</figcaption>
              </figure>
            {/each}
          </div>
          <div class="between error-actions">
            <button
              aria-label={'Sürgüyle karşılaştır · ' + title + ' için tahmin ve etiket'}
              onclick={() => {
                comparison = true
                viewerTile = tile
              }}
            ><Icon name="slider" size={18} /> Sürgüyle karşılaştır</button>
            <a href={route(tile.properties.sehir, tile)}
              >{tile.properties.sehir} · Kare {shortId(tile)}<Icon name="arrow" /></a
            >
          </div>
        </article>
      {/each}
    </div>
  </section>
  <section class="section wrap" id="yontem" data-section="yontem">
    <div class="section-intro">
      <div class="stack">
        <h2>Nasıl ölçtük?</h2>
        <div class="inline">
          <a id="repo" href={github}>GitHub</a><a id="readme" href={github + '#readme'}>README</a><a
            id="protocol"
            href={github + '/blob/main/docs/protokol.md'}>Protokol</a
          >
        </div>
      </div>
      <div class="stack">
        <p>{copy.method}</p>
        <p>{copy.metric}</p>
        {#if data.ornek}<p class="note">Örnek görünümde test sonucu gösterilmiyor.</p>
        {:else if data.sonuc}
          <Score {data} />
          <a href={github + '/blob/main/' + data.sonuc.kaynak}>Sonuç dosyası</a>
        {/if}
        <details>
          <summary>Karşılaştırma ve güven aralığı</summary>
          <div class="stack">
            <p>{copy.compare}</p>
            <p>{copy.interval}</p>
            {#each data.kiyas as diff}
              <div>
                <strong
                  >{diff.ad === 'b_vs_a' ? 'B − A' : 'B − Ana model'} · {number(diff.diff_pct)} puan</strong
                >
                <p class="mono">{diff.metric_tag}</p>
                <p>%95 aralık [{number(diff.low_pct)}, {number(diff.high_pct)}] · {diff.karar}</p>
                <a href={github + '/blob/main/' + diff.kaynak}>Kıyas kaydı</a>
              </div>
            {/each}
            {#if data.sonuc?.bina}
              {@const bina = data.sonuc.bina}
              <div class="bina-panel stack">
                <div class="bina-head">
                  <strong>Bina düzeyi makro F1 · {number(bina.macro_f1_pct)}</strong>
                  <span class="mono badge">{bina.metric_tag}</span>
                </div>
                <div class="bina-grid">
                  {#if bina.buildings != null}
                    <div>
                      <span class="meta">Değerlendirilen bina</span>
                      <strong>{bina.buildings.toLocaleString('tr-TR')}</strong>
                    </div>
                  {/if}
                  {#if bina.missed != null}
                    <div>
                      <span class="meta">Kaçırılan bina</span>
                      <strong>{bina.missed.toLocaleString('tr-TR')}</strong>
                    </div>
                  {/if}
                  {#if bina.f1_intact_pct != null}
                    <div>
                      <span class="meta">{labels.saglam} F1</span>
                      <strong>{number(bina.f1_intact_pct)}</strong>
                    </div>
                  {/if}
                  {#if bina.f1_damaged_pct != null}
                    <div>
                      <span class="meta">{labels.hasarli} F1</span>
                      <strong>{number(bina.f1_damaged_pct)}</strong>
                    </div>
                  {/if}
                  {#if bina.f1_destroyed_pct != null}
                    <div>
                      <span class="meta">{labels.yikik} F1</span>
                      <strong>{number(bina.f1_destroyed_pct)}</strong>
                    </div>
                  {/if}
                </div>
                <p class="meta">{copy.buildingNote(bina.tiles_with_instances)}</p>
                {#if bina.kaynak}
                  <a href={github + '/blob/main/' + bina.kaynak}>Bina F1 kaydı</a>
                {/if}
              </div>
            {/if}
          </div>
        </details>
      </div>
    </div>
  </section>
  <section class="closing" data-section="yontem">
    <h2>Kendi gözünle bak</h2>
    <p>
      {data.tiles.length}
      {data.ornek ? 'örnek' : ''} kare, {data.sehirler.length} şehir. Tahmin, etiket ve belirsizlik katmanlarını
      karşılaştırın.
    </p>
    <a class="action" href="#kesfet">Haritayı keşfet <Icon name="arrow" /></a>
  </section>
</main>
<footer class="wrap end">
  <div>
    {#each data.atif as line}<p class="meta">{line}</p>{/each}
    {#if !data.ornek}<p class="meta">
        Tahminler tek test geçişinden alındı. Bu sayfa için model tekrar çalıştırılmadı.
      </p>{/if}
    <p class="meta">Araştırma amaçlıdır. Bina güvenliği kararı için kullanılamaz.</p>
  </div>
  <label
    >Görünüm
    <select value={theme} onchange={(e) => applyTheme(e.currentTarget.value as Theme)}>
      <option value="light">Açık</option><option value="dark">Koyu</option>
    </select>
  </label>
</footer>
{#if viewerTile}
  <Viewer
    {data}
    tile={viewerTile}
    bind:layer
    bind:comparison
    close={() => {
      viewerTile = undefined
      comparison = false
      if (layer !== 'tahmin' && layer !== 'etiket' && layer !== 'belirsizlik') layer = 'tahmin'
    }}
  />
{/if}
