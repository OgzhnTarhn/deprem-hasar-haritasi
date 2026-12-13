<script lang="ts">
  import { onMount } from 'svelte'
  import { image, route, number, shortId, type Bundle, type Layer } from './data'
  import { copy, github } from './content/tr'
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
  let full = $state(false)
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
    ['hikaye', 'Hikâye'],
    ['sehirler', 'Şehirler'],
    ['yontem', 'Yöntem'],
  ]
  const samples = $derived([
    [data.sahneler.yanlis, 'Yanlış alarm'],
    [data.sahneler.kacan, 'Kaçırılan yıkım'],
  ])
  let trigger: HTMLButtonElement
  onMount(() => {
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
  <link rel="preload" as="image" href={image(hero, 'once')} />
  <link rel="preload" as="image" href={image(hero, 'sonra')} />
</svelte:head>
<a class="skip" href="#hikaye">İçeriğe atla</a>
<header class="mast">
  <div class="wrap top">
    <a class="brand" href="#hikaye" onclick={() => (menu = false)}
      ><Icon name="stack" size={29} />Deprem Hasar Haritası</a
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
    <a class="action" href="#kesfet"
      ><span>Haritayı keşfet</span><span class="brief">Keşfet</span><Icon name="arrow" size={18} /></a
    >
  </div>
</header>
<main id="hikaye" tabindex="-1">
  <section class="hero-section wrap" data-section="hikaye">
    <div class="lead">
      <div class="eyebrow">{copy.event}</div>
      <h1>Depremin izini<br /><em>radarla</em> sürmek</h1>
      <p>{copy.intro}</p>
      {#if data.sonuc}<div class="result"><Score {data} /></div>{/if}
      <div class="facts">
        <span><b>{data.sehirler.length}</b> şehir</span><span
          ><b>{data.tiles.length}</b> {data.ornek ? 'örnek kare' : 'test karesi'}</span
        >
        <span class="note"
          >{#if data.ornek}<Icon name="info" size={15} />Temsilî veri{:else}Eğitim dışı kareler{/if}</span
        >
      </div>
      <a class="read" href="#radar"><span><Icon name="down" size={17} /></span>Hikâyeye başla</a>
    </div>
    <figure class="hero-media">
      <Compare
        tile={hero}
        hero
        expand={() => {
          layer = 'tahmin'
          full = true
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
  <section class="cities wrap" id="sehirler" data-section="sehirler" aria-label="Şehirler">
    <div class="map-sticky"><MapView {data} tiles={visible} {city} compact /></div>
    <div>
      {#each citySteps as name, i}
        {@const item = data.sehirler.find((c) => c.ad === name)}
        <article class="chapter" data-scene={i}>
          <div class="eyebrow">
            {data.ornek
              ? 'ÖRNEK VERİ'
              : i === 0
                ? 'TEST BÖLGESİ'
                : i === 1
                  ? 'YIKIMIN YOĞUNLAŞTIĞI ŞEHİR'
                  : 'MODELİN EN ÇOK ZORLANDIĞI ŞEHİR'}
          </div>
          <h2>{name || 'Şehirlere yakından bakın'}</h2>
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
      <LayerPicker bind:layer />
    </div>
    <div class="between">
      <p>Çizgiyi sürükleyin veya ok tuşlarını kullanın. Sağda seçtiğiniz katmanı göreceksiniz.</p>
      <Legend {data} {layer} />
    </div>
    <div class="wide"><Compare tile={hero} {layer} expand={() => (full = true)} /></div>
  </section>
  <section class="section wrap" data-section="sehirler">
    <div class="section-intro">
      <h2>Nerede yanılıyor?</h2>
      <div class="stack">
        <p>
          Hasarlı ve yıkık binaları ayırmak güç. Model sağlam bir yapıyı yıkık işaretleyebilir veya yıkılmış
          bir binayı gözden kaçırabilir.
        </p>
        {#if data.ornek}<p class="note">{copy.example}</p>{/if}
        <Score {data} bars onlyBars />
      </div>
    </div>
    <div class="pair errors">
      {#each samples as [name, title]}
        {@const tile = getTile(name)}
        <article class="stack">
          <h3>{title}</h3>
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
          <a href={route(tile.properties.sehir, tile)}
            >{tile.properties.sehir} · Kare {shortId(tile)}<Icon name="arrow" /></a
          >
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
            {#if data.sonuc?.bina}<p>
                {number(data.sonuc.bina.macro_f1_pct)}
                {data.sonuc.bina.metric_tag}
              </p>{/if}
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
    <select onchange={(e) => (document.documentElement.dataset.theme = e.currentTarget.value)}>
      <option value="light">Açık</option><option value="dark">Koyu</option>
    </select>
  </label>
</footer>
{#if full}<Viewer {data} tile={hero} bind:layer close={() => (full = false)} />{/if}
