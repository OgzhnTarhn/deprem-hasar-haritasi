<script lang="ts">
  import { onMount, tick } from 'svelte'
  import {
    filterTiles,
    image,
    percent,
    route,
    selection,
    shortId,
    type Bundle,
    type Layer,
    type Tile,
  } from './data'
  import { copy } from './content/tr'
  import MapView from './MapView.svelte'
  import Icon from './Icon.svelte'
  import Compare from './Compare.svelte'
  import Legend from './Legend.svelte'
  import LayerPicker from './LayerPicker.svelte'
  import Score from './Score.svelte'
  import Viewer from './Viewer.svelte'
  import './styles/explore.css'
  let { data, hash }: { data: Bundle; hash: string } = $props()
  let chosen = $derived(selection(data, hash))
  let city = $derived(chosen.city?.ad)
  let tile = $derived(chosen.tile)
  let layer = $state<Layer>('tahmin')
  let query = $state(''),
    low = $state(0),
    high = $state(100),
    damage = $state(false)
  let panel = $state(false),
    full = $state(false),
    mobile = $state(false)
  let limit = $state(12)
  let notice = $state('')
  let visible = $derived(filterTiles(data.tiles, city, query, low, high, damage))
  let options = $derived(
    tile && !visible.includes(tile) ? data.tiles.filter((t) => t.properties.sehir === city) : visible,
  )
  let position = $derived(tile ? options.indexOf(tile) : -1)
  let toggle = $state<HTMLButtonElement>()
  let panelHeader = $state<HTMLButtonElement>()
  let closeTile = $state<HTMLButtonElement>()
  let prior: HTMLElement | null = null
  let hadTile = false
  let timer: ReturnType<typeof setTimeout>
  onMount(() => {
    const media = matchMedia('(max-width: 959px)')
    function resize() {
      mobile = media.matches
      panel = false
    }
    resize()
    media.addEventListener('change', resize)
    return () => {
      media.removeEventListener('change', resize)
      clearTimeout(timer)
    }
  })
  $effect(() => {
    const open = !!tile
    if (open && !hadTile) {
      prior = document.activeElement as HTMLElement
      panel = false
      void tick().then(() => closeTile?.focus())
    }
    if (!open && hadTile) {
      full = false
      void tick().then(() => {
        ;(mobile
          ? toggle
          : prior?.isConnected
            ? prior
            : document.querySelector<HTMLElement>('.cities-nav a')
        )?.focus()
      })
    }
    hadTile = open
  })
  function reset() {
    query = ''
    low = 0
    high = 100
    damage = false
    limit = 12
  }
  function changeCity() {
    reset()
    panel = false
    full = false
  }
  function move(delta: number) {
    if (!tile || options.length < 2) return
    const next = options[(position + delta + options.length) % options.length]
    location.hash = route(next.properties.sehir, next)
  }
  function setPanel(show: boolean) {
    panel = show
    void tick().then(() => (show ? panelHeader : toggle)?.focus())
  }
  function key(e: KeyboardEvent) {
    if (e.altKey || e.metaKey || e.ctrlKey || e.defaultPrevented) return
    if (e.key === 'Escape') {
      if (full) return
      if (panel) setPanel(false)
      else if (tile) location.hash = route(city)
      return
    }
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return
    switch (e.key.toLocaleLowerCase('tr-TR')) {
      case 'arrowleft':
        move(-1)
        break
      case 'arrowright':
        move(1)
        break
      case 't':
        layer = 'tahmin'
        break
      case 'e':
        layer = 'etiket'
        break
      case 'f':
        if (tile) full = !full
        break
    }
  }
  async function share() {
    try {
      await navigator.clipboard.writeText(location.href)
      notice = 'Bağlantı kopyalandı.'
    } catch {
      notice = 'Paylaşmak için adres çubuğundaki bağlantıyı kopyalayın.'
    }
    clearTimeout(timer)
    timer = setTimeout(() => (notice = ''), 3500)
  }
  function filterChanged() {
    limit = 12
    if (tile) location.hash = route(city)
  }
</script>

<svelte:head><title>{city || 'Tüm şehirler'} · Haritayı keşfet</title></svelte:head>
<svelte:window onkeydown={key} />
<a
  href="#filters"
  class="skip"
  onclick={(e) => {
    e.preventDefault()
    if (mobile) setPanel(true)
    else document.getElementById('search')?.focus()
  }}>Kare aramaya atla</a
>
<main class="explore" tabindex="-1">
  <header class="explore-bar" inert={mobile && (panel || !!tile)}>
    <a class="return" href="#hikaye"><Icon name="back" size={18} /> Hikâye</a>
    <h1 class="map-title">Haritayı keşfet</h1>
    <nav class="cities-nav" aria-label="Şehir seçimi">
      <a id="all-cities" href="#kesfet" aria-current={!city ? 'page' : undefined} onclick={changeCity}
        >Tümü</a
      >
      {#each data.sehirler as c}
        <a
          id={'city-' + c.ad}
          href={route(c.ad)}
          aria-current={city === c.ad ? 'page' : undefined}
          onclick={changeCity}>{c.ad}</a
        >
      {/each}
    </nav>
    <button class="icon" aria-label="Harita bağlantısını kopyala" title="Bağlantıyı kopyala" onclick={share}
      ><Icon name="link" /></button
    >
  </header>
  <div class="canvas-area" class:selected={!!tile}>
    <div class="base-map" inert={mobile && (panel || !!tile)}>
      <MapView {data} {city} {layer} tiles={visible} selected={tile} />
    </div>
    {#if mobile && !tile && !panel}
      <button class="action open-filters" bind:this={toggle} onclick={() => setPanel(true)}>
        <Icon name="filter" size={17} /> Katmanlar · {visible.length} kare {data.ornek ? '(örnek)' : ''}
      </button>
    {/if}
    {#if !mobile || panel}
      <aside id="filters" class="panel settings" aria-label="Katmanlar ve filtreler" tabindex="-1">
        <div class="between">
          <h2>Hasar haritası</h2>
          {#if mobile}<button
              aria-label="Filtreleri kapat"
              class="icon"
              bind:this={panelHeader}
              onclick={() => setPanel(false)}><Icon name="close" /></button
            >{/if}
        </div>
        <Score {data} bars />
        <div class="stack subpanel">
          <h3>Katmanlar</h3>
          <LayerPicker bind:layer all />
          <Legend {data} {layer} />
          <p class="meta">Görüntü katmanı yakınlaşınca açılır. {copy.ratio}</p>
        </div>
        <div class="stack subpanel">
          <div class="between">
            <label for="search">Kare ara</label>
            <button class="text-button" onclick={reset}>Sıfırla</button>
          </div>
          <input
            id="search"
            type="search"
            placeholder="Kare no veya şehir"
            bind:value={query}
            oninput={filterChanged}
          />
          <details
            ontoggle={(e) => {
              if (e.currentTarget.open) e.currentTarget.scrollIntoView({ block: 'nearest' })
            }}
          >
            <summary>Hasar oranı · %{low} – %{high}</summary>
            <div class="ranges">
              <label
                >En az %{low}<input
                  type="range"
                  min="0"
                  max={high}
                  bind:value={low}
                  oninput={filterChanged}
                /></label
              >
              <label
                >En çok %{high}<input
                  type="range"
                  min={low}
                  max="100"
                  bind:value={high}
                  oninput={filterChanged}
                /></label
              >
              <label
                ><input type="checkbox" bind:checked={damage} onchange={filterChanged} />Yalnız hasar
                tahmini olanlar</label
              >
            </div>
          </details>
          <span role="status" class="meta">{visible.length} kare {city ? '· ' + city : ''}</span>
          {#if !visible.length}
            <p>Bu filtrelerle eşleşen kare bulunamadı.</p>
            <button class="action" onclick={reset}>Filtreleri temizle</button>
          {:else}
            <div class="tile-list">
              {#each visible.slice(0, limit) as item (item.properties.ad)}
                <a
                  class="tile-link"
                  id={'tile-' + item.properties.ad}
                  href={route(item.properties.sehir, item)}
                  aria-current={tile === item ? 'page' : undefined}
                  onclick={() => (panel = false)}
                >
                  <img alt="" src={image(item, 'kucuk')} loading="lazy" />
                  <span>{item.properties.sehir}<small>Kare {shortId(item)}</small></span>
                  <small>{percent(item.properties.hasar_orani)}</small>
                </a>
              {/each}
              {#if limit < visible.length}<button class="text-button" onclick={() => (limit += 12)}
                  >Daha fazla kare göster</button
                >{/if}
            </div>
          {/if}
        </div>
        <details>
          <summary>Klavye ve kaynaklar</summary>
          <p>← → Kare değiştir · T Tahmin · E Etiket · F Tam ekran · Esc Kapat</p>
          {#each data.atif as a}<p class="meta">{a}</p>{/each}
        </details>
      </aside>
    {/if}
    {#if tile}
      <section class="panel drawer" aria-label="Kare ayrıntıları">
        <div class="between">
          <div aria-live="polite">
            <h2>{tile.properties.sehir}</h2>
            <small>Kare {shortId(tile)} {data.ornek ? '· Örnek veri' : ''}</small>
          </div>
          <button
            class="icon"
            bind:this={closeTile}
            aria-label="Kareyi kapat"
            onclick={() => (location.hash = route(city))}><Icon name="close" /></button
          >
        </div>
        {#key tile.properties.ad}
          {#if layer === 'once' || layer === 'sonra'}
            <div class="single">
              <img src={image(tile, layer)} alt={tile.properties.ad + ' ' + layer} /><button
                class="icon"
                aria-label="Karşılaştırmayı tam ekran aç"
                onclick={() => {
                  layer = 'tahmin'
                  full = true
                }}><Icon name="expand" /></button
              >
            </div>
          {:else}
            <Compare {tile} {layer} expand={() => (full = true)} />
          {/if}
        {/key}
        <div class="between stepper">
          <button
            class="icon"
            aria-label="Önceki kare"
            disabled={options.length < 2}
            onclick={() => move(-1)}><Icon name="prev" /></button
          >
          <span>{position + 1} / {options.length} kare</span>
          <button
            class="icon"
            aria-label="Sonraki kare"
            disabled={options.length < 2}
            onclick={() => move(1)}><Icon name="next" /></button
          >
        </div>
        <LayerPicker bind:layer all={mobile} />
        <Legend {data} {layer} />
        <div class="stack subpanel">
          <h3>Hasarlı ve yıkık piksel oranı</h3>
          <p class="between">Tahmin <strong>{percent(tile.properties.hasar_orani)}</strong></p>
          <p class="between">
            Gerçek etiket <strong>{percent(tile.properties.etiket_hasar_orani)}</strong>
          </p>
          <p class="meta">{data.ornek ? copy.example : copy.ratio}</p>
        </div>
      </section>
    {/if}
    <div class="notice" role="status">
      {#if notice}{notice}{:else if chosen.invalid}Bu bağlantıda geçerli bir kare bulunamadı. <a
          href="#kesfet">Tümüne dön</a
        >{/if}
    </div>
  </div>
  <footer class="explore-foot">
    {data.ornek ? 'Temsilî veri · Gerçek hasarı göstermez.' : data.atif.join(' · ')}
  </footer>
</main>
{#if full && tile}<Viewer {data} {tile} bind:layer close={() => (full = false)} />{/if}
