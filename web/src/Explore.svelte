<script lang="ts">
  import { onMount, tick } from 'svelte'
  import {
    classes,
    damageDelta,
    filterTiles,
    image,
    number,
    percent,
    pixelShares,
    route,
    selection,
    shortId,
    signed,
    sortTiles,
    type Bundle,
    type Layer,
    type SortOrder,
  } from './data'
  import { copy, labels, layers } from './content/tr'
  import { applyTheme, getTheme, type Theme } from './theme'
  import MapView from './MapView.svelte'
  import Icon from './Icon.svelte'
  import Compare from './Compare.svelte'
  import Legend from './Legend.svelte'
  import LayerPicker from './LayerPicker.svelte'
  import Score from './Score.svelte'
  import Viewer from './Viewer.svelte'
  import Opacity from './Opacity.svelte'
  import { Mask } from './mask.svelte'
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
  let order = $state<SortOrder>('damage')
  const mask = new Mask()
  let maskOpacity = $derived(mask.opacity)
  let comparison = $state(false)
  let theme = $state<Theme>(getTheme())
  let notice = $state('')
  let filtered = $derived(filterTiles(data.tiles, city, query, low, high, damage))
  let visible = $derived(sortTiles(filtered, order))
  let hasFilters = $derived(
    Boolean(query || low > 0 || high < 100 || damage || order !== 'damage'),
  )
  let shares = $derived(tile ? pixelShares(tile) : null)
  let tileDelta = $derived(tile ? damageDelta(tile) : null)
  let options = $derived(
    tile && !visible.includes(tile) ? data.tiles.filter((t) => t.properties.sehir === city) : visible,
  )
  let position = $derived(tile ? options.indexOf(tile) : -1)
  let toggle = $state<HTMLButtonElement>()
  let panelHeader = $state<HTMLButtonElement>()
  let closeTile = $state<HTMLButtonElement>()
  let prior: HTMLElement | null = null
  let hadTile = false
  let searchAfterClose = false
  let timer: ReturnType<typeof setTimeout>
  onMount(() => {
    const media = matchMedia('(max-width: 959px)')
    function resize() {
      mobile = media.matches
      panel = false
    }
    function syncTheme(e: Event) {
      const detail = (e as CustomEvent<Theme>).detail
      theme = detail === 'light' || detail === 'dark' ? detail : getTheme()
    }
    resize()
    media.addEventListener('change', resize)
    window.addEventListener('themechange', syncTheme)
    return () => {
      media.removeEventListener('change', resize)
      window.removeEventListener('themechange', syncTheme)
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
      comparison = false
      if (searchAfterClose) {
        searchAfterClose = false
        void focusSearch()
      } else if (!document.activeElement?.closest('.settings')) {
        void tick().then(() => {
          const target = mobile
            ? toggle
            : prior?.isConnected
              ? prior
              : document.querySelector<HTMLElement>('.cities-nav a[aria-current]')
          target?.focus({ preventScroll: true })
        })
      }
    }
    hadTile = open
  })
  $effect(() => {
    if (!mobile || tile || panel) return
    const active = document.getElementById(city ? 'city-' + city : 'all-cities')
    active?.scrollIntoView({ block: 'nearest', inline: 'center', behavior: 'instant' })
  })
  function reset() {
    order = 'damage'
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
  async function focusSearch() {
    if (mobile && tile) {
      searchAfterClose = true
      location.hash = route(city)
      return
    }
    if (mobile) panel = true
    await tick()
    document.getElementById('search')?.focus()
  }
  function openComparison() {
    if (!mask.opacity) mask.toggle()
    comparison = true
    full = true
  }
  function key(e: KeyboardEvent) {
    if (e.altKey || e.metaKey || e.ctrlKey || e.defaultPrevented) return
    if (e.key === 'Escape') {
      if (full) return
      if (panel) setPanel(false)
      else if (tile) location.hash = route(city)
      return
    }
    if (e.target instanceof HTMLSelectElement || e.isComposing) return
    if (e.target instanceof HTMLInputElement && (e.target.type !== 'range' || e.key.toLowerCase() !== 'm')) return
    if (e.key === '/' && !full) {
      e.preventDefault()
      void focusSearch()
      return
    }
    if (['t', 'e', 'b', 'o', 's'].includes(e.key.toLowerCase())) comparison = false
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
      case 'b':
        layer = 'belirsizlik'
        break
      case 'o':
        layer = 'once'
        break
      case 's':
        layer = 'sonra'
        break
      case 'm':
        if (layer === 'tahmin' || layer === 'etiket' || (full && comparison)) mask.toggle()
        break
      case 'f':
        if (tile) {
          comparison = false
          full = !full
        }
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
    void focusSearch()
  }}>Kare aramaya atla</a
>
<main class="explore" tabindex="-1">
  <header class="explore-bar" inert={mobile && (panel || !!tile)}>
    <a class="return" href="#hikaye"><Icon name="back" size={18} /> Genel bakış</a>
    <h1 class="map-title">{data.ornek ? 'Örnek harita' : 'B modeli'}</h1>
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
    <div class="bar-actions">
      <button
        class="icon"
        aria-label={theme === 'dark' ? copy.themeLight : copy.themeDark}
        title={theme === 'dark' ? copy.themeLight : copy.themeDark}
        onclick={() => applyTheme(theme === 'dark' ? 'light' : 'dark')}
      >
        <Icon name={theme === 'dark' ? 'sun' : 'moon'} />
      </button>
      <button
        class="icon"
        aria-label="Harita bağlantısını kopyala"
        title="Bağlantıyı kopyala"
        onclick={share}><Icon name="link" /></button
      >
    </div>
  </header>
  <div class="canvas-area" class:selected={!!tile}>
    <div class="base-map" inert={mobile && (panel || !!tile)}>
      <MapView
        {data}
        {city}
        {layer}
        tiles={filtered}
        selected={tile}
        {maskOpacity}
        clearFilters={mobile && hasFilters ? () => {
          reset()
          toggle?.focus({ preventScroll: true })
        } : undefined}
      />
    </div>
    {#if mobile && !tile && !panel}
      <button class="action open-filters" bind:this={toggle} onclick={() => setPanel(true)}>
        <Icon name="filter" size={17} /> Katmanlar · {visible.length} kare {data.ornek ? '(örnek)' : ''}
      </button>
    {/if}
    {#if !mobile || panel}
      <aside id="filters" class="panel settings" aria-label="Katmanlar ve filtreler" tabindex="-1">
        <div class="between">
          <div>
            <div class="model-name">{data.ornek ? 'Örnek veri' : 'DamageFormer · B modeli'}</div>
            <h2>{city || 'Tüm şehirler'}</h2>
          </div>
          {#if mobile}<button
              aria-label="Filtreleri kapat"
              class="icon"
              bind:this={panelHeader}
              onclick={() => setPanel(false)}><Icon name="close" /></button
            >{/if}
        </div>
        {#if data.sonuc}
          <details class="map-metrics">
            <summary>
              <strong>{number(chosen.city?.miou_pct ?? data.sonuc.miou_pct)}</strong>
              {city ? 'Şehir' : 'Test'} mIoU
              <span class="mono metric-tag">{data.sonuc.metric_tag}</span>
            </summary>
            <div class="stack">
              <Score {data} bars city={chosen.city} />
            </div>
          </details>
        {:else}
          <p class="meta">{copy.example}</p>
        {/if}
        <div class="stack subpanel">
          <h3>Katmanlar</h3>
          <LayerPicker bind:layer all />
          {#if layer === 'tahmin' || layer === 'etiket'}
            <Opacity {mask} />
          {/if}
          {#if !tile}
            <Legend {data} {layer} />
            <p class="meta">Görüntüyü açmak için bir kare seçin veya haritaya yaklaşın.</p>
          {:else}
            <p class="meta">{copy.ratio}</p>
          {/if}
        </div>
        <div class="stack subpanel">
          <div class="between">
            <label for="search">Kare ara</label>
            <button class="text-button" disabled={!hasFilters} onclick={reset}>Sıfırla</button>
          </div>
          <div class="search-field">
            <Icon name="search" size={18} />
            <input
              id="search"
              type="search"
              placeholder="Şehir veya kare no"
              bind:value={query}
              oninput={filterChanged}
              onkeydown={(event) => {
                if (event.key === 'Enter' && !event.isComposing && visible.length) {
                  const first = visible[0]
                  location.hash = route(first.properties.sehir, first)
                }
              }}
            />
            {#if !query && !mobile}<kbd aria-hidden="true">/</kbd>{/if}
          </div>
          <details
            ontoggle={(e) => {
              if (e.currentTarget.open) e.currentTarget.scrollIntoView({ block: 'nearest' })
            }}
          >
            <summary>Tahmini hasar · %{low} – %{high}</summary>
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
          <div class="between list-heading">
            <span role="status" class="meta">{visible.length} kare</span>
            <select aria-label="Kareleri sırala" bind:value={order} onchange={() => (limit = 12)}>
              <option value="damage">En yüksek hasar tahmini</option>
              <option value="diff">En büyük tahmin–etiket farkı</option>
              <option value="id">Kare numarası</option>
            </select>
          </div>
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
                  <span class="tile-name">{item.properties.sehir}<small>Kare {shortId(item)}</small></span>
                  <small>
                    {#if order === 'diff'}
                      {@const delta = damageDelta(item)}
                      {delta != null ? signed(delta) + ' puan' : 'Hesaplanamadı'}
                    {:else}
                      {percent(item.properties.hasar_orani)}
                    {/if}
                  </small>
                </a>
              {/each}
              {#if limit < visible.length}<button class="text-button" onclick={() => (limit += 12)}
                  >Daha fazla göster ({visible.length - limit} kare daha)</button
                >{/if}
            </div>
          {/if}
        </div>
        <details>
          <summary>Klavye ve kaynaklar</summary>
          <div class="stack">
            <ul class="shortcuts">
              <li><kbd>/</kbd> <span>Kare ara</span></li>
              <li><kbd>Enter</kbd> <span>İlk sonucu aç</span></li>
              <li><kbd>T</kbd> <span>Tahmin</span></li>
              <li><kbd>E</kbd> <span>Etiket</span></li>
              <li><kbd>B</kbd> <span>Belirsizlik</span></li>
              <li><kbd>O</kbd> <span>Öncesi optik</span></li>
              <li><kbd>S</kbd> <span>Sonrası SAR</span></li>
              <li><kbd>M</kbd> <span>Maske opaklığı</span></li>
              <li><kbd>F</kbd> <span>Tam ekran</span></li>
              <li><span class="kbd-pair"><kbd>←</kbd><kbd>→</kbd></span> <span>Kare değiştir</span></li>
              <li><kbd>Esc</kbd> <span>Kapat</span></li>
            </ul>
            {#each data.atif as a}<p class="meta">{a}</p>{/each}
          </div>
        </details>
      </aside>
    {/if}
    {#if tile}
      <section class="panel drawer" aria-label="Kare ayrıntıları">
        <div class="between">
          <div aria-live="polite">
            <h2>{tile.properties.sehir}</h2>
            <small>Kare {shortId(tile)} · {data.ornek ? 'Örnek veri' : 'B modeli'}</small>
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
              <img src={image(tile, layer)} alt={tile.properties.sehir + ' · ' + layers[layer]} /><button
                class="icon"
                aria-label="Karşılaştırmayı tam ekran aç"
                onclick={() => (full = true)}><Icon name="expand" /></button
              >
            </div>
          {:else}
            <Compare {tile} {layer} {maskOpacity} expand={() => (full = true)} />
          {/if}
        {/key}
        <div class="between stepper">
          <button
            class="icon"
            aria-label="Önceki kare"
            disabled={options.length < 2}
            onclick={() => move(-1)}><Icon name="prev" /></button
          >
          <span class="tile-position"><strong>{position + 1}</strong> / {options.length} kare</span>
          <i aria-hidden="true" style:width={((position + 1) / options.length) * 100 + '%'}></i>
          <button
            class="icon"
            aria-label="Sonraki kare"
            disabled={options.length < 2}
            onclick={() => move(1)}><Icon name="next" /></button
          >
        </div>
        {#if mobile}
          <LayerPicker bind:layer all />
        {/if}
        {#if mobile && (layer === 'tahmin' || layer === 'etiket')}
          <Opacity {mask} />
        {/if}
        <Legend {data} {layer} />
        <button class="compare-labels" onclick={openComparison}>
          <Icon name="slider" size={18} /> Tahmin ve etiketi karşılaştır
        </button>
        <div class="stack subpanel">
          <h3>Hasarlı ve yıkık piksel oranı</h3>
          {#each ['tahmin', 'etiket'] as key}
            {@const ratio = key === 'tahmin' ? tile.properties.hasar_orani : tile.properties.etiket_hasar_orani}
            <p class="ratio-row">
              {key === 'tahmin' ? 'Tahmin' : 'Gerçek etiket'}
              <span aria-hidden="true" class:reference={key === 'etiket'}>
                {#if ratio !== null}<i style:width={ratio * 100 + '%'}></i>{/if}
              </span>
              <strong>{percent(ratio)}</strong>
            </p>
          {/each}
          <p class="between ratio-delta">
            <span>Tahmin − Etiket</span>
            <strong>{tileDelta != null ? signed(tileDelta) + ' puan' : 'Hesaplanamadı'}</strong>
          </p>
          {#if shares}
            <div class="pixel-breakdown">
              <h3>Tahminin sınıf dağılımı</h3>
              <div
                class="stacked-bar"
                role="img"
                aria-label={`Bina pikseli dağılımı: ${classes.map((k) => `${labels[k]} %${number(shares[k])}`).join(', ')}`}
              >
                {#each classes as key}
                  {#if shares[key] > 0}
                    <span style:width={shares[key] + '%'} style:background={data.palet[key]}></span>
                  {/if}
                {/each}
              </div>
              <div class="share-list">
                {#each classes as key}
                  <span>
                    <i style:background={data.palet[key]} aria-hidden="true"></i>
                    {labels[key]} <strong>%{number(shares[key])}</strong>
                  </span>
                {/each}
              </div>
            </div>
          {/if}
          {#if data.ornek || mobile}<p class="meta">{data.ornek ? copy.example : copy.ratio}</p>{/if}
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
{#if full && tile}
  <Viewer
    {data}
    {tile}
    bind:layer
    {mask}
    bind:comparison
    close={() => {
      full = false
      comparison = false
    }}
    onMove={move}
    {position}
    total={options.length}
  />
{/if}
