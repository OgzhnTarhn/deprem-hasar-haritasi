<script lang="ts">
  import { onMount } from 'svelte'
  import { route, percent, shortId, type Bundle, type Tile, type Layer } from './data'
  import type { MapController } from './map'
  import Icon from './Icon.svelte'
  import Legend from './Legend.svelte'
  let {
    data,
    tiles,
    city,
    selected,
    layer = 'tahmin',
    compact = false,
    maskOpacity = 0.72,
    clearFilters,
  }: {
    data: Bundle
    tiles: Tile[]
    city?: string
    selected?: Tile
    layer?: Layer
    compact?: boolean
    maskOpacity?: number
    clearFilters?: () => void
  } = $props()
  let host: HTMLDivElement
  let controller = $state.raw<MapController>()
  let status = $state<'loading' | 'ready' | 'failed'>('loading')
  let attempt = $state(0)
  let near = $state(false)
  let imagesVisible = $state(false)
  let hovered = $state<Tile | null>(null)
  onMount(() => {
    const observer = new IntersectionObserver(
      ([e]) => {
        if (e.isIntersecting) {
          near = true
          observer.disconnect()
        }
      },
      { rootMargin: '600px' },
    )
    observer.observe(host)
    return () => observer.disconnect()
  })
  $effect(() => {
    if (!near) return
    void attempt
    let active = true
    let current: MapController | undefined
    const failed = () => {
      if (active) status = 'failed'
    }
    import('./map')
      .then(({ createMap }) => {
        if (!active) return
        current = createMap(
          host,
          data,
          { tiles, city, selected, layer, compact, maskOpacity },
          () => {
            if (active) status = 'ready'
          },
          failed,
          (visible) => (imagesVisible = visible),
          (tile) => (hovered = tile),
        )
        controller = current
      })
      .catch(failed)
    return () => {
      active = false
      hovered = null
      current?.destroy()
      controller = undefined
    }
  })
  $effect(() => controller?.update({ tiles, city, selected, layer, compact, maskOpacity }))
</script>

<div class="map" class:compact style:--middle={data.palet.hasarli} style:--high={data.palet.yikik}>
  <div class="canvas" bind:this={host}></div>
  {#if status === 'failed'}
    <div class="offline">
      <div class="stack">
        <strong>Harita altlığı yüklenemedi.</strong>
        <p>Bağlantınızı kontrol edin veya aşağıdan bir kare açın.</p>
        <button
          class="action"
          onclick={() => {
            status = 'loading'
            attempt++
          }}>Yeniden dene</button
        >
        {#each tiles.slice(0, 6) as t}
          <a href={route(t.properties.sehir, t)}
            >{t.properties.sehir} · {shortId(t)} · {percent(t.properties.hasar_orani)}</a
          >
        {/each}
      </div>
    </div>
  {:else if status === 'loading'}
    <div class="loading" role="status">Harita yükleniyor…</div>
  {:else}
    {#if hovered && !imagesVisible}
      <div class="hover-tip" aria-hidden="true">
        <strong>{hovered.properties.sehir} · Kare {shortId(hovered)}</strong>
        <span
          >Tahmin {percent(hovered.properties.hasar_orani)} · Etiket {percent(
            hovered.properties.etiket_hasar_orani,
          )}</span
        >
      </div>
    {/if}
    <div class="controls">
      <button class="icon" aria-label="Yakınlaştır" onclick={() => controller?.zoom(1)}
        ><Icon name="plus" /></button
      >
      <button class="icon" aria-label="Uzaklaştır" onclick={() => controller?.zoom(-1)}
        ><Icon name="minus" /></button
      >
      <button class="icon" aria-label="Seçime odaklan" onclick={() => controller?.fit()}
        ><Icon name="cross" /></button
      >
    </div>
    <div class="ramp">
      {#if !tiles.length && !selected}
        <span role="status">Eşleşen kare bulunamadı.</span>
        {#if clearFilters}
          <button class="text-button" onclick={clearFilters}>Filtreleri temizle</button>
        {/if}
      {:else if imagesVisible}
        <Legend {data} {layer} />
      {:else}
        <span>{layer === 'etiket' ? 'Etiket' : 'Tahmin'} · Hasar oranı</span>
        <div class="scale">
          <i class="bar" aria-hidden="true"></i>
          <div class="ticks" aria-hidden="true">
            <span style="inset-inline-start: 0%">%0</span>
            <span class="mid" style="inset-inline-start: 25%">%15</span>
            <span class="mid" style="inset-inline-start: 50%">%30</span>
            <span style="inset-inline-end: 0%">%60+</span>
          </div>
        </div>
        {#if !compact}
          <span class="nodata"><i class="swatch" aria-hidden="true"></i>Bina yok</span>
        {/if}
      {/if}
    </div>
  {/if}
  <div class="credits">
    <a id="map-provider" href="https://openfreemap.org/">OpenFreeMap</a>
    <a id="tile-provider" href="https://openmaptiles.org/">© OpenMapTiles</a>
    <a id="map-copyright" href="https://www.openstreetmap.org/copyright">© OpenStreetMap</a>
  </div>
</div>

<style>
  .map,
  .canvas,
  .loading,
  .offline {
    position: absolute;
    inset: 0;
  }
  .map {
    isolation: isolate;
    background-color: var(--wash);
    background-image: linear-gradient(var(--line) 1px, transparent 1px),
      linear-gradient(90deg, var(--line) 1px, transparent 1px);
    background-size: 42px 42px;
    container-type: inline-size;
    overflow: hidden;
  }
  :global(.maplibregl-canvas:focus-visible) {
    outline: 3px solid var(--accent);
    outline-offset: -4px;
  }
  .loading,
  .offline {
    display: grid;
    place-content: center;
    background: var(--wash);
  }
  .loading {
    pointer-events: none;
  }
  .offline {
    overflow: auto;
    padding: var(--s5);
    place-content: safe center;
  }
  .offline .stack {
    gap: var(--s2);
  }
  .controls,
  .ramp,
  .hover-tip,
  :global(.city-marker span) {
    background: var(--surface);
    color: var(--ink);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
  }
  :global(.city-marker) {
    width: 13px;
    min-block-size: 13px;
    border: 2px solid var(--surface);
    background: var(--accent);
    border-radius: 50%;
    box-shadow: 0 0 0 4px rgb(169 75 9 / 0.2);
    text-decoration: none;
  }
  :global(.city-marker:hover),
  :global(.city-marker:focus-visible) {
    z-index: 3;
  }
  :global(.city-marker span) {
    position: absolute;
    top: 50%;
    left: 50%;
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 6px 9px;
    font: 600 0.82rem var(--sans);
    white-space: nowrap;
  }
  :global(.city-marker:hover span),
  :global(.city-marker:focus-visible span) {
    border-color: var(--accent);
    color: var(--accent);
  }
  :global(.city-marker b) {
    background: var(--wash);
    color: var(--accent);
    font: 500 0.72rem var(--mono);
    padding: 2px 5px;
    border-radius: 4px;
  }
  :global(.city-marker[hidden]) {
    display: none;
  }
  .hover-tip {
    position: absolute;
    inset-inline-start: var(--s4);
    inset-block-start: var(--s4);
    z-index: 2;
    pointer-events: none;
    display: grid;
    gap: 2px;
    padding: var(--s2) var(--s3);
    font-size: var(--xs);
    line-height: 1.35;
    max-width: calc(100% - 5.5rem);
  }
  .hover-tip strong {
    font-weight: 600;
  }
  .hover-tip span {
    color: var(--ink-2);
  }
  .controls {
    position: absolute;
    inset-inline-end: var(--s4);
    inset-block-start: var(--s4);
    display: grid;
  }
  .ramp {
    position: absolute;
    inset-block-end: var(--s12);
    inset-inline-start: 50%;
    transform: translateX(-50%);
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    justify-content: center;
    gap: var(--s2) var(--s3);
    padding: var(--s2) var(--s3);
    font-size: var(--xs);
    max-width: calc(100% - 12px);
    width: max-content;
    text-align: center;
    white-space: normal;
  }
  .ramp :global(p) { max-width: 30ch; }
  .scale {
    display: grid;
    gap: 3px;
    width: 9.5rem;
  }
  .bar {
    display: block;
    width: 100%;
    height: var(--s2);
    border-radius: 999px;
    border: 1px solid rgb(0 0 0 / 0.12);
    background: linear-gradient(to right, var(--low) 0%, #f0c475 25%, var(--middle) 50%, var(--high) 100%);
  }
  .ticks {
    position: relative;
    height: 0.85rem;
    font: 500 0.65rem/1 var(--mono);
    color: var(--ink-2);
  }
  .ticks span {
    position: absolute;
    top: 0;
    white-space: nowrap;
  }
  .ticks .mid {
    transform: translateX(-50%);
  }
  .nodata {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    color: var(--ink-2);
    white-space: nowrap;
  }
  .swatch {
    display: inline-block;
    width: 0.68rem;
    height: 0.68rem;
    border-radius: 0.15rem;
    border: 1px solid rgb(0 0 0 / 0.16);
    background: var(--nodata, #b8b8b8);
  }
  .credits {
    position: absolute;
    inset-block-end: 0;
    inset-inline-end: 0;
    display: flex;
    flex-wrap: wrap;
    gap: var(--s2);
    padding-inline: var(--s2);
    background: var(--surface);
    font-size: 0.675rem;
    color: var(--ink-2);
  }
  .credits a {
    min-height: 1.65rem;
    min-block-size: 1.65rem;
  }
  @media (max-width: 959px) {
    .map .offline {
      padding: var(--s5) var(--s4) var(--s16);
    }
    .hover-tip {
      inset-inline-start: var(--s2);
      inset-block-start: var(--s2);
    }
    .controls {
      inset-inline-end: var(--s2);
      inset-block-start: var(--s2);
    }
  }
  @container (max-width: 550px) {
    :global(.city-marker span) {
      padding: 7px;
      font-size: 0.72rem;
    }
    :global(.city-marker b) {
      display: none;
    }
  }
  @media (forced-colors: active) {
    :global(.maplibregl-canvas) {
      border: 1px solid CanvasText;
    }
  }
</style>
