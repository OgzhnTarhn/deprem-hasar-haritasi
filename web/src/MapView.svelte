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
  }: {
    data: Bundle
    tiles: Tile[]
    city?: string
    selected?: Tile
    layer?: Layer
    compact?: boolean
  } = $props()
  let host: HTMLDivElement
  let controller = $state.raw<MapController>()
  let status = $state<'loading' | 'ready' | 'failed'>('loading')
  let attempt = $state(0)
  let near = $state(false)
  let imagesVisible = $state(false)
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
          { tiles, city, selected, layer, compact },
          () => {
            if (active) status = 'ready'
          },
          failed,
          (visible) => (imagesVisible = visible),
        )
        controller = current
      })
      .catch(failed)
    return () => {
      active = false
      current?.destroy()
      controller = undefined
    }
  })
  $effect(() => controller?.update({ tiles, city, selected, layer, compact }))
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
      {#if imagesVisible}
        <Legend {data} {layer} />
      {:else}
        <span>{layer === 'etiket' ? 'Etiket' : 'Tahmin'} · Hasar oranı</span> %0 <i></i> %100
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
    border: 2px solid white;
    background: var(--accent);
    border-radius: 50%;
    box-shadow: 0 0 0 4px rgb(169 75 9 / 0.2);
    text-decoration: none;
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
  .controls {
    position: absolute;
    inset-inline-end: var(--s4);
    inset-block-start: var(--s4);
    display: grid;
  }
  .ramp {
    position: absolute;
    inset-block-end: var(--s12);
    left: 50%;
    transform: translateX(-50%);
    display: flex;
    align-items: center;
    gap: var(--s2);
    padding: var(--s2) var(--s3);
    font-size: var(--xs);
    max-width: calc(100% - 12px);
    width: max-content;
    text-align: center;
    white-space: normal;
  }
  .ramp :global(p) { max-width: 30ch; }
  i {
    display: block;
    width: var(--s16);
    height: var(--s2);
    background: linear-gradient(to right, var(--low), var(--middle), var(--high));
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
