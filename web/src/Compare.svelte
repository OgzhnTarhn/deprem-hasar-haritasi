<script lang="ts">
  import { onMount, untrack } from 'svelte'
  import { image, shortId, type Tile, type Layer } from './data'
  import { layers } from './content/tr'
  import Icon from './Icon.svelte'
  let {
    tile,
    layer = 'tahmin',
    hero = false,
    expand,
    full = false,
    maskOpacity = 0.72,
  }: {
    tile: Tile
    layer?: Layer
    hero?: boolean
    expand?: () => void
    full?: boolean
    maskOpacity?: number
  } = $props()
  let split = $state(51)
  let playing = $state(false)
  let hover = $state(false)
  let failed = $state(false)
  let retry = $state(0)
  const name = $derived(tile.properties.sehir + ' · Kare ' + shortId(tile))
  const comparison = $derived(layer === 'once' || layer === 'sonra' ? 'sonra' : layer)
  const mask = $derived(comparison === 'tahmin' || comparison === 'etiket')
  const caption = $derived(
    mask ? 'SAR + ' + layers[comparison] : comparison === 'sonra' ? 'SAR' : 'Belirsizlik',
  )
  onMount(() => {
    const reduce = matchMedia('(prefers-reduced-motion: reduce)')
    const stop = () => {
      if (reduce.matches) playing = false
    }
    playing = hero && !reduce.matches
    reduce.addEventListener('change', stop)
    return () => reduce.removeEventListener('change', stop)
  })
  $effect(() => {
    if (!playing || hover) return
    let previous = performance.now(),
      frame = 0,
      phase = Math.asin(Math.min(1, Math.max(-1, (untrack(() => split) - 51) / 15)))
    function move(time: number) {
      phase += Math.min(50, time - previous) * 0.00054
      split = 51 + 15 * Math.sin(phase)
      previous = time
      frame = requestAnimationFrame(move)
    }
    frame = requestAnimationFrame(move)
    return () => cancelAnimationFrame(frame)
  })
</script>

<div class="compare" class:hero class:full style:--split={split + '%'}>
  {#key retry}
    <img
      alt={name + ' · Deprem öncesi optik görüntü'}
      src={image(tile, 'once')}
      loading={hero || full ? 'eager' : 'lazy'}
      onerror={() => (failed = true)}
    />
    <div class="after">
      <img
        alt={name + ' · Deprem sonrası radar görüntüsü'}
        src={image(tile, 'sonra')}
        loading={hero || full ? 'eager' : 'lazy'}
        onerror={() => (failed = true)}
      />
      {#if comparison !== 'sonra'}
        <img
          class:mask
          style:opacity={mask ? maskOpacity : undefined}
          alt={name + ' · ' + layers[comparison]}
          src={image(tile, comparison)}
          onerror={() => (failed = true)}
        />
      {/if}
    </div>
  {/key}
  <div class="tags" aria-hidden="true">
    <span>Önce <b>· Optik</b></span>
    <span><b>Sonra · </b>{caption}</span>
  </div>
  <div class="divider"><span><Icon name="slider" size={26} /></span></div>
  <input
    type="range"
    min="0"
    max="100"
    step="1"
    value={Math.round(split)}
    aria-label={name + ' için önce ve sonrayı karşılaştır'}
    aria-valuetext={'Öncesi yüzde ' + Math.round(split)}
    onpointerenter={() => (hover = true)}
    onpointerleave={() => (hover = false)}
    onpointerdown={() => (playing = false)}
    onfocus={() => (playing = false)}
    oninput={(e) => {
      playing = false
      split = e.currentTarget.valueAsNumber
    }}
  />
  {#if hero}
    <button
      class="icon speed"
      aria-label={playing ? 'Sürgüyü duraklat' : 'Sürgüyü oynat'}
      onclick={() => (playing = !playing)}
    >
      <Icon name={playing ? 'pause' : 'play'} size={17} />
    </button>
  {/if}
  {#if expand}
    <button class="icon enlarge" aria-label="Görüntüyü tam ekran aç" onclick={expand}
      ><Icon name="expand" /></button
    >
  {/if}
  {#if failed}
    <div role="alert" class="failure">
      Görüntü yüklenemedi.
      <button
        class="action"
        onclick={() => {
          failed = false
          retry++
        }}>Yeniden dene</button
      >
    </div>
  {/if}
</div>

<style>
  .compare {
    position: relative;
    isolation: isolate;
    overflow: hidden;
    aspect-ratio: 1/1;
    background: var(--wash);
    border-radius: var(--radius);
    container-type: inline-size;
  }
  .hero {
    aspect-ratio: 1.12;
  }
  .full {
    inline-size: min(81dvh, 100%);
    margin: auto;
  }
  img,
  .after,
  input,
  .failure {
    position: absolute;
    inset: 0;
    inline-size: 100%;
    block-size: 100%;
    object-fit: cover;
  }
  .after {
    clip-path: inset(0 0 0 var(--split));
  }
  .mask {
    opacity: 0.72;
  }
  .tags {
    position: absolute;
    inset: var(--s4) var(--s4) auto;
    display: flex;
    justify-content: space-between;
    gap: var(--s1);
    pointer-events: none;
  }
  .tags span,
  .icon {
    background: rgb(20 19 17 / 0.82);
    color: var(--white);
    border: 1px solid rgb(255 255 255 / 0.28);
  }
  .tags span {
    font-size: var(--xs);
    padding: 0.32rem 0.65rem;
    border-radius: var(--s1);
    font-weight: 600;
  }
  b {
    font-weight: 450;
  }
  .divider {
    position: absolute;
    inset-block: 0;
    inset-inline-start: var(--split);
    width: 3px;
    background: white;
    transform: translateX(-50%);
    box-shadow: 0 0 6px #0006;
    pointer-events: none;
  }
  .divider span {
    position: absolute;
    inset: 50% auto auto 50%;
    transform: translate(-50%, -50%);
    width: var(--hit);
    aspect-ratio: 1;
    display: grid;
    place-items: center;
    background: var(--white);
    color: var(--black);
    border-radius: var(--pill);
    box-shadow: var(--shadow);
  }
  input {
    margin: 0;
    opacity: 0;
    cursor: ew-resize;
    touch-action: pan-y;
  }
  .compare:has(input:focus-visible) {
    outline: 3px solid var(--accent);
    outline-offset: 3px;
  }
  .icon {
    position: absolute;
    bottom: var(--s3);
    border-radius: var(--radius);
  }
  .icon:hover {
    background: var(--black);
  }
  .enlarge {
    inset-inline-end: var(--s3);
  }
  .speed {
    inset-inline-start: var(--s3);
  }
  .failure {
    background: var(--wash);
    display: grid;
    align-content: center;
    justify-items: center;
    gap: var(--s3);
  }
  @container (max-width:26rem) {
    .tags b {
      display: none;
    }
    .tags {
      inset: var(--s2) var(--s2) auto;
    }
  }
  @media (prefers-reduced-transparency: reduce) {
    .tags span,
    .icon {
      background: var(--black);
    }
  }
  @media (prefers-contrast: more) {
    .icon {
      border: 2px solid var(--white);
      background: var(--black);
    }
  }
</style>
