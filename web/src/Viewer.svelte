<script lang="ts">
  import { onMount } from 'svelte'
  import { image, shortId, type Tile, type Bundle, type Layer } from './data'
  import { layers } from './content/tr'
  import Icon from './Icon.svelte'
  import LayerPicker from './LayerPicker.svelte'
  import Legend from './Legend.svelte'
  import Compare from './Compare.svelte'
  import Opacity from './Opacity.svelte'
  import { Mask } from './mask.svelte'
  let {
    tile,
    data,
    layer = $bindable(),
    close,
    onMove,
    position,
    total,
    mask = new Mask(),
    comparison = $bindable(false),
  }: {
    tile: Tile
    data: Bundle
    layer: Layer
    close: () => void
    onMove?: (delta: number) => void
    position?: number
    total?: number
    mask?: Mask
    comparison?: boolean
  } = $props()
  let dialog: HTMLDialogElement
  onMount(() => {
    dialog.showModal()
    return () => dialog.close()
  })
</script>

<dialog
  bind:this={dialog}
  onclose={close}
  onclick={(e) => {
    if (e.target === dialog) dialog.close()
  }}
  aria-label="Tam ekran karşılaştırma"
>
  <div class="between viewer-head">
    <strong>{tile.properties.sehir} · Kare {shortId(tile)} {data.ornek ? '· Örnek' : ''}</strong>
    <div class="inline">
      {#if onMove && position != null && position >= 0 && (total ?? 0) > 1}
        <button class="icon" aria-label="Önceki kare" onclick={() => onMove(-1)}
          ><Icon name="prev" /></button
        >
        <span class="meta">{position + 1} / {total}</span>
        <button class="icon" aria-label="Sonraki kare" onclick={() => onMove(1)}
          ><Icon name="next" /></button
        >
      {/if}
      <button class="icon" aria-label="Tam ekranı kapat" onclick={() => dialog.close()}
        ><Icon name="close" /></button
      >
    </div>
  </div>
  <LayerPicker bind:layer all allowComparison bind:comparison />
  <div class="viewer-tools">
    <Legend {data} layer={comparison ? 'tahmin' : layer} />
    {#if comparison || layer === 'tahmin' || layer === 'etiket'}
      <div class="mask-tools"><Opacity {mask} /></div>
    {/if}
  </div>
  {#if !comparison && (layer === 'once' || layer === 'sonra')}
    <div class="single">
      <img src={image(tile, layer)} alt={tile.properties.sehir + ' · ' + layers[layer]} />
      <span class="tag">{layers[layer]}</span>
    </div>
  {:else}
    {#key tile.properties.ad}
      <Compare {tile} {layer} full compareLabels={comparison} maskOpacity={mask.opacity} />
    {/key}
  {/if}
</dialog>

<style>
  dialog {
    width: min(96vw, max(51rem, 110dvh));
    padding-block: var(--s2);
    overflow: auto;
  }
  .viewer-head {
    margin-block-end: var(--s2);
    flex-wrap: nowrap;
  }
  .viewer-head .inline {
    flex-wrap: nowrap;
    gap: var(--s1);
    white-space: nowrap;
  }
  .viewer-tools {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    justify-content: space-between;
    min-height: var(--hit);
    margin-block: var(--s2);
  }
  .mask-tools {
    width: min(100%, 23rem);
  }
  @media (max-width: 620px) {
    dialog {
      padding-inline: var(--s3);
    }
    .viewer-head strong {
      font-size: var(--sm);
      overflow-wrap: anywhere;
    }
    .viewer-tools {
      justify-content: center;
    }
    .viewer-head .meta {
      display: none;
    }
  }
  .single,
  dialog :global(.compare.full) {
    width: min(100%, max(16rem, 96dvh - 12rem));
    margin: auto;
    border-radius: var(--radius);
  }
  .single {
    position: relative;
    overflow: hidden;
  }
  @media (max-width: 899px) {
    .single,
    dialog :global(.compare.full) {
      width: min(100%, max(16rem, 96dvh - 16rem));
    }
  }
  .single img {
    width: 100%;
    border-radius: var(--radius);
  }
  .tag {
    position: absolute;
    inset-block-start: var(--s3);
    inset-inline-start: var(--s3);
    padding: 0.32rem 0.65rem;
    border-radius: var(--s1);
    background: rgb(20 19 17 / 0.82);
    color: var(--white);
    border: 1px solid rgb(255 255 255 / 0.28);
    font-size: var(--xs);
    font-weight: 600;
    pointer-events: none;
  }
  @media (prefers-reduced-transparency: reduce) {
    .tag {
      background: var(--black);
    }
  }
</style>
