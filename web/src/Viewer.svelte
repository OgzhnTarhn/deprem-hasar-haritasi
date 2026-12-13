<script lang="ts">
  import { onMount } from 'svelte'
  import { image, shortId, type Tile, type Bundle, type Layer } from './data'
  import { layers } from './content/tr'
  import Icon from './Icon.svelte'
  import LayerPicker from './LayerPicker.svelte'
  import Legend from './Legend.svelte'
  import Compare from './Compare.svelte'
  let {
    tile,
    data,
    layer = $bindable(),
    close,
    onMove,
    position,
    total,
  }: {
    tile: Tile
    data: Bundle
    layer: Layer
    close: () => void
    onMove?: (delta: number) => void
    position?: number
    total?: number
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
  <div class="between">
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
  <div class="between"><LayerPicker bind:layer all /><Legend {data} {layer} /></div>
  {#if layer === 'once' || layer === 'sonra'}
    <div class="single">
      <img src={image(tile, layer)} alt={tile.properties.sehir + ' · ' + layers[layer]} />
      <span class="tag">{layers[layer]}</span>
    </div>
  {:else}
    <Compare {tile} {layer} full />
  {/if}
</dialog>

<style>
  dialog {
    width: min(96vw, 110dvh);
    padding-block: var(--s2);
    overflow: auto;
  }
  .between {
    margin-block-end: var(--s2);
  }
  .single,
  dialog :global(.compare.full) {
    width: min(100%, max(16rem, 96dvh - 11rem));
    margin: auto;
    border-radius: var(--radius);
  }
  .single {
    position: relative;
    overflow: hidden;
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
