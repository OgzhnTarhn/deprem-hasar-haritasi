<script lang="ts">
  import { onMount } from 'svelte'
  import { shortId, type Tile, type Bundle, type Layer } from './data'
  import Icon from './Icon.svelte'
  import LayerPicker from './LayerPicker.svelte'
  import Legend from './Legend.svelte'
  import Compare from './Compare.svelte'
  let {
    tile,
    data,
    layer = $bindable(),
    close,
  }: { tile: Tile; data: Bundle; layer: Layer; close: () => void } = $props()
  let dialog: HTMLDialogElement
  onMount(() => {
    dialog.showModal()
    return () => dialog.close()
  })
</script>

<dialog bind:this={dialog} onclose={close} aria-label="Tam ekran karşılaştırma">
  <div class="between">
    <strong>{tile.properties.sehir} · Kare {shortId(tile)} {data.ornek ? '· Örnek' : ''}</strong>
    <button class="icon" aria-label="Tam ekranı kapat" onclick={() => dialog.close()}
      ><Icon name="close" /></button
    >
  </div>
  <div class="between"><LayerPicker bind:layer /><Legend {data} {layer} /></div>
  <Compare {tile} {layer} full />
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
</style>
