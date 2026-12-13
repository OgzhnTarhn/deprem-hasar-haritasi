<script lang="ts">
  import { layers } from './content/tr'
  import type { Layer } from './data'
  let {
    layer = $bindable(),
    all = false,
    subset,
  }: { layer: Layer; all?: boolean; subset?: Layer[] } = $props()
  const list = Object.keys(layers) as Layer[]
  let visible = $derived(subset ?? list.slice(0, all ? list.length : 2))
</script>

<div class="segment" class:all role="group" aria-label="Görüntü katmanı">
  {#each visible as key}
    <button aria-pressed={layer === key} onclick={() => (layer = key)}>{layers[key]}</button>
  {/each}
</div>

<style>
  .all {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    padding: 4px;
    background: var(--paper);
    border-radius: var(--radius);
    width: 100%;
  }
  .all button {
    grid-column: span 2;
    font-size: var(--xs);
    line-height: 1.25;
    padding: 4px;
    overflow-wrap: anywhere;
  }
  .all button:nth-child(n+4) {
    grid-column: span 3;
  }
  @media (min-width: 720px) {
    :global(dialog) .all {
      display: flex;
    }
  }
</style>
