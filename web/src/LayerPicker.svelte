<script lang="ts">
  import { layers } from './content/tr'
  import type { Layer } from './data'
  let { layer = $bindable(), all = false }: { layer: Layer; all?: boolean } = $props()
  const list = Object.keys(layers) as Layer[]
</script>

<div class="segment" role="group" aria-label="Görüntü katmanı">
  {#each list.slice(0, all ? list.length : 2) as key}
    <button aria-pressed={layer === key} onclick={() => (layer = key)}>{layers[key]}</button>
  {/each}
</div>
