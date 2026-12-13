<script lang="ts">
  import { classes, type Bundle, type Layer } from './data'
  import { labels, layers } from './content/tr'
  let { data, layer = 'tahmin' }: { data: Bundle; layer?: Layer } = $props()
</script>

{#if layer === 'tahmin' || layer === 'etiket'}
  <div class="legend" aria-label={layers[layer]}>
    {#each classes as key}
      <span><i style:background={data.palet[key]}></i>{labels[key]}</span>
    {/each}
  </div>
{:else if layer === 'belirsizlik'}
  <p class="meta">Koyu alanlarda belirsizlik düşük, açık alanlarda yüksek.</p>
{:else}
  <p class="meta">{layers[layer]} · Sınıf katmanı kapalı</p>
{/if}

<style>
  .legend,
  .legend span {
    display: flex;
    align-items: center;
    gap: var(--s2);
    flex-wrap: wrap;
  }
  .legend {
    gap: var(--s4);
    font-size: var(--xs);
    font-weight: 500;
    color: var(--ink-2);
  }
  i {
    width: 0.68rem;
    height: 0.68rem;
    border-radius: 0.15rem;
    border: 1px solid rgb(0 0 0 / 0.16);
  }
</style>
