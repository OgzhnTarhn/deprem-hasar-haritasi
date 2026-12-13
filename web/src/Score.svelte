<script lang="ts">
  import { classes, number, type Bundle, type City } from './data'
  import { labels, copy } from './content/tr'
  let {
    data,
    city,
    bars = false,
    onlyBars = false,
  }: { data: Bundle; city?: City; bars?: boolean; onlyBars?: boolean } = $props()
  let result = $derived(data.sonuc)
  let hasCityScore = $derived(Boolean(city && city.miou_pct != null))
</script>

{#if result}
  {#if !onlyBars}
    {#if hasCityScore && city && city.miou_pct != null}
      <div class="score">
        <strong>{number(city.miou_pct)}</strong>
        <div>
          <span class="mono">[FS-EVENT mIoU]</span>
          <p class="meta">{city.ad} · {city.adet} test karesi</p>
        </div>
      </div>
    {:else}
      <div class="score">
        <strong>{number(result.miou_pct)}</strong>
        <div>
          <span class="mono">{result.metric_tag}</span>
          <p class="meta">%95 güven aralığı · {number(result.ci_low_pct)} – {number(result.ci_high_pct)}</p>
        </div>
      </div>
    {/if}
  {/if}
  {#if bars}
    <div class="bars">
      <span class="mono">
        {hasCityScore
          ? `Tüm test bölgesi · ${data.tiles.length} kare · Sınıf bazında [FS-EVENT IoU]`
          : 'Sınıf bazında [FS-EVENT IoU]'}
      </span>
      {#each [result.iou_intact_pct, result.iou_damaged_pct, result.iou_destroyed_pct] as n, i}
        <div class="bar">
          <span>{labels[classes[i]]}</span>
          <div><i style:width={n + '%'} style:background={data.palet[classes[i]]}></i></div>
          {number(n)}
        </div>
      {/each}
    </div>
  {/if}
{:else if !onlyBars}
  <div>
    <strong class="note">Örnek veri</strong>
    <p class="meta">{copy.example}</p>
  </div>
{/if}

<style>
  .score {
    display: flex;
    gap: var(--s4);
    align-items: center;
    flex-wrap: wrap;
  }
  strong:not(.note) {
    font-size: var(--sub);
    line-height: 1.2;
    letter-spacing: -0.05em;
    font-weight: 550;
  }
  .bars {
    display: grid;
    gap: var(--s2);
  }
  .bar {
    display: grid;
    grid-template-columns: 4.3rem 1fr 3rem;
    align-items: center;
    gap: var(--s2);
    font-size: var(--sm);
  }
  .bar div,
  .bar i {
    display: block;
    height: var(--s2);
    border-radius: var(--s1);
    background: var(--wash);
  }
</style>
