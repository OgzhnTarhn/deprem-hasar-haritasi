<script lang="ts">
  import { onMount, tick } from 'svelte'
  import { loadData, type Bundle } from './data'
  import Story from './Story.svelte'
  import Explore from './Explore.svelte'
  let data = $state.raw<Bundle>()
  let error = $state(false)
  let hash = $state(location.hash)
  let explore = $derived(hash === '#kesfet' || hash.startsWith('#kesfet/'))
  async function load() {
    error = false
    try {
      data = await loadData()
      await jump()
    } catch {
      error = true
    }
  }
  async function jump() {
    const previous = explore
    hash = location.hash
    await tick()
    if (!explore && hash) document.getElementById(hash.slice(1))?.scrollIntoView()
    if (previous !== explore) document.querySelector('main')?.focus({ preventScroll: true })
  }
  onMount(() => {
    void load()
  })
</script>

<svelte:window onhashchange={jump} />
{#if error}
  <main class="empty" role="alert">
    <h1>Harita verisi açılamadı</h1>
    <p>Veri paketi eksik olabilir. Bağlantınızı kontrol edip yeniden deneyin.</p>
    <button class="action" onclick={load}>Yeniden dene</button>
  </main>
{:else if data}
  {#if explore}<Explore {data} {hash} />{:else}<Story {data} />{/if}
{:else}
  <main class="empty"><p role="status">Görüntüler hazırlanıyor…</p></main>
{/if}
