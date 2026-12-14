<script lang="ts">
  import Icon from './Icon.svelte'
  import { copy } from './content/tr'
  import type { Mask } from './mask.svelte'

  let { mask }: { mask: Mask } = $props()
  const action = $derived(mask.opacity > 0 ? 'Maskeyi gizle' : 'Maskeyi göster')
</script>

<div class="opacity-control">
  <label>
    <span>{copy.opacity}</span>
    <input
      type="range"
      min="0"
      max="100"
      aria-label={copy.opacity}
      value={Math.round(mask.opacity * 100)}
      aria-valuetext={'%' + Math.round(mask.opacity * 100)}
      oninput={(e) => mask.set(e.currentTarget.valueAsNumber / 100)}
    />
    <strong>%{Math.round(mask.opacity * 100)}</strong>
  </label>
  <button class="icon" aria-label={action} title={action} onclick={() => mask.toggle()}>
    <Icon name={mask.opacity > 0 ? 'eye' : 'eyeOff'} size={18} />
  </button>
</div>

<style>
  .opacity-control, label {
    display: flex;
    align-items: center;
    gap: var(--s2);
    color: var(--ink-2);
    font-size: var(--xs);
  }
  label, input {
    flex: 1;
    min-width: 0;
  }
  input {
    margin: 0;
    height: var(--hit);
    width: 100%;
  }
  strong {
    min-width: 4ch;
    text-align: end;
  }
  .opacity-control {
    width: 100%;
    gap: var(--s1);
  }
</style>
