<script lang="ts">
  const paths = {
    search: 'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0Zm-2 5 6 6',
    radar: 'M21.8 10a10 10 0 1 1-5.4-7M18 12a6 6 0 1 1-5.6-6M12 12l9-9m-7.5 9a1.5 1.5 0 1 1-3 0 1.5 1.5 0 0 1 3 0Z',
    arrow: 'M4 12h16m-7-7 7 7-7 7',
    back: 'M20 12H4m7 7-7-7 7-7',
    down: 'M12 4v16M5 13l7 7 7-7',
    pin: 'M20 10c0 6-8 12-8 12S4 16 4 10a8 8 0 0 1 16 0Zm-5 0a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z',
    expand: 'M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5',
    close: 'm6 6 12 12M6 18 18 6',
    slider: 'm8 8-4 4 4 4m8-8 4 4-4 4',
    pause: 'M8 5v14m8-14v14',
    play: 'M6 4v16l13-8Z',
    filter: 'M3 7h4m4 0h10M3 17h10m4 0h4M7 5h4v4H7zm6 10h4v4h-4z',
    map: 'm3 6 6-3 6 3 6-3v15l-6 3-6-3-6 3zm6-3v15m6-12v15',
    stack: 'm2 8 10-5 10 5-10 5zm0 4 10 5 10-5M2 16l10 5 10-5',
    plus: 'M5 12h14M12 5v14',
    minus: 'M5 12h14',
    cross: 'M12 2v4m0 12v4M2 12h4m12 0h4M20 12a8 8 0 1 1-16 0 8 8 0 0 1 16 0Z',
    next: 'm9 5 7 7-7 7',
    prev: 'm15 5-7 7 7 7',
    link: 'M9 15l6-6m-4-3 2-2a5 5 0 0 1 7 7l-2 2m-5 5-2 2a5 5 0 1 1-7-7l2-2',
    menu: 'M4 6h16M4 12h16M4 18h16',
    info: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM12 11v6m0-10v.5',
    sun: 'M12 16a4 4 0 1 0 0-8 4 4 0 0 0 0 8ZM12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41',
    moon: 'M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z',
    eye: 'M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7-10-7-10-7Zm10 3a3 3 0 1 0 0-6 3 3 0 0 0 0 6Z',
    eyeOff: 'M9.88 9.88a3 3 0 1 0 4.24 4.24M10.73 5.08A10.43 10.43 0 0 1 12 5c6.4 0 10 7 10 7a13.16 13.16 0 0 1-1.67 2.68M6.61 6.61A13.53 13.53 0 0 0 2 12s3.6 7 10 7a9.74 9.74 0 0 0 5.39-1.61M2 2l20 20',
  }
  let { name, size = 20 }: { name: keyof typeof paths; size?: number } = $props()
</script>

<svg
  width={size}
  height={size}
  viewBox="0 0 24 24"
  fill="none"
  stroke="currentColor"
  stroke-width={name === 'pause' ? 3 : 1.8}
  stroke-linecap="round"
  stroke-linejoin="round"
  aria-hidden="true"><path d={paths[name]} /></svg
>
