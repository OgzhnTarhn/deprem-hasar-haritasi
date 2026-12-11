import { existsSync } from 'node:fs'
import { svelte } from '@sveltejs/vite-plugin-svelte'
import { defineConfig, loadEnv } from 'vite'

export default defineConfig(async ({ mode }) => {
  const { VITE_DATA_URL } = loadEnv(mode, process.cwd())
  const example = !VITE_DATA_URL && !existsSync('public/data')
  if (example && mode !== 'test') {
    const { generate } = await import('./fixtures/generate.mjs')
    generate()
  }
  return {
    plugins: [svelte()],
    base: './',
    publicDir: example ? 'fixtures/generated' : 'public',
    server: { watch: { ignored: ['**/fixtures/generated/**', '**/public/data/**'] } },
  }
})
