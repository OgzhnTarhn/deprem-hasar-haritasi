import { existsSync, readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { svelte } from '@sveltejs/vite-plugin-svelte'
import { defineConfig, loadEnv, type Plugin } from 'vite'

// Build both MapLibre 4 entry points together so the browser and worker
// can reuse the same cached geometry and style modules.
function mapLibreModules(): Plugin {
  let workerId: string | undefined
  return {
    name: 'maplibre-modules',
    apply: 'build',
    enforce: 'pre',
    resolveId(id) {
      if (id === 'maplibre-gl') return fileURLToPath(import.meta.resolve('maplibre-gl/src/index.ts'))
    },
    load(id) {
      if (!id.endsWith('/maplibre-gl/src/util/web_worker.ts')) return
      workerId = this.emitFile({
        type: 'chunk',
        id: fileURLToPath(import.meta.resolve('maplibre-gl/src/source/worker.ts')),
        name: 'map-worker',
      })
      return `export function workerFactory() {
        return new Worker(import.meta.ROLLUP_FILE_URL_${workerId}, { type: 'module' })
      }`
    },
    generateBundle(_, bundle) {
      if (!workerId || !bundle[this.getFileName(workerId)]) {
        this.error('MapLibre işçi modülü bulunamadı. MapLibre kaynak yollarını kontrol edin.')
      }
      this.emitFile({
        type: 'asset',
        fileName: 'maplibre-LICENSE.txt',
        source: readFileSync(new URL(import.meta.resolve('maplibre-gl/dist/LICENSE.txt'))),
      })
    },
  }
}

export default defineConfig(async ({ mode }) => {
  const { VITE_DATA_URL } = loadEnv(mode, process.cwd())
  const example = !VITE_DATA_URL && !existsSync('public/data')
  if (mode === 'real' && !VITE_DATA_URL) {
    const manifest = 'public/data/manifest.json'
    if (!existsSync(manifest) || !existsSync('public/data/tiles.geojson') ||
        JSON.parse(readFileSync(manifest, 'utf8')).ornek !== false) {
      throw new Error('B modelinin web paketi bulunamadı. README’deki harita aktarımını tamamlayın.')
    }
  }
  if (example && mode !== 'test') {
    const { generate } = await import('./fixtures/generate.mjs')
    generate()
  }
  return {
    plugins: [svelte(), mapLibreModules()],
    base: './',
    publicDir: example ? 'fixtures/generated' : 'public',
    server: { watch: { ignored: ['**/fixtures/generated/**', '**/public/data/**'] } },
  }
})
