import { existsSync, readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { gzipSync } from 'node:zlib'
import { svelte } from '@sveltejs/vite-plugin-svelte'
import { defineConfig, loadEnv, type Plugin } from 'vite'

// Only the story uses the small previews. The map and full-screen viewer keep
// the original rasters. Remote data packages need no additional files.
function storyImages(dir: string, id: string): Plugin {
  return {
    name: 'story-previews',
    apply: 'build',
    async generateBundle() {
      this.emitFile({
        type: 'asset',
        fileName: 'assets/tiles.geojson.gz',
        source: gzipSync(readFileSync(dir + '/data/tiles.geojson')),
      })
      const { createCanvas, loadImage } = await import('@napi-rs/canvas')
      for (const layer of ['once', 'sonra']) {
        const raster = await loadImage(readFileSync(`${dir}/data/kare/${id}/${layer}.webp`))
        const canvas = createCanvas(720, 720)
        canvas.getContext('2d').drawImage(raster, 0, 0, 720, 720)
        this.emitFile({
          type: 'asset',
          fileName: `assets/${id}-${layer}-720.webp`,
          source: canvas.toBuffer('image/webp', 72),
        })
      }
    },
  }
}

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

export default defineConfig(async ({ mode, command }) => {
  const { VITE_DATA_URL, VITE_SITE_URL } = loadEnv(mode, process.cwd())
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
  const publicDir = example ? 'fixtures/generated' : 'public'
  const hero = command === 'build' && !VITE_DATA_URL
    ? JSON.parse(readFileSync(publicDir + '/data/manifest.json', 'utf8')).sahneler.kare
    : ''
  if (hero && !/^[a-zA-Z0-9_-]+$/.test(hero)) throw new Error('Geçersiz açılış karesi')
  return {
    plugins: [
      svelte(),
      mapLibreModules(),
      {
        name: 'site-metadata',
        generateBundle() {
          this.emitFile({ type: 'asset', fileName: 'paylasim.png', source: readFileSync('paylasim.png') })
          this.emitFile({ type: 'asset', fileName: 'robots.txt', source: 'User-agent: *\nAllow: /\n' })
        },
        transformIndexHtml() {
          const path = 'paylasim.png'
          const content = VITE_SITE_URL ? new URL(path, VITE_SITE_URL.replace(/\/?$/, '/')).href : './' + path
          return [{ tag: 'meta', attrs: { property: 'og:image', content } }]
        },
      },
      hero && storyImages(publicDir, hero),
      !VITE_DATA_URL && {
        name: 'preload-map-data',
        transformIndexHtml() {
          const paths = ['./data/manifest.json', hero ? './assets/tiles.geojson.gz' : './data/tiles.geojson']
          return paths.map((file) => ({
            tag: 'link',
            attrs: { rel: 'preload', as: 'fetch', href: file, crossorigin: true },
          }))
        },
      },
    ],
    define: { 'import.meta.env.STORY_PREVIEW': JSON.stringify(hero) },
    base: './',
    publicDir,
    server: { watch: { ignored: ['**/fixtures/generated/**', '**/public/data/**'] } },
  }
})
