import type { Feature, Polygon, FeatureCollection } from 'geojson'

export type Layer = 'tahmin' | 'etiket' | 'belirsizlik' | 'once' | 'sonra'
export type SortOrder = 'damage' | 'id' | 'diff'
export const classes = ['saglam', 'hasarli', 'yikik'] as const
type Damage = (typeof classes)[number]
type Pair = [number, number]
export interface City {
  ad: string
  adet: number
  merkez: Pair
  sinir: [Pair, Pair]
  miou_pct: number | null
}
export interface Properties {
  ad: string
  sehir: string
  blok: string
  hasar_orani: number | null
  etiket_hasar_orani: number | null
  piksel: Record<Damage, number>
}
export type Tile = Feature<Polygon, Properties>
interface Comparison {
  ad: 'b_vs_a' | 'b_vs_zs-ana'
  diff_pct: number
  low_pct: number
  high_pct: number
  karar: string
  metric_tag: string
  kaynak: string
}
interface Score {
  miou_pct: number
  ci_low_pct: number
  ci_high_pct: number
  metric_tag: string
  iou_intact_pct: number
  iou_damaged_pct: number
  iou_destroyed_pct: number
  kaynak: string
  bina?: {
    tiles_with_instances?: number
    macro_f1_pct: number
    metric_tag: string
    buildings?: number
    missed?: number
    f1_intact_pct?: number
    f1_damaged_pct?: number
    f1_destroyed_pct?: number
    kaynak?: string
  }
}
export interface Manifest {
  surum: number
  ornek: boolean
  sehirler: City[]
  palet: Record<Damage, string>
  sahneler: { sehir: string; zor: string | null; kare: string; yanlis: string; kacan: string }
  sonuc: Score | null
  kiyas: Comparison[]
  atif: string[]
}
export type Bundle = Manifest & { tiles: Tile[] }

const fmt = new Intl.NumberFormat('tr-TR', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
export const number = (value: number) => fmt.format(value)
export const signed = (value: number): string => (value > 0 ? '+' : '') + number(value)
export const percent = (v: number | null) => (v == null ? 'Bina yok' : '%' + number(v * 100))

export function damageDelta(tile: Tile): number | null {
  const { hasar_orani: pred, etiket_hasar_orani: ref } = tile.properties
  if (pred === null || ref === null || !Number.isFinite(pred) || !Number.isFinite(ref)) return null
  return (pred - ref) * 100
}

export function pixelShares(tile: Tile): Record<Damage, number> | null {
  const p = tile.properties.piksel
  if (!p) return null
  const total = (p.saglam ?? 0) + (p.hasarli ?? 0) + (p.yikik ?? 0)
  if (!Number.isFinite(total) || total <= 0) return null
  return {
    saglam: (p.saglam / total) * 100,
    hasarli: (p.hasarli / total) * 100,
    yikik: (p.yikik / total) * 100,
  }
}

function compareTileId(a: Tile, b: Tile) {
  return a.properties.ad < b.properties.ad ? -1 : a.properties.ad > b.properties.ad ? 1 : 0
}

export function sortTiles(tiles: Tile[], order: SortOrder): Tile[] {
  return [...tiles].sort((a, b) => {
    if (order === 'damage') {
      const av = a.properties.hasar_orani
      const bv = b.properties.hasar_orani
      const aValid = av !== null && Number.isFinite(av)
      const bValid = bv !== null && Number.isFinite(bv)
      if (!aValid && !bValid) return compareTileId(a, b)
      if (!aValid) return 1
      if (!bValid) return -1
      if (bv !== av) return bv - av
      return compareTileId(a, b)
    }
    if (order === 'diff') {
      const ad = damageDelta(a)
      const bd = damageDelta(b)
      if (ad === null && bd === null) return compareTileId(a, b)
      if (ad === null) return 1
      if (bd === null) return -1
      const diff = Math.abs(bd) - Math.abs(ad)
      if (diff !== 0) return diff
      return compareTileId(a, b)
    }
    return compareTileId(a, b)
  })
}
export const shortId = (tile: Tile) =>
  tile.properties.ad
    .split('_')
    .at(-1)!
    .replace(/^0+(?=\d{4})/, '')
export const base = (import.meta.env.VITE_DATA_URL || './data/').replace(/\/?$/, '/')
export const image = (tile: Tile, layer: Layer | 'kucuk') =>
  base +
  'kare/' +
  encodeURIComponent(tile.properties.ad) +
  '/' +
  layer +
  (layer === 'tahmin' || layer === 'etiket' ? '.png' : '.webp')
export function storySrcset(tile: Tile, layer: 'once' | 'sonra') {
  const id = import.meta.env.STORY_PREVIEW
  if (!id || tile.properties.ad !== id) return undefined
  return `./assets/${id}-${layer}-720.webp 720w, ${image(tile, layer)} ${id.startsWith('ornek_') ? 900 : 1024}w`
}

export const route = (city?: string, tile?: Tile) =>
  '#kesfet' +
  (city ? '/' + encodeURIComponent(city) : '') +
  (tile ? '/' + encodeURIComponent(tile.properties.ad) : '')

export function selection(data: Bundle, hash: string) {
  let city = '',
    id = ''
  try {
    const parts = hash.split('/')
    city = decodeURIComponent(parts[1] || '')
    id = decodeURIComponent(parts[2] || '')
  } catch {
    return { invalid: true }
  }
  const chosen = data.sehirler.find((c) => c.ad === city)
  const tile = data.tiles.find((t) => t.properties.sehir === city && t.properties.ad === id)
  return { city: chosen, tile, invalid: Boolean((city && !chosen) || (id && !tile)) }
}

function searchKey(value: string) {
  return value.toLowerCase().normalize('NFD').replace(/\p{M}/gu, '').replaceAll('ı', 'i')
}

export function filterTiles(
  tiles: Tile[],
  city: string | undefined,
  query: string,
  low: number,
  high: number,
  damage: boolean,
) {
  const terms = searchKey(query).split(/[\s·]+/).filter(Boolean)
  return tiles.filter((tile) => {
    const p = tile.properties
    if (city && p.sehir !== city) return false
    if (terms.length) {
      const text = searchKey(p.ad + ' ' + p.sehir + ' kare ' + shortId(tile))
      if (!terms.every((term) => text.includes(term))) return false
    }
    const ratio = p.hasar_orani
    if (ratio === null) return !damage && low === 0 && high === 100
    return (!damage || ratio > 0) && ratio * 100 >= low && ratio * 100 <= high
  })
}

export function validate(m: Manifest, geo: FeatureCollection<Polygon, Properties>): Bundle {
  const fail = () => {
    throw new Error('Harita paketi eksik veya uyumsuz.')
  }
  if (
    m.surum !== 1 ||
    typeof m.ornek !== 'boolean' ||
    !geo.features?.length ||
    !m.sehirler?.length ||
    geo.type !== 'FeatureCollection' ||
    classes.some((key) => !/^#[\da-f]{6}$/i.test(m.palet[key]))
  )
    fail()
  if (!Array.isArray(m.kiyas) || !Array.isArray(m.atif) || !m.atif.length) fail()
  if (m.ornek) {
    if (m.sonuc !== null || m.kiyas.length || m.sehirler.some((c) => c.miou_pct !== null)) fail()
  } else {
    if (m.sonuc?.metric_tag !== '[FS-EVENT mIoU]' || !m.sonuc.kaynak) fail()
    const score = m.sonuc?.bina
    const count = score?.tiles_with_instances
    if (score && (score.metric_tag !== '[FS-EVENT bina-makro-F1]' || !Number.isFinite(score.macro_f1_pct))) fail()
    if (count !== undefined && (!Number.isInteger(count) || count < 1 || count > geo.features.length)) fail()
    if (m.sehirler.some((c) => !Number.isFinite(c.miou_pct))) fail()
    if (
      m.kiyas.length !== 2 ||
      !['b_vs_a', 'b_vs_zs-ana'].every((key) => m.kiyas.some((c) => c.ad === key)) ||
      m.kiyas.some(
        (c) =>
          c.metric_tag !== '[FS-EVENT mIoU, eslestirilmis-fark]' ||
          ![c.diff_pct, c.low_pct, c.high_pct].every(Number.isFinite),
      )
    )
      fail()
  }
  if (
    m.sonuc &&
    ![
      m.sonuc.miou_pct,
      m.sonuc.ci_low_pct,
      m.sonuc.ci_high_pct,
      m.sonuc.iou_intact_pct,
      m.sonuc.iou_damaged_pct,
      m.sonuc.iou_destroyed_pct,
    ].every(Number.isFinite)
  )
    fail()
  const ids = new Set<string>()
  const counts = new Map<string, number>()
  for (const tile of geo.features) {
    const { ad, sehir, hasar_orani, etiket_hasar_orani } = tile.properties
    if (
      !/^[a-zA-Z0-9_-]+$/.test(ad) ||
      ids.has(ad) ||
      tile.geometry.type !== 'Polygon' ||
      tile.geometry.coordinates[0].length !== 5 ||
      tile.geometry.coordinates[0].some(([x, y]) => !Number.isFinite(x) || !Number.isFinite(y)) ||
      [hasar_orani, etiket_hasar_orani].some((r) => r !== null && (!Number.isFinite(r) || r < 0 || r > 1))
    )
      fail()
    ids.add(ad)
    counts.set(sehir, 1 + (counts.get(sehir) || 0))
  }
  const s = m.sahneler
  if (
    ![s.kare, s.yanlis, s.kacan].every((id) => ids.has(id)) ||
    !counts.has(s.sehir) ||
    (s.zor && !counts.has(s.zor)) ||
    m.sehirler.length !== counts.size ||
    m.sehirler.some((c) => counts.get(c.ad) !== c.adet)
  )
    fail()
  return { ...m, tiles: geo.features }
}

export async function loadData(): Promise<Bundle> {
  async function read(file: string) {
    const response = await fetch(base + file)
    if (!response.ok) throw new Error(file)
    return response.json()
  }
  async function geometry() {
    if (import.meta.env.STORY_PREVIEW && typeof DecompressionStream !== 'undefined') {
      try {
        const res = await fetch('./assets/tiles.geojson.gz')
        if (res.ok) {
          const bytes = new Uint8Array(await res.arrayBuffer())
          // Some static servers send Content-Encoding and Chrome decodes the body.
          if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return JSON.parse(new TextDecoder().decode(bytes))
          const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
          return await new Response(stream).json()
        }
      } catch {
        // Fall back to the original package if the compressed copy is unavailable.
      }
    }
    return read('tiles.geojson')
  }
  const [manifest, geo] = await Promise.all([read('manifest.json'), geometry()])
  const bundle = validate(manifest, geo)
  if (import.meta.env.MODE === 'real' && (bundle.ornek || bundle.sonuc?.kaynak !== 'results/fewshot/b/test.json'))
    throw new Error('B modelinin test verisi bekleniyor.')
  return bundle
}
