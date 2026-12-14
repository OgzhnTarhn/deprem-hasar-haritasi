import type { ExpressionSpecification, Map as MapLibreMap, StyleSpecification } from 'maplibre-gl'

const shields = new Set(['highway-shield-non-us', 'highway-shield-us-interstate', 'road_shield_us'])

export function prepareBasemap(style: StyleSpecification): StyleSpecification {
  // Positron compares ref_length with 6 even for unnumbered roads. Test the type first.
  for (const layer of style.layers) {
    if (layer.type !== 'symbol' || !shields.has(layer.id)) continue
    const filter = layer.filter
    if (!Array.isArray(filter) || filter[0] !== 'all') continue
    layer.filter = [
      'all',
      ['>=', ['number', ['get', 'ref_length'], -1], 0],
      filter as ExpressionSpecification,
    ]
  }
  return style
}

function nightColor(id: string, key: string) {
  if (key === 'background-color' || key === 'text-halo-color') return '#191c20'
  if (key === 'text-color') return id.startsWith('water') ? '#94c5d8' : '#d3d3cd'
  if (key === 'fill-outline-color') return '#43474b'
  if (key === 'fill-color') {
    if (id === 'water') return '#132e3b'
    if (id === 'building') return '#34383d'
    if (id === 'park' || id === 'landcover_wood') return '#20352e'
    return '#23272b'
  }
  if (key === 'line-color') {
    if (id === 'waterway') return '#31586b'
    if (id.startsWith('boundary')) return '#757982'
    if (id.endsWith('_casing')) return '#15171a'
    return id.includes('motorway') ? '#897561' : '#505459'
  }
}

// Capture only the provider's paint properties, before adding any imagery or damage layers.
export function basemapTheme(map: Pick<MapLibreMap, 'getStyle' | 'setPaintProperty'>) {
  const colors = map.getStyle().layers.flatMap(({ id, paint }) =>
    Object.entries(paint ?? {}).flatMap(([key, day]) => {
      const night = nightColor(id, key)
      return night ? [{ id, key, day, night }] : []
    }),
  )
  let dark = false
  return (next: boolean) => {
    if (next === dark) return
    dark = next
    for (const { id, key, day, night } of colors) map.setPaintProperty(id, key, dark ? night : day)
  }
}
