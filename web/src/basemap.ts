import type { ExpressionSpecification, StyleSpecification } from 'maplibre-gl'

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
