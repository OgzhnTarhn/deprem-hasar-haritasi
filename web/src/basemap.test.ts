import { featureFilter } from '@maplibre/maplibre-gl-style-spec'
import type { StyleSpecification } from 'maplibre-gl'
import { expect, it, vi } from 'vitest'
import { basemapTheme, prepareBasemap } from './basemap'

it('Koyu tema alt haritayı değiştirir ve açık temanın özgün renklerini geri yükler', () => {
  const style: StyleSpecification = {
    version: 8,
    sources: {},
    layers: [{ id: 'base', type: 'background', paint: { 'background-color': '#fff' } }],
  }
  const setPaintProperty = vi.fn()
  const change = basemapTheme({ getStyle: () => style, setPaintProperty })
  style.layers.push({ id: 'areas', type: 'fill', source: 'tiles', paint: { 'fill-color': '#f00' } })
  change(true)
  change(true)
  expect(setPaintProperty).toHaveBeenCalledOnce()
  expect(setPaintProperty).toHaveBeenCalledWith('base', 'background-color', expect.not.stringMatching(/^#fff$/))
  change(false)
  expect(setPaintProperty).toHaveBeenLastCalledWith('base', 'background-color', '#fff')
})

it('Yol numarası olmayan çizgileri uyarı vermeden eler ve mevcut filtreyi korur', () => {
  const ids = ['highway-shield-non-us', 'highway-shield-us-interstate', 'road_shield_us']
  const style: StyleSpecification = {
    version: 8,
    sources: {},
    layers: ids.map((id) => ({
      id,
      type: 'symbol',
      source: 'roads',
      filter: ['all', ['<=', ['get', 'ref_length'], 6], ['==', ['get', 'network'], 'test']],
    })),
  }
  const warning = vi.spyOn(console, 'warn')
  try {
    for (const layer of prepareBasemap(style).layers) {
      if (layer.type !== 'symbol') throw new Error(layer.id)
      const { filter } = featureFilter(layer.filter)
      const matches = (length: unknown, network = 'test') =>
        filter({ zoom: 14 }, { type: 'LineString', properties: { ref_length: length, network } })
      for (const value of [null, undefined, '5', 7]) expect(matches(value)).toBe(false)
      expect(matches(6)).toBe(true)
      expect(matches(4, 'other')).toBe(false)
    }
    expect(warning).not.toHaveBeenCalled()
  } finally {
    warning.mockRestore()
  }
})
