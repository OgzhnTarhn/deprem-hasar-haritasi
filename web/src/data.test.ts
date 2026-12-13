import { describe, expect, it } from 'vitest'
import { filterTiles, number, percent, route, selection, validate, type Tile, type Bundle } from './data'

const tiles = [null, 0, 0.51, 1].map((r, i) => ({
  type: 'Feature',
  properties: { ad: 'test_' + i, sehir: i === 3 ? 'Antakya' : 'İslahiye', hasar_orani: r },
  geometry: { type: 'Polygon', coordinates: [Array(5).fill([0, 0])] },
})) as Tile[]
const data = {
  tiles,
  sehirler: [
    { ad: 'İslahiye', adet: 3 },
    { ad: 'Antakya', adet: 1 },
  ],
} as Bundle

describe('Keşif', () => {
  it('Türkçe karakterli paylaşım adreslerini ve yanlış kareleri ayırır', () => {
    expect(selection(data, route('İslahiye', tiles[2])).tile).toBe(tiles[2])
    expect(selection(data, route('Antakya', tiles[0])).invalid).toBe(true)
    expect(selection(data, '#kesfet/%xx').invalid).toBe(true)
  })
  it('Binasız kareleri yüzde sıfır ile karıştırmaz', () => {
    expect(filterTiles(tiles, undefined, '', 0, 100, false)).toHaveLength(4)
    expect(filterTiles(tiles, 'İslahiye', 'islahiye', 0, 100, true)).toEqual([tiles[2]])
    expect(filterTiles(tiles, undefined, '', 51, 99, false)).toEqual([tiles[2]])
    expect(filterTiles(tiles, undefined, 'test_1', 0, 20, false)).toEqual([tiles[1]])
    expect(percent(null)).toBe('Bina yok')
    expect(number(12.5)).toBe('12,50')
  })
  it('Gerçek veri modunda eksik sonuçları ve tekrarlanan kareleri reddeder', () => {
    const m = {
      ...data,
      surum: 1,
      ornek: true,
      sonuc: null,
      sahneler: { sehir: 'İslahiye', kare: 'test_0', yanlis: 'test_1', kacan: 'test_2', zor: null },
      palet: { saglam: '#ffffff', hasarli: '#aaaaaa', yikik: '#000000' },
    }
    const geo = { type: 'FeatureCollection' as const, features: tiles }
    expect(validate(m, geo).tiles).toHaveLength(4)
    expect(() => validate({ ...m, ornek: false }, geo)).toThrow()
    expect(() => validate(m, { ...geo, features: [...tiles, tiles[1]] })).toThrow()
  })
})
