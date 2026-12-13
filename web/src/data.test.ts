import { describe, expect, it } from 'vitest'
import { filterTiles, number, percent, route, selection, validate, type Tile, type Bundle } from './data'

const tiles = [null, 0, 0.51, 1].map((r, i) => ({
  type: 'Feature',
  properties: {
    ad: 'test_' + i,
    sehir: i === 3 ? 'Antakya' : 'İslahiye',
    hasar_orani: r,
    etiket_hasar_orani: r,
  },
  geometry: { type: 'Polygon', coordinates: [Array(5).fill([0, 0])] },
})) as Tile[]
const data = {
  tiles,
  sehirler: [
    { ad: 'İslahiye', adet: 3, miou_pct: null },
    { ad: 'Antakya', adet: 1, miou_pct: null },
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
      kiyas: [],
      atif: ['Örnek'],
      ornek: true,
      sonuc: null,
      sahneler: { sehir: 'İslahiye', kare: 'test_0', yanlis: 'test_1', kacan: 'test_2', zor: null },
      palet: { saglam: '#ffffff', hasarli: '#aaaaaa', yikik: '#000000' },
    }
    const geo = { type: 'FeatureCollection' as const, features: tiles }
    expect(validate(m, geo).tiles).toHaveLength(4)
    expect(() => validate({ ...m, ornek: false }, geo)).toThrow()
    expect(() => validate(m, { ...geo, features: [...tiles, tiles[1]] })).toThrow()
    const result = {
      ...m,
      ornek: false,
      sehirler: m.sehirler.map((city) => ({ ...city, miou_pct: 50 })),
      sonuc: {
        metric_tag: '[FS-EVENT mIoU]',
        kaynak: 'test.json',
        miou_pct: 50,
        ci_low_pct: 49,
        ci_high_pct: 51,
        iou_intact_pct: 60,
        iou_damaged_pct: 48,
        iou_destroyed_pct: 30,
      },
      kiyas: (['b_vs_a', 'b_vs_zs-ana'] as const).map((ad) => ({
        ad,
        metric_tag: '[FS-EVENT mIoU, eslestirilmis-fark]',
        diff_pct: 0,
        low_pct: -1,
        high_pct: 1,
        karar: 'eşit',
        kaynak: ad + '.json',
      })),
    }
    expect(validate(result, geo).sonuc?.miou_pct).toBe(50)
    expect(() => validate({ ...result, ornek: true }, geo)).toThrow()
    expect(() => validate({ ...result, kiyas: [] }, geo)).toThrow()
    expect(() =>
      validate({ ...result, sonuc: { ...result.sonuc, metric_tag: '[ZS-EVENT mIoU]' } }, geo),
    ).toThrow()
  })
})
