import { describe, expect, it } from 'vitest'
import {
  damageDelta,
  filterTiles,
  number,
  percent,
  pixelShares,
  route,
  selection,
  signed,
  sortTiles,
  validate,
  type Tile,
  type Bundle,
} from './data'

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
  it('Şehir ve kareyi Türkçe klavye gerektirmeden birlikte arar', () => {
    const tile = {
      ...tiles[2],
      properties: { ...tiles[2].properties, ad: 'turkey-earthquake_00000510', sehir: 'Kahramanmaraş' },
    }
    const list = [...tiles, tile]
    for (const query of ['KAHRAMANMARAS 0510', '510  maraş', 'Maraş · Kare 0510']) {
      expect(filterTiles(list, undefined, query, 0, 100, false)).toEqual([tile])
    }
    expect(filterTiles(list, undefined, 'ISLAHIYE', 0, 100, false)).toEqual(tiles.slice(0, 3))
    expect(filterTiles(list, 'Antakya', 'maras', 0, 100, false)).toEqual([])
  })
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
    const bina = { metric_tag: '[FS-EVENT bina-makro-F1]', macro_f1_pct: 55, tiles_with_instances: 3 }
    const withF1 = (score: typeof bina) => validate({ ...result, sonuc: { ...result.sonuc, bina: score } }, geo)
    expect(withF1(bina).sonuc?.bina?.tiles_with_instances).toBe(3)
    expect(() => withF1({ ...bina, tiles_with_instances: 5 })).toThrow()
    expect(() => withF1({ ...bina, metric_tag: '[ZS-EVENT bina-makro-F1]' })).toThrow()
    expect(() => validate({ ...result, ornek: true }, geo)).toThrow()
    expect(() => validate({ ...result, kiyas: [] }, geo)).toThrow()
    expect(() =>
      validate({ ...result, sonuc: { ...result.sonuc, metric_tag: '[ZS-EVENT mIoU]' } }, geo),
    ).toThrow()
  })
  it('Kare sıralama, hasar farkı, piksel payı ve işaretli biçimlendirmeyi doğru hesaplar', () => {
    const rich = [
      {
        type: 'Feature',
        properties: {
          ad: 'tile_b',
          sehir: 'Antakya',
          blok: 'b1',
          hasar_orani: 0.25,
          etiket_hasar_orani: 0.1,
          piksel: { saglam: 150, hasarli: 30, yikik: 20 },
        },
        geometry: { type: 'Polygon', coordinates: [Array(5).fill([0, 0])] },
      },
      {
        type: 'Feature',
        properties: {
          ad: 'tile_a',
          sehir: 'Antakya',
          blok: 'b1',
          hasar_orani: 0.25,
          etiket_hasar_orani: 0.55,
          piksel: { saglam: 0, hasarli: 0, yikik: 0 },
        },
        geometry: { type: 'Polygon', coordinates: [Array(5).fill([0, 0])] },
      },
      {
        type: 'Feature',
        properties: {
          ad: 'tile_c',
          sehir: 'Antakya',
          blok: 'b1',
          hasar_orani: null,
          etiket_hasar_orani: 0.2,
          piksel: { saglam: 10, hasarli: 0, yikik: 0 },
        },
        geometry: { type: 'Polygon', coordinates: [Array(5).fill([0, 0])] },
      },
      {
        type: 'Feature',
        properties: {
          ad: 'tile_d',
          sehir: 'Antakya',
          blok: 'b1',
          hasar_orani: 0.6,
          etiket_hasar_orani: null,
          piksel: { saglam: 40, hasarli: 40, yikik: 20 },
        },
        geometry: { type: 'Polygon', coordinates: [Array(5).fill([0, 0])] },
      },
    ] as Tile[]

    const snapshot = rich.map((t) => t.properties.ad)
    expect(sortTiles(rich, 'damage').map((t) => t.properties.ad)).toEqual(['tile_d', 'tile_a', 'tile_b', 'tile_c'])
    expect(sortTiles(rich, 'diff').map((t) => t.properties.ad)).toEqual(['tile_a', 'tile_b', 'tile_c', 'tile_d'])
    expect(sortTiles(rich, 'id').map((t) => t.properties.ad)).toEqual(['tile_a', 'tile_b', 'tile_c', 'tile_d'])
    expect(rich.map((t) => t.properties.ad)).toEqual(snapshot)

    expect(damageDelta(rich[0])).toBeCloseTo(15, 6)
    expect(damageDelta(rich[1])).toBeCloseTo(-30, 6)
    expect(damageDelta(rich[2])).toBeNull()
    expect(damageDelta(rich[3])).toBeNull()

    expect(pixelShares(rich[0])).toEqual({ saglam: 75, hasarli: 15, yikik: 10 })
    expect(pixelShares(rich[1])).toBeNull()
    expect(pixelShares(tiles[0])).toBeNull()

    expect(signed(15)).toBe('+15,00')
    expect(signed(-30)).toBe('-30,00')
    expect(signed(0)).toBe('0,00')
  })
})
