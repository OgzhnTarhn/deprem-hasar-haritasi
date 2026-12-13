// Deterministic imaginary neighbourhoods. No BRIGHT imagery, labels or model output.
import { createCanvas } from '@napi-rs/canvas'
import { existsSync, mkdirSync, statSync, writeFileSync } from 'node:fs'

const root = 'fixtures/generated/data'
const palette = { saglam: '#3B8F6B', hasarli: '#E9A23B', yikik: '#B4232F' }
const size = 900
const cities = [
  { ad: 'Antakya', merkez: [36.164, 36.203] },
  { ad: 'Kahramanmaraş', merkez: [36.923, 37.578] },
]
const roofs = [
  '#ad6646',
  '#b5543e',
  '#c8775c',
  '#a95739',
  '#d4bb9c',
  '#c7b8a4',
  '#9c9184',
  '#dbd1bc',
  '#cf8362',
  '#ceb399',
  '#bd6b50',
  '#b5aaa1',
  '#e3d7bd',
  '#ae5036',
]

function draw(id, folder) {
  let seed = 8432 + id
  function random() {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0
    return seed / 4294967296
  }
  const pick = (list) => list[Math.floor(random() * list.length)]
  const make = () => createCanvas(size, size).getContext('2d')
  const [photo, radar, pred, label, heat] = Array.from({ length: 5 }, make)
  const box = (c, x, y, w, h, color) => {
    c.fillStyle = color
    c.fillRect(x, y, w, h)
  }
  for (const c of [photo, radar, pred, label, heat]) {
    c.translate(size / 2, size / 2)
    c.rotate(-0.47 + id * 0.13)
  }
  function tree(x, y, r) {
    const dot = (x, y, r, color) => {
      photo.fillStyle = color
      photo.beginPath()
      photo.arc(x, y, r, 0, 2 * Math.PI)
      photo.fill()
    }
    dot(x + 4, y + 4, r, '#292f24bb')
    dot(x, y, r, pick(['#424935', '#3d4e39', '#656f45', '#6e774b']))
    for (let i = 0; i < 14; i++)
      dot(
        x + (random() - 0.66) * r,
        y + (random() - 0.66) * r,
        random() * r * 0.5,
        pick(['#6d774960', '#95a45d55', '#1f331d66']),
      )
  }
  box(photo, -800, -800, 1600, 1600, '#928e79')
  box(radar, -800, -800, 1600, 1600, '#555555')
  box(heat, -800, -800, 1600, 1600, '#141414')
  const counts = [0, 0, 0],
    trueCounts = [0, 0, 0]
  function building(x, y, w, h) {
    const color = pick(roofs)
    const shadow = random() * 13 + 5
    box(photo, x + shadow * 0.4, y + shadow, w + 2, h + 3, '#201f1eb0')
    box(photo, x - 2, y - 2, w + 4, h + 5, '#5a544a')
    box(photo, x - 1, y - 1, w + 2, h + 2, '#e1d6c3')
    box(photo, x, y, w, h, color)
    box(photo, x, y + h * 0.48, w, h * 0.52, '#331f1860')
    box(photo, x, y + h * 0.47, w, 1, '#f4dcc7bb')
    for (let i = 0; i < w; i += 2) box(photo, x + i, y, 0.8, h, '#41241922')
    for (let i = 0; i < 6; i++) {
      const a = x + random() * (w - 5),
        b = y + random() * (h - 6)
      box(photo, a + 1, b + 3, 4, 3, '#15151699')
      box(photo, a, b, 4, 3, pick(['#e7dcca', '#646970', '#ddd6c3']))
    }
    box(radar, x, y + 6, w, h + 8, '#292929')
    box(radar, x, y, w, h, pick(['#858585', '#464646', '#717171', '#535353']))
    box(radar, x, y - 1, w, 3, '#ededed')
    box(radar, x + 1, y, 3, h, '#dbdbdb')
    box(radar, x + 4, y + 3, w - 7, 3, '#a6a6a6')
    const real = random() < 0.26 ? 2 : random() < 0.4 ? 1 : 0
    const guess = id === 5 ? 0 : random() < 0.35 ? Math.floor(random() * 3) : real
    const colors = Object.values(palette)
    for (const [c, index] of [
      [pred, guess],
      [label, real],
    ]) {
      box(c, x, y, w, h, colors[index] + 'ad')
      c.strokeStyle = colors[index]
      c.lineWidth = 2
      c.strokeRect(x, y, w, h)
    }
    const brightness = real === guess ? 60 : 240
    box(heat, x, y, w, h, 'rgb(' + [brightness, brightness, brightness].join(',') + ')')
    counts[guess] += Math.round(w * h)
    trueCounts[real] += Math.round(w * h)
  }
  // Boulevards, narrow lanes, cars, deep roof shadows and planted courtyards.
  for (let i = -4; i <= 4; i++) {
    const x = i * 170 + 14,
      y = i * 139 + 31,
      width = i === 0 ? 50 : 22
    for (const c of [photo, radar]) {
      box(c, x - width / 2, -800, width, 1600, c === photo ? '#a7a397' : '#393939')
      box(c, x - width / 2 + 3, -800, width - 6, 1600, c === photo ? '#6d706d' : '#252525')
      box(c, -800, y - 10, 1600, 21, c === photo ? '#777976' : '#333333')
    }
    for (let j = -700; j < 700; j += 11) {
      if (random() > 0.55)
        box(photo, x + width / 2 - 8, j, 3, 7, pick(['#504f4b', '#dedbcf', '#404448', '#c6b99c']))
      if (i === 0) {
        box(photo, x - 4, j, 8, 12, '#777959')
        box(photo, x - 13, j, 1, 4, '#e3dccb')
        box(photo, x + 12, j, 1, 4, '#e3dccb')
        tree(x, j, 4)
      }
    }
  }
  for (let i = -4; i < 4; i++)
    for (let j = -5; j < 5; j++) {
      const x = i * 170 + 14 + (i === 0 ? 28 : 14),
        y = j * 139 + 44
      const w = 142 - (i === 0 || i === -1 ? 14 : 0)
      const park = random() < 0.09
      box(photo, x, y, w, 112, park ? '#788057' : pick(['#bfb29c', '#ac9e82', '#988e7c']))
      for (let k = 0; k < (park ? 95 : 24); k++)
        tree(x + random() * w, y + random() * 112, 3 + random() * 9)
      if (park) continue
      for (let row = 0; row < 2; row++) {
        const n = 2 + Math.floor(random() * 3)
        for (let k = 0; k < n; k++) {
          if (random() < 0.1) continue
          const bw = w / n - 6 - random() * 6,
            bh = 24 + random() * 23
          building(x + (k * w) / n + 4, y + row * (105 - bh) + random() * 6, bw, bh)
        }
      }
      for (let k = 0; k < 6; k++) tree(x + random() * w, y + 48 + random() * 12, 3 + random() * 7)
    }
  for (const c of [photo, radar]) {
    const pixels = c.getImageData(0, 0, size, size)
    const d = pixels.data
    for (let i = 0; i < d.length; i += 4) {
      const noise = random() + random() + random() - 1.5
      for (let channel = i; channel < i + 3; channel++)
        d[channel] = c === photo ? d[channel] + noise * 27 : d[channel] * (0.89 + noise * 1.25)
    }
    c.resetTransform()
    c.putImageData(pixels, 0, 0)
  }
  mkdirSync(folder, { recursive: true })
  const save = (c, file, type = 'webp') =>
    writeFileSync(folder + '/' + file + '.' + type, c.canvas.toBuffer('image/' + type, 85))
  save(photo, 'once')
  save(radar, 'sonra')
  save(pred, 'tahmin', 'png')
  save(label, 'etiket', 'png')
  save(heat, 'belirsizlik')
  const small = createCanvas(256, 256)
  small.getContext('2d').drawImage(photo.canvas, 0, 0, 256, 256)
  save(small.getContext('2d'), 'kucuk')
  const ratio = (a) => (a[1] + a[2]) / (a[0] + a[1] + a[2])
  return {
    hasar_orani: ratio(counts),
    etiket_hasar_orani: ratio(trueCounts),
    piksel: Object.fromEntries(Object.keys(palette).map((key, i) => [key, counts[i]])),
  }
}

export function generate() {
  if (
    existsSync(root + '/manifest.json') &&
    statSync(root + '/manifest.json').mtimeMs > statSync('fixtures/generate.mjs').mtimeMs
  )
    return
  const features = []
  const sehirler = cities.map(({ ad, merkez: [lon, lat] }, i) => {
    for (let j = 0; j < 3; j++) {
      const x = lon + (j - 1.5) * 0.004,
        y = lat + (j === 1 ? 0.0005 : -0.0015)
      const name = 'ornek_' + (101 + i * 100 + j)
      const properties = { ad: name, sehir: ad, blok: 'demo', ...draw(i * 3 + j, root + '/kare/' + name) }
      const ring = [
        [x, y],
        [x + 0.0038, y],
        [x + 0.0038, y + 0.003],
        [x, y + 0.003],
        [x, y],
      ]
      features.push({ type: 'Feature', properties, geometry: { type: 'Polygon', coordinates: [ring] } })
    }
    return {
      ad,
      adet: 3,
      merkez: [lon, lat],
      sinir: [
        [lon - 0.006, lat - 0.002],
        [lon + 0.006, lat + 0.004],
      ],
      miou_pct: null,
    }
  })
  const manifest = {
    surum: 1,
    ornek: true,
    sonuc: null,
    kiyas: [],
    sehirler,
    palet: palette,
    sahneler: {
      sehir: cities[0].ad,
      kare: 'ornek_101',
      zor: cities[1].ad,
      yanlis: 'ornek_102',
      kacan: 'ornek_203',
    },
    atif: ['Örnek görüntüler ve işaretler bilgisayarda üretildi. Gerçek bina hasarını göstermez.'],
  }
  writeFileSync(root + '/tiles.geojson', JSON.stringify({ type: 'FeatureCollection', features }))
  writeFileSync(root + '/manifest.json', JSON.stringify(manifest))
}
