import maplibregl, { type GeoJSONSource, type LngLatBoundsLike } from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import { image, type Tile, type Layer, type Bundle } from './data'

export interface View {
  tiles: Tile[]
  city?: string
  selected?: Tile
  layer: Layer
  compact: boolean
}
export function createMap(
  host: HTMLElement,
  data: Bundle,
  initial: View,
  ready: () => void,
  failed: () => void,
  showImages: (visible: boolean) => void,
) {
  let view = initial
  let loaded = false
  let alive = true
  const map = new maplibregl.Map({
    container: host,
    style: 'https://tiles.openfreemap.org/styles/positron',
    center: data.sehirler.find((c) => c.ad === initial.city)?.merkez ?? data.sehirler[0].merkez,
    zoom: 7,
    attributionControl: false,
    dragRotate: false,
    touchPitch: false,
    keyboard: false,
    scrollZoom: !initial.compact,
    renderWorldCopies: false,
    locale: { 'Map.Title': 'Hasar haritası' },
  })
  map.touchZoomRotate.disableRotation()
  const pan: Record<string, [number, number]> = {
    ArrowUp: [0, -96],
    ArrowDown: [0, 96],
    ArrowLeft: [-96, 0],
    ArrowRight: [96, 0],
  }
  const canvas = map.getCanvas()
  canvas.setAttribute('aria-label', 'Hasar haritası. Kaydırmak için ok tuşlarını kullanın.')
  function panByKey(event: KeyboardEvent) {
    if (event.ctrlKey || event.metaKey || event.altKey || !(event.key in pan)) return
    if (view.selected && (event.key === 'ArrowLeft' || event.key === 'ArrowRight')) return
    event.preventDefault()
    map.panBy(pan[event.key], { duration: reduced.matches ? 0 : 200 })
  }
  canvas.addEventListener('keydown', panByKey)
  const resize = new ResizeObserver(() => {
    map.resize()
    if (loaded && alive) fit(false)
  })
  resize.observe(host)
  const reduced = matchMedia('(prefers-reduced-motion: reduce)')
  const markers: maplibregl.Marker[] = []
  // The local predictions remain usable even when the external basemap is unavailable.
  let localOnly = false
  function useLocalStyle() {
    if (!alive || loaded) return
    if (localOnly) return failed()
    localOnly = true
    map.setStyle({ version: 8, sources: {}, layers: [] }, { diff: false })
  }
  const timer = setTimeout(useLocalStyle, 6000)
  map.on('error', (event) => {
    if (!('sourceId' in event)) useLocalStyle()
  })

  function bounds(tiles: Tile[]): LngLatBoundsLike {
    const b = new maplibregl.LngLatBounds()
    for (const tile of tiles)
      for (const point of tile.geometry.coordinates[0]) b.extend([point[0], point[1]])
    return b
  }
  function fit(animate = true) {
    const selected = view.selected
    const list = selected ? [selected] : view.tiles.length ? view.tiles : data.tiles
    const width = host.clientWidth
    const pad = Math.min(width * 0.16, selected ? 32 : view.city ? 50 : 92)
    const top = Math.min(56, host.clientHeight * 0.12)
    const bottom = matchMedia('(max-width:959px)').matches && !view.compact ? 180 : 116
    map.fitBounds(bounds(list), {
      padding: {
        left: pad,
        right: width < 600 && !view.city ? Math.max(82, pad) : pad,
        top,
        bottom: Math.min(host.clientHeight * 0.32, bottom),
      },
      maxZoom: selected ? 17.7 : 16,
      duration: animate && !reduced.matches ? 650 : 0,
    })
  }

  // Only keep image sources for the visible neighbourhood at street scale.
  const rasters = new Set<string>()
  function refreshImages() {
    if (!loaded || !alive) return
    const viewport = map.getBounds()
    const wanted = new Map<string, { tile: Tile; layer: Layer }>()
    showImages(map.getZoom() >= 15 || !!view.selected)
    if (map.getZoom() >= 15 || view.selected) {
      const candidates = view.tiles.filter((t) => {
        const [sw, , ne] = t.geometry.coordinates[0]
        return (
          sw[0] <= viewport.getEast() &&
          ne[0] >= viewport.getWest() &&
          sw[1] <= viewport.getNorth() &&
          ne[1] >= viewport.getSouth()
        )
      })
      if (view.selected && !candidates.includes(view.selected)) candidates.push(view.selected)
      const center = map.getCenter()
      function distance(tile: Tile) {
        if (tile === view.selected) return -1
        const [sw, , ne] = tile.geometry.coordinates[0]
        return Math.hypot((sw[0] + ne[0]) / 2 - center.lng, (sw[1] + ne[1]) / 2 - center.lat)
      }
      candidates.sort((a, b) => distance(a) - distance(b))
      for (const tile of candidates.slice(0, map.getZoom() >= 15 ? 20 : 1)) {
        const layers: Layer[] =
          view.layer === 'tahmin' || view.layer === 'etiket' ? ['once', view.layer] : [view.layer]
        for (const layer of layers) wanted.set('tile-' + tile.properties.ad + '-' + layer, { tile, layer })
      }
    }
    for (const id of rasters)
      if (!wanted.has(id)) {
        map.removeLayer(id)
        map.removeSource(id)
        rasters.delete(id)
      }
    for (const [id, { tile, layer }] of wanted)
      if (!rasters.has(id)) {
        const ring = tile.geometry.coordinates[0]
        type Point = [number, number]
        const corners = [ring[3], ring[2], ring[1], ring[0]] as [Point, Point, Point, Point]
        map.addSource(id, {
          type: 'image',
          url: new URL(image(tile, layer), document.baseURI).href,
          coordinates: corners,
        })
        map.addLayer(
          {
            id,
            source: id,
            type: 'raster',
            paint: {
              'raster-opacity': layer === 'tahmin' || layer === 'etiket' ? 0.7 : 1,
              'raster-fade-duration': 0,
            },
          },
          'tile-outline',
        )
        rasters.add(id)
      }
    layoutCities()
  }
  function layoutCities() {
    // Keep the dot on the geographic centre. Move just its label to avoid other labels and controls.
    const occupied = [{ x: host.clientWidth - 36, y: 82, w: 64, h: 164 }]
    const gap = 7
    for (const [i, marker] of markers.entries()) {
      const city = data.sehirler[i]
      const count = view.tiles.filter((t) => t.properties.sehir === city.ad).length
      const el = marker.getElement()
      el.hidden = map.getZoom() > 11 || Boolean(view.city) || count === 0
      if (el.hidden) continue
      el.setAttribute('aria-label', city.ad + ' · ' + count + ' kare')
      const label = el.querySelector('span')!
      label.querySelector('b')!.textContent = String(count)
      const { x, y } = map.project(city.merkez)
      const w = label.offsetWidth
      const h = label.offsetHeight
      const right = host.clientWidth - (y < 200 ? 68 : 0)
      const dx = Math.min(right - w / 2 - gap, Math.max(w / 2 + gap, x)) - x
      const offsets = [-1, 1, -3, 3, -5, 5].map((n) => n * (h / 2 + 10))
      const dy = offsets.find((offset) => {
        const cy = y + offset
        return cy > h / 2 && cy < host.clientHeight - h / 2 - 25 && !occupied.some((box) =>
          Math.abs(x + dx - box.x) < (w + box.w) / 2 + gap && Math.abs(cy - box.y) < (h + box.h) / 2 + gap)
      }) ?? offsets[0]
      label.style.transform = `translate(calc(-50% + ${dx}px), calc(-50% + ${dy}px))`
      occupied.push({ x: x + dx, y: y + dy, w, h })
    }
  }
  function update(next: View, first = false) {
    const changed = view.city !== next.city || view.selected !== next.selected || view.tiles !== next.tiles
    const colorChanged = (view.layer === 'etiket') !== (next.layer === 'etiket')
    view = next
    if (!loaded) return
    if (first || changed || colorChanged) {
      const source = map.getSource('features') as GeoJSONSource
      source.setData({
        type: 'FeatureCollection',
        features: view.tiles.map(({ geometry, properties }) => ({
          type: 'Feature',
          geometry,
          properties: {
            ad: properties.ad,
            sehir: properties.sehir,
            hasar_orani: (view.layer === 'etiket' ? properties.etiket_hasar_orani : properties.hasar_orani) ?? -1,
          },
        })),
      })
      map.setFilter('selection', ['==', 'ad', view.selected?.properties.ad || ''])
      if (first || changed) fit(!first)
    }
    refreshImages()
  }
  // Do not wait for every remote font and basemap tile before showing local data.
  map.once('style.load', () => {
    if (!alive) return
    clearTimeout(timer)
    map.addSource('features', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } })
    const low = getComputedStyle(host).getPropertyValue('--low').trim()
    map.addLayer({
      id: 'areas',
      source: 'features',
      type: 'fill',
      paint: {
        'fill-color': [
          'interpolate',
          ['linear'],
          ['number', ['get', 'hasar_orani'], -1],
          -1,
          '#b8b8b8',
          0,
          low,
          0.5,
          data.palet.hasarli,
          1,
          data.palet.yikik,
        ],
        'fill-opacity': 0.85,
      },
    })
    map.addLayer({
      id: 'tile-outline',
      type: 'line',
      source: 'features',
      paint: { 'line-color': '#4b382c', 'line-width': 1 },
    })
    map.addLayer({
      id: 'selection',
      type: 'line',
      source: 'features',
      paint: { 'line-color': '#101010', 'line-width': 3, 'line-dasharray': [3, 2] },
    })
    map.on('click', 'areas', (e) => {
      const p = e.features?.[0]?.properties
      if (p) location.hash = 'kesfet/' + encodeURIComponent(p.sehir) + '/' + encodeURIComponent(p.ad)
    })
    map.on('mouseenter', 'areas', () => {
      map.getCanvas().style.cursor = 'pointer'
    })
    map.on('mouseleave', 'areas', () => {
      map.getCanvas().style.cursor = ''
    })
    for (const c of data.sehirler) {
      const el = document.createElement('a')
      el.className = 'city-marker'
      const label = document.createElement('span')
      label.append(c.ad, document.createElement('b'))
      el.append(label)
      el.href = '#kesfet/' + encodeURIComponent(c.ad)
      markers.push(new maplibregl.Marker({ element: el }).setLngLat(c.merkez).addTo(map))
      el.setAttribute('role', 'link')
    }
    map.on('moveend', refreshImages)
    loaded = true
    update(view, true)
    ready()
  })
  return {
    update,
    fit,
    zoom: (dir: number) => map.zoomTo(map.getZoom() + dir, { duration: reduced.matches ? 0 : 250 }),
    destroy() {
      alive = false
      canvas.removeEventListener('keydown', panByKey)
      clearTimeout(timer)
      resize.disconnect()
      map.remove()
    },
  }
}
export type MapController = ReturnType<typeof createMap>
