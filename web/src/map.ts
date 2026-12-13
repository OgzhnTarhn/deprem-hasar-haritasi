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
) {
  let view = initial
  let loaded = false
  let alive = true
  const map = new maplibregl.Map({
    container: host,
    style: 'https://tiles.openfreemap.org/styles/positron',
    center: data.sehirler[0].merkez,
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
  })
  resize.observe(host)
  const reduced = matchMedia('(prefers-reduced-motion: reduce)')
  const markers: maplibregl.Marker[] = []
  const timer = setTimeout(() => {
    if (alive && !loaded) failed()
  }, 15000)
  map.on('error', (event) => {
    if (alive && !loaded && !('sourceId' in event)) failed()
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
    const wide = !view.compact && width >= 960
    const side = wide ? Math.min(374, width * 0.34) : 0
    const right = wide && selected ? Math.min(424, width * 0.35) : 0
    const pad = width < 600 ? (view.city ? 32 : Math.min(96, width * 0.26)) : 52
    const top = Math.min(pad, host.clientHeight * 0.16)
    const bottom = width < 600 && !view.compact ? 180 : 114
    map.fitBounds(bounds(list), {
      padding: {
        left: side + pad,
        right: right + pad,
        top,
        bottom: Math.min(host.clientHeight * 0.32, bottom),
      },
      maxZoom: selected ? 17.7 : 16,
      duration: animate && !reduced.matches ? 1600 : 0,
    })
  }

  // Only keep image sources for the visible neighbourhood at street scale.
  const rasters = new Set<string>()
  function refreshImages() {
    if (!loaded || !alive) return
    const viewport = map.getBounds()
    const wanted = new Map<string, { tile: Tile; layer: Layer }>()
    if (map.getZoom() >= 15) {
      const candidates = view.tiles.filter((t) => {
        const [sw, , ne] = t.geometry.coordinates[0]
        return (
          sw[0] <= viewport.getEast() &&
          ne[0] >= viewport.getWest() &&
          sw[1] <= viewport.getNorth() &&
          ne[1] >= viewport.getSouth()
        )
      })
      if (view.selected)
        candidates.sort((a, b) => Number(b === view.selected) - Number(a === view.selected))
      for (const tile of candidates.slice(0, 32)) {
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
    for (const [i, marker] of markers.entries()) {
      const count = view.tiles.filter((t) => t.properties.sehir === data.sehirler[i].ad).length
      const el = marker.getElement()
      el.hidden = map.getZoom() > 11 || Boolean(view.city) || count === 0
      el.textContent = data.sehirler[i].ad + ' · ' + count
      el.setAttribute('aria-label', el.textContent + ' kare')
    }
  }
  function update(next: View, first = false) {
    const changed = view.city !== next.city || view.selected !== next.selected || view.tiles !== next.tiles
    view = next
    if (!loaded) return
    if (first || changed) {
      const source = map.getSource('features') as GeoJSONSource
      source.setData({
        type: 'FeatureCollection',
        features: view.tiles.map(({ geometry, properties }) => ({
          type: 'Feature',
          geometry,
          properties: {
            ad: properties.ad,
            sehir: properties.sehir,
            hasar_orani: properties.hasar_orani ?? -1,
          },
        })),
      })
      map.setFilter('selection', ['==', 'ad', view.selected?.properties.ad || ''])
      fit(!first)
    }
    refreshImages()
  }
  map.once('load', () => {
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
      el.textContent = c.ad + ' · ' + c.adet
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
