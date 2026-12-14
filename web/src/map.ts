import * as maplibregl from 'maplibre-gl'
import type { GeoJSONSource, LngLatBoundsLike } from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import { image, type Tile, type Layer, type Bundle } from './data'
import { basemapTheme, prepareBasemap } from './basemap'

export interface View {
  tiles: Tile[]
  city?: string
  selected?: Tile
  layer: Layer
  compact: boolean
  maskOpacity: number
}
export function createMap(
  host: HTMLElement,
  data: Bundle,
  initial: View,
  ready: () => void,
  failed: () => void,
  showImages: (visible: boolean) => void,
  onHover?: (tile: Tile | null) => void,
) {
  let view = initial
  let loaded = false
  let alive = true
  const map = new maplibregl.Map({
    container: host,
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
  let lastWidth = host.clientWidth
  const resize = new ResizeObserver(() => {
    const widthChanged = lastWidth !== host.clientWidth
    lastWidth = host.clientWidth
    map.resize()
    if (!loaded || !alive) return
    // The drawer changes the canvas width after selection. Fit using the new viewport.
    if (widthChanged && view.selected && lastWidth > 0) fit(false)
    layoutCities()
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
  map.setStyle('https://tiles.openfreemap.org/styles/positron', {
    transformStyle: (_, style) => prepareBasemap(style),
  })

  function bounds(tiles: Tile[]): LngLatBoundsLike {
    const b = new maplibregl.LngLatBounds()
    for (const tile of tiles)
      for (const point of tile.geometry.coordinates[0]) b.extend([point[0], point[1]])
    return b
  }
  function fit(animate = true) {
    const selected = view.selected
    let list = selected ? [selected] : view.tiles
    if (!list.length) {
      list = view.city ? data.tiles.filter((t) => t.properties.sehir === view.city) : data.tiles
      if (!list.length) return
    }
    const width = host.clientWidth
    if (!width || !host.clientHeight) return
    if (map.getCanvas().clientWidth !== width) map.resize()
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
              'raster-opacity': layer === 'tahmin' || layer === 'etiket' ? (view.maskOpacity ?? 0.72) : 1,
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
      const right = host.clientWidth - (y < 210 ? 74 : 8)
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
  function readThemeColors() {
    const styles = getComputedStyle(host)
    const dark = document.documentElement.dataset.theme === 'dark'
    const low = styles.getPropertyValue('--low').trim() || (dark ? '#3a342c' : '#f3e9d9')
    const nodata = styles.getPropertyValue('--nodata').trim() || (dark ? '#6b655e' : '#b8b8b8')
    const accent = styles.getPropertyValue('--accent').trim() || (dark ? '#ffaf70' : '#a34808')
    return { low, nodata, accent }
  }
  function areaFillColor(): maplibregl.ExpressionSpecification {
    const { low, nodata } = readThemeColors()
    const ratio: maplibregl.ExpressionSpecification = ['number', ['get', 'hasar_orani'], -1]
    return [
      'case',
      ['<', ratio, 0],
      nodata,
      [
        'interpolate',
        ['linear'],
        ratio,
        0,
        low,
        0.15,
        '#f0c475',
        0.3,
        data.palet.hasarli,
        0.6,
        data.palet.yikik,
      ],
    ]
  }
  let hoveredAd = ''
  function clearHover() {
    map.getCanvas().style.cursor = ''
    if (!hoveredAd) return
    hoveredAd = ''
    if (map.getLayer('hover-outline')) map.setFilter('hover-outline', ['==', 'ad', ''])
    onHover?.(null)
  }
  let setBasemapTheme: ReturnType<typeof basemapTheme>
  const themeObserver = new MutationObserver(() => {
    if (!alive || !loaded) return
    setBasemapTheme(document.documentElement.dataset.theme === 'dark')
    const { accent } = readThemeColors()
    if (map.getLayer('areas')) map.setPaintProperty('areas', 'fill-color', areaFillColor())
    if (map.getLayer('hover-outline')) map.setPaintProperty('hover-outline', 'line-color', accent)
  })
  themeObserver.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ['data-theme'],
  })
  function update(next: View, first = false) {
    const changed = view.city !== next.city || view.selected !== next.selected || view.tiles !== next.tiles
    const colorChanged = (view.layer === 'etiket') !== (next.layer === 'etiket')
    const layerChanged = view.layer !== next.layer
    const opacityChanged = view.maskOpacity !== next.maskOpacity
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
      const selectedAd = view.selected?.properties.ad || ''
      map.setFilter('selection-halo', ['==', 'ad', selectedAd])
      map.setFilter('selection', ['==', 'ad', selectedAd])
      if (hoveredAd && !view.tiles.some((t) => t.properties.ad === hoveredAd)) clearHover()
      if (first || changed) fit(!first)
    }
    if (opacityChanged) {
      for (const id of rasters) {
        if ((id.endsWith('-tahmin') || id.endsWith('-etiket')) && map.getLayer(id)) {
          map.setPaintProperty(id, 'raster-opacity', view.maskOpacity)
        }
      }
    }
    if (first || changed || layerChanged) refreshImages()
  }
  // Do not wait for every remote font and basemap tile before showing local data.
  map.once('style.load', () => {
    if (!alive) return
    clearTimeout(timer)
    setBasemapTheme = basemapTheme(map)
    setBasemapTheme(document.documentElement.dataset.theme === 'dark')
    map.addSource('features', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } })
    const { accent } = readThemeColors()
    map.addLayer({
      id: 'areas',
      source: 'features',
      type: 'fill',
      paint: {
        'fill-color': areaFillColor(),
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
      id: 'hover-outline',
      type: 'line',
      source: 'features',
      filter: ['==', 'ad', ''],
      paint: { 'line-color': accent, 'line-width': 2.2, 'line-opacity': 0.95 },
    })
    map.addLayer({
      id: 'selection-halo',
      type: 'line',
      source: 'features',
      filter: ['==', 'ad', ''],
      paint: { 'line-color': '#ffffff', 'line-width': 5, 'line-opacity': 0.9 },
    })
    map.addLayer({
      id: 'selection',
      type: 'line',
      source: 'features',
      filter: ['==', 'ad', ''],
      paint: { 'line-color': '#1c1917', 'line-width': 2.5, 'line-dasharray': [3, 2] },
    })
    map.on('click', 'areas', (e) => {
      const p = e.features?.[0]?.properties
      if (p) location.hash = 'kesfet/' + encodeURIComponent(p.sehir) + '/' + encodeURIComponent(p.ad)
    })
    map.on('mouseenter', 'areas', () => {
      map.getCanvas().style.cursor = 'pointer'
    })
    map.on('mousemove', 'areas', (e) => {
      map.getCanvas().style.cursor = 'pointer'
      const ad = e.features?.[0]?.properties?.ad as string | undefined
      if (!ad) return clearHover()
      if (ad === hoveredAd) return
      hoveredAd = ad
      map.setFilter('hover-outline', ['==', 'ad', ad])
      onHover?.(view.tiles.find((t) => t.properties.ad === ad) ?? null)
    })
    map.on('mouseleave', 'areas', clearHover)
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
    map.on('zoomend', layoutCities)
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
      themeObserver.disconnect()
      resize.disconnect()
      map.remove()
    },
  }
}
export type MapController = ReturnType<typeof createMap>
