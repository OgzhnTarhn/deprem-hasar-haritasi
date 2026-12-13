export type Theme = 'light' | 'dark'

const STORAGE_KEY = 'theme'

export function getTheme(): Theme {
  try {
    const saved = localStorage.getItem(STORAGE_KEY)
    if (saved === 'light' || saved === 'dark') return saved
  } catch {
    // Ignore storage access errors in SSR or restricted environments.
  }
  try {
    if (typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
      return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
    }
  } catch {
    // Ignore matchMedia errors in SSR or test environments.
  }
  return 'light'
}

export function applyTheme(t: Theme): void {
  if (typeof document !== 'undefined') {
    document.documentElement.dataset.theme = t
    const meta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]')
    if (meta) {
      meta.content = t === 'dark' ? '#191816' : '#faf8f4'
    }
  }
  try {
    localStorage.setItem(STORAGE_KEY, t)
  } catch {
    // Ignore storage persistence errors.
  }
  if (typeof window !== 'undefined' && typeof CustomEvent === 'function') {
    window.dispatchEvent(new CustomEvent('themechange', { detail: t }))
  }
}

export function initTheme(): Theme {
  const theme = getTheme()
  applyTheme(theme)
  return theme
}
