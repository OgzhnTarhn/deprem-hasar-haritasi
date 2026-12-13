import { mount } from 'svelte'
import '@fontsource-variable/inter/wght.css'
import '@fontsource-variable/source-serif-4/wght.css'
import '@fontsource-variable/source-serif-4/wght-italic.css'
import '@fontsource/jetbrains-mono/latin-400.css'
import '@fontsource/jetbrains-mono/latin-ext-400.css'
import './styles/tokens.css'
import './styles/base.css'
import { initTheme } from './theme'
import App from './App.svelte'

initTheme()
mount(App, { target: document.getElementById('app')! })
