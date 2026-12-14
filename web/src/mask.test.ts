import { expect, it } from 'vitest'
import { Mask } from './mask.svelte'

it('Maskeyi gizleyip açarken seçilen opaklığı korur', () => {
  const mask = new Mask()
  mask.set(0.49)
  mask.toggle()
  expect(mask.opacity).toBe(0)
  mask.toggle()
  expect(mask.opacity).toBe(0.49)
  mask.set(0)
  mask.toggle()
  expect(mask.opacity).toBe(0.49)
})
