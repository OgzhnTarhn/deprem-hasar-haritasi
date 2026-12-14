export class Mask {
  opacity = $state(0.72)
  private previous = 0.72

  set(value: number) {
    if (value > 0) this.previous = value
    this.opacity = value
  }

  toggle() {
    this.set(this.opacity > 0 ? 0 : this.previous)
  }
}
