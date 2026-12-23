/**
 * The base of every moving picture (FL-M10 T17): a canvas with one drawing loop. It draws only
 * while it is on screen, follows the color theme, and stands still for visitors who ask their
 * system for less motion. The controls are ordinary buttons on the page.
 */
export interface Palette { ink: string; soft: string; sheet: string; marker: string; onMarker: string }

export abstract class Stage extends HTMLElement {
  canvas!: HTMLCanvasElement;
  g!: CanvasRenderingContext2D;
  w = 0;
  h = 0;
  small = false;
  still = false;
  playing = true;
  colors!: Palette;
  pointer = { x: -1e4, y: -1e4, over: false };
  private seen = false;
  private frameId = 0;
  private last = 0;
  private drop = new AbortController();
  private watchers: { disconnect(): void }[] = [];

  /** Read the page's JSON and wire the controls. */
  abstract setup(data: unknown): void;
  /** Place everything for the current size and state. */
  abstract layout(): void;
  /** Draw one frame; `dt` is 0 when standing still. */
  abstract frame(t: number, dt: number): void;
  onPointer?(): void;
  onPress?(): void;
  onDown?(): void;
  onUp?(): void;

  connectedCallback() {
    this.canvas = this.querySelector("canvas")!;
    this.g = this.canvas.getContext("2d")!;
    const { signal } = this.drop;
    const calm = matchMedia("(prefers-reduced-motion: reduce)");
    const setCalm = () => {
      this.still = calm.matches;
      if (this.still) this.setPlaying(false);
      this.redraw();
    };
    this.still = calm.matches;
    this.setup(JSON.parse(this.querySelector('script[type="application/json"]')!.textContent!));
    this.setPlaying(!this.still);
    calm.addEventListener("change", setCalm, { signal });
    this.querySelector(".motion__play")!.addEventListener("click", () => this.setPlaying(!this.playing), { signal });

    const at = (e: PointerEvent) => {
      const box = this.canvas.getBoundingClientRect();
      this.pointer = { x: e.clientX - box.left, y: e.clientY - box.top, over: true };
      this.onPointer?.();
    };
    const away = () => { this.pointer.over = false; this.onUp?.(); };
    this.canvas.addEventListener("pointermove", at, { signal });
    this.canvas.addEventListener("pointerdown", at, { signal });
    this.canvas.addEventListener("pointerdown", () => this.onDown?.(), { signal });
    this.canvas.addEventListener("pointerup", () => this.onUp?.(), { signal });
    this.canvas.addEventListener("click", () => this.onPress?.(), { signal });
    for (const type of ["pointerleave", "pointercancel"]) this.canvas.addEventListener(type, away, { signal });

    const size = new ResizeObserver(() => this.resize());
    const sight = new IntersectionObserver(([entry]) => { this.seen = entry.isIntersecting; this.redraw(); });
    const theme = new MutationObserver(() => { this.readColors(); this.redraw(); });
    size.observe(this.canvas);
    sight.observe(this.canvas);
    theme.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    this.watchers = [size, sight, theme];
    this.readColors();
    // The number is drawn in this font, so wait for it and place the marks again.
    void document.fonts.load('700 100px "STIX Two Text Variable"', "0123456789,").then(() => this.resize());
  }

  disconnectedCallback() {
    cancelAnimationFrame(this.frameId);
    this.drop.abort();
    this.watchers.forEach((w) => w.disconnect());
  }

  setPlaying(on: boolean) {
    this.playing = on;
    this.querySelector(".motion__play")!.textContent = on ? "Pause" : "Play";
  }

  /** Mark one button of a group as chosen. */
  choose(group: string, index: number) {
    this.querySelectorAll(`[data-group="${group}"] button`).forEach((b, i) => b.setAttribute("aria-pressed", String(i === index)));
  }

  onChoice(group: string, act: (index: number) => void) {
    this.querySelectorAll(`[data-group="${group}"] button`).forEach((b, i) => b.addEventListener("click", () => act(i), { signal: this.drop.signal }));
  }

  say(text: string) {
    const line = this.querySelector(".motion__text")!;
    if (line.textContent !== text) line.textContent = text;
  }

  private readColors() {
    const css = getComputedStyle(this);
    const get = (name: string) => css.getPropertyValue(name).trim();
    this.colors = { ink: get("--ink"), soft: get("--ink-soft"), sheet: get("--sheet"), marker: get("--marker"), onMarker: get("--on-marker") };
  }

  private resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (w === 0) return;
    const ratio = Math.min(devicePixelRatio || 1, 2);
    this.w = w;
    this.h = h;
    this.small = w < 640;
    this.canvas.width = Math.round(w * ratio);
    this.canvas.height = Math.round(h * ratio);
    this.g.setTransform(ratio, 0, 0, ratio, 0, 0);
    this.layout();
    this.redraw();
  }

  /** Start the loop, or draw a single frame when standing still. */
  redraw() {
    cancelAnimationFrame(this.frameId);
    if (this.w === 0) return;
    this.last = 0;
    const loop = (t: number) => {
      const dt = this.last === 0 ? 0 : Math.min(50, t - this.last);
      this.last = t;
      this.g.clearRect(0, 0, this.w, this.h);
      this.frame(t, dt);
      if (this.seen && !this.still) this.frameId = requestAnimationFrame(loop);
    };
    this.frameId = requestAnimationFrame(loop);
  }

  label(size: number, weight = 600) {
    this.g.font = `${weight} ${size}px "Libre Franklin Variable", sans-serif`;
  }
}
