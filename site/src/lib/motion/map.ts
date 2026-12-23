/**
 * The system in motion (FL-M10 T17). The parts are ordinary buttons placed over a canvas; the canvas
 * draws the lines, the light that runs along them and the grid behind. Four stories use the same
 * parts, which move to their new places when the story changes.
 */
import { Stage } from "./stage";

interface Story { places: { id: string; wide: [number, number]; narrow: [number, number] }[]; steps: { from: string; to: string }[] }
interface Part { node: HTMLElement; x: number; y: number; fx: number; fy: number; tx: number; ty: number; on: boolean; glow: number }
type Point = [number, number];
const STEP_MS = 4200;
const RUN_MS = 1500;
const MOVE_MS = 900;
const GRID = 28;

class SystemMap extends Stage {
  private stories!: Story[];
  private parts = new Map<string, Part>();
  private story = 0;
  private step = 0;
  private since = 0;
  private moved = MOVE_MS;
  private ready = false;
  private halo!: HTMLCanvasElement;

  setup(data: { stories: Story[] }) {
    this.stories = data.stories;
    this.querySelectorAll<HTMLElement>("[data-part]").forEach((node) => {
      const id = node.dataset.part!;
      this.parts.set(id, { node, x: 0, y: 0, fx: 0, fy: 0, tx: 0, ty: 0, on: false, glow: 0 });
      node.addEventListener("click", () => {
        const steps = this.stories[this.story].steps;
        const i = steps.findIndex((s) => s.to === id);
        this.setPlaying(false);
        this.go(i < 0 ? steps.findIndex((s) => s.from === id) : i);
      });
    });
    this.onChoice("story", (i) => { this.setPlaying(!this.still); this.tell(i); });
    this.stories.forEach((_, s) => this.onChoice(`step-${s}`, (i) => { this.setPlaying(false); this.go(i); }));
    this.halo = document.createElement("canvas");
    this.halo.width = this.halo.height = 128;
    const g = this.halo.getContext("2d")!;
    const light = g.createRadialGradient(64, 64, 0, 64, 64, 64);
    light.addColorStop(0, "rgba(255, 238, 150, 0.95)");
    light.addColorStop(0.25, "rgba(255, 226, 61, 0.45)");
    light.addColorStop(1, "rgba(255, 226, 61, 0)");
    g.fillStyle = light;
    g.fillRect(0, 0, 128, 128);
    this.classList.add("is-live");
    this.tell(0);
  }

  private tell(story: number) {
    this.story = story;
    this.choose("story", story);
    this.querySelectorAll<HTMLElement>("[data-story]").forEach((list, i) => { list.hidden = i !== story; });
    this.moved = this.ready && !this.still ? 0 : MOVE_MS;
    if (this.w > 0) this.layout();
    this.go(0);
  }

  private go(step: number) {
    this.step = step;
    this.since = 0;
    this.choose(`step-${this.story}`, step);
    // The step's own text, repeated where the eyes are; screen readers read the list.
    const item = this.querySelectorAll(`[data-group="step-${this.story}"] li`)[step];
    this.querySelector(".map__now")!.innerHTML = `<strong>${step + 1}. ${item.querySelector("button")!.textContent}.</strong> <span>${item.querySelector("p")!.textContent}</span>`;
    const { from, to } = this.stories[this.story].steps[step];
    this.parts.forEach((p, id) => {
      p.node.toggleAttribute("data-from", id === from);
      p.node.toggleAttribute("data-to", id === to);
    });
    this.redraw();
  }

  layout() {
    const narrow = this.w < 860;
    this.toggleAttribute("data-narrow", narrow);
    this.toggleAttribute("data-tight", !narrow && this.w < 1010);
    const places = new Map(this.stories[this.story].places.map((p) => [p.id, narrow ? p.narrow : p.wide]));
    this.parts.forEach((p, id) => {
      const place = places.get(id);
      p.on = place !== undefined;
      p.node.toggleAttribute("data-on", p.on);
      (p.node as HTMLButtonElement).disabled = !p.on;
      if (!place) return;
      p.fx = p.x;
      p.fy = p.y;
      p.tx = (place[0] / 100) * this.w;
      p.ty = (place[1] / 100) * this.h;
      if (p.x === 0) { p.fx = p.x = p.tx; p.fy = p.y = p.ty; }
    });
    this.ready = true;
    this.place();
  }

  private place() {
    const k = Math.min(1, this.moved / MOVE_MS);
    const e = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
    this.parts.forEach((p) => {
      if (!p.on) return;
      p.x = p.fx + (p.tx - p.fx) * e;
      p.y = p.fy + (p.ty - p.fy) * e;
      p.node.style.transform = `translate(${p.x.toFixed(1)}px, ${p.y.toFixed(1)}px) translate(-50%, -50%)`;
    });
  }

  /** Points along a smooth line between two parts; a line that goes back bends below them. */
  private line(from: string, to: string): Point[] {
    const a = this.parts.get(from)!;
    const b = this.parts.get(to)!;
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const back = from === "checker" && to === "writer";
    const flat = Math.abs(dx) > Math.abs(dy);
    const bend = this.w < 860 ? 120 : 130;
    const c1: Point = back ? (flat ? [a.x, a.y + bend] : [a.x - bend, a.y]) : flat ? [a.x + dx * 0.55, a.y] : [a.x, a.y + dy * 0.55];
    const c2: Point = back ? (flat ? [b.x, b.y + bend] : [b.x - bend, b.y]) : flat ? [b.x - dx * 0.55, b.y] : [b.x, b.y - dy * 0.55];
    return Array.from({ length: 49 }, (_, i): Point => {
      const t = i / 48;
      const u = 1 - t;
      const at = (n: 0 | 1, p: number, q: number) => u * u * u * p + 3 * u * u * t * c1[n] + 3 * u * t * t * c2[n] + t * t * t * q;
      return [at(0, a.x, b.x), at(1, a.y, b.y)];
    });
  }

  private along(points: Point[], t: number): Point {
    const x = Math.max(0, Math.min(0.9999, t)) * (points.length - 1);
    const i = Math.floor(x);
    const [p, q] = [points[i], points[i + 1]];
    return [p[0] + (q[0] - p[0]) * (x - i), p[1] + (q[1] - p[1]) * (x - i)];
  }

  frame(t: number, dt: number) {
    const { g, w, h, still } = this;
    const { steps } = this.stories[this.story];
    if (this.moved < MOVE_MS) { this.moved += dt; this.place(); }
    if (still) { this.moved = MOVE_MS; this.place(); }
    this.since += dt;
    if (this.playing && !still && this.since > STEP_MS) {
      if (this.step + 1 < steps.length) this.go(this.step + 1);
      else this.tell((this.story + 1) % this.stories.length);
      return;
    }
    const run = still ? 1 : Math.min(1, this.since / RUN_MS);
    const here = steps[this.step];
    const goal = this.parts.get(here.to)!;
    const start = this.parts.get(here.from)!;

    // The grid lights up in a ring that leaves the part where the light arrives.
    const age = this.since - RUN_MS;
    const ring = age > 0 && !still ? age * 0.42 : -1e3;
    for (let y = GRID / 2; y < h; y += GRID) for (let x = GRID / 2; x < w; x += GRID) {
      const near = Math.max(0, 1 - Math.abs(Math.hypot(x - goal.x, y - goal.y) - ring) / 70) * Math.max(0, 1 - ring / 700);
      const drift = 0.5 + 0.5 * Math.sin(t / 1700 + x * 0.013 + y * 0.021);
      g.fillStyle = near > 0.05 ? `rgba(255, 226, 61, ${(0.14 + near * 0.7).toFixed(2)})` : `rgba(159, 199, 209, ${(0.17 + drift * 0.16).toFixed(2)})`;
      const size = 1.7 + near * 2;
      g.fillRect(x - size / 2, y - size / 2, size, size);
    }

    const seen = new Set<string>();
    g.lineCap = "round";
    steps.forEach((s, i) => {
      const key = [s.from, s.to].sort().join(">");
      const back = s.from === "checker" && s.to === "writer";
      if (seen.has(key) && !back) return;
      seen.add(key);
      const points = this.line(s.from, s.to);
      const path = new Path2D();
      points.forEach(([x, y], j) => (j === 0 ? path.moveTo(x, y) : path.lineTo(x, y)));
      g.strokeStyle = "rgba(159, 199, 209, 0.28)";
      g.lineWidth = 1.5;
      g.stroke(path);
      if (i < this.step && !still) this.flow(points, t, "rgba(159, 199, 209, 0.75)", 1);
    });

    const points = this.line(here.from, here.to);
    const lit = new Path2D();
    points.slice(0, Math.max(2, Math.ceil(run * points.length))).forEach(([x, y], j) => (j === 0 ? lit.moveTo(x, y) : lit.lineTo(x, y)));
    g.save();
    g.shadowColor = "#ffe23d";
    g.shadowBlur = 18;
    g.strokeStyle = "rgba(255, 226, 61, 0.9)";
    g.lineWidth = 2.2;
    g.stroke(lit);
    g.restore();
    if (run >= 1 && !still) this.flow(points, t, "#fff6c2", 1.6);

    g.globalCompositeOperation = "lighter";
    const shine = (x: number, y: number, size: number, alpha: number) => {
      g.globalAlpha = alpha;
      g.drawImage(this.halo, x - size / 2, y - size / 2, size, size);
    };
    if (run < 1) {
      for (let i = 0; i < 7; i += 1) { const [x, y] = this.along(points, run - i * 0.035); shine(x, y, 58 - i * 6, 0.9 - i * 0.12); }
    }
    const beat = still ? 0.8 : 0.7 + 0.3 * Math.sin(t / 420);
    shine(start.x, start.y, 230, 0.16);
    shine(goal.x, goal.y, 340, (run < 1 ? run * 0.2 : 0.42) * beat);
    g.globalAlpha = 1;
    g.globalCompositeOperation = "source-over";
  }

  /** Short marks that travel along a line. */
  private flow(points: Point[], t: number, color: string, speed: number) {
    const { g } = this;
    g.strokeStyle = color;
    g.lineWidth = 2.4;
    g.beginPath();
    for (let i = 0; i < 6; i += 1) {
      const at = ((t * speed) / 3800 + i / 6) % 1;
      const [a, b] = [this.along(points, at), this.along(points, at + 0.022)];
      g.moveTo(...a);
      g.lineTo(...b);
    }
    g.stroke();
  }
}

customElements.define("system-map", SystemMap);
