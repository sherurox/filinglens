/**
 * Eight years in a stack (FL-M10 T17): a page for each fiscal year with one mark for about 50 risk
 * paragraphs, drawn in perspective. The chosen page flies out and one risk is marked on it.
 */
import { Stage } from "./stage";
import type { MarksData } from "./data";

interface Sheet { marks: number[]; out: number; ink: number }
const YEAR_MS = 3400;
const PER_ROW = 15;
const count = (n: number) => n.toLocaleString("en-US");

class YearStack extends Stage {
  private data!: Pick<MarksData, "years" | "categories">;
  private sheets: Sheet[] = [];
  private year = 0;
  private lit = 0;
  private since = 0;
  private yaw = -0.62;
  private goalYaw = -0.62;
  private drag: { x: number; yaw: number; far: number } | null = null;
  private corners = new Map<number, [number, number][]>();
  private totals: number[] = [];

  setup(data: Pick<MarksData, "years" | "categories">) {
    this.data = data;
    this.totals = data.years.map((_, y) => data.categories.reduce((n, c) => n + c.paragraphs[y], 0));
    this.sheets = data.years.map((_, y) => {
      const marks = data.categories.flatMap((c, i) => Array.from({ length: c.marks[y] }, () => ({ i, order: Math.random() })));
      return { marks: marks.sort((a, b) => a.order - b.order).map((m) => m.i), out: 0, ink: 0 };
    });
    this.onChoice("year", (i) => { this.setPlaying(false); this.show(i); });
    this.onChoice("category", (i) => {
      this.lit = i;
      this.choose("category", i);
      this.sheets.forEach((s) => { s.ink = 0; });
      this.tell();
      this.redraw();
    });
    this.show(this.still ? data.years.indexOf(2020) : 0);
  }

  private show(year: number) {
    this.year = year;
    this.since = 0;
    this.choose("year", year);
    this.tell();
    this.redraw();
  }

  private tell() {
    const { years, categories } = this.data;
    const c = categories[this.lit];
    const n = c.paragraphs[this.year];
    this.say(`${c.label}, fiscal ${years[this.year]}`);
    this.querySelector(".stack__count")!.textContent = count(n);
    this.querySelector(".stack__share")!.textContent = `${((100 * n) / this.totals[this.year]).toFixed(1)}% of ${count(this.totals[this.year])} labeled paragraphs`;
    const most = Math.max(...c.paragraphs);
    this.querySelectorAll<HTMLElement>(".stack__bars i").forEach((bar, y) => {
      bar.style.height = `${Math.max(2, (100 * c.paragraphs[y]) / most)}%`;
      bar.toggleAttribute("data-on", y === this.year);
    });
  }

  layout() { this.canvas.style.cursor = "grab"; }

  onDown() { this.drag = { x: this.pointer.x, yaw: this.goalYaw, far: 0 }; }
  onPointer() {
    if (!this.drag) return;
    const dx = this.pointer.x - this.drag.x;
    this.drag.far = Math.max(this.drag.far, Math.abs(dx));
    this.goalYaw = Math.max(-1.1, Math.min(-0.15, this.drag.yaw + dx / 500));
    if (this.still) this.redraw();
  }
  onUp() {
    if (this.drag && this.drag.far < 5) {
      const front = [this.year, ...this.sheets.keys()].find((y) => this.inside(this.corners.get(y) ?? []));
      if (front !== undefined && front !== this.year) { this.setPlaying(false); this.show(front); }
    }
    this.drag = null;
  }

  private inside(shape: [number, number][]) {
    let hit = false;
    const { x, y } = this.pointer;
    for (let a = 0, b = shape.length - 1; a < shape.length; b = a, a += 1) {
      const [x1, y1] = shape[a];
      const [x2, y2] = shape[b];
      if (y1 > y !== y2 > y && x < ((x2 - x1) * (y - y1)) / (y2 - y1) + x1) hit = !hit;
    }
    return hit;
  }

  frame(t: number, dt: number) {
    const { g, w, h, small, still, colors } = this;
    if (this.playing && !still && (this.since += dt) > YEAR_MS) this.show((this.year + 1) % this.sheets.length);
    const ease = still ? 1 : 1 - Math.pow(0.91, dt / 16.7);
    this.yaw += (this.goalYaw - this.yaw) * ease;
    const yaw = this.yaw + (still ? 0 : Math.sin(t / 2600) * 0.05);
    const pitch = 0.2 + (still ? 0 : Math.sin(t / 3400) * 0.025);
    const scale = Math.min(h * 0.62, w * (small ? 0.62 : 0.5));
    const width = 0.74;
    const gap = small ? 0.25 : 0.32;
    const eye = 4.6;
    const cx = w * (small ? 0.47 : 0.48);
    const cy = h * 0.5;
    /** From a point on a sheet to the screen; `o` moves the sheet out of the stack and turns it to us. */
    const project = (x: number, y: number, z: number, o: number): [number, number] => {
      const a = yaw * (1 - 0.72 * o);
      const b = pitch * (1 - 0.8 * o);
      const deep = z * (1 - o);
      const X = x * Math.cos(a) + deep * Math.sin(yaw) + (small ? 0.3 : 0.5) * o;
      const Z = -x * Math.sin(a) + deep * Math.cos(yaw) - 0.75 * o;
      const Y = y * Math.cos(b) - Z * Math.sin(b) * (1 - o);
      const k = eye / (eye + y * Math.sin(b) + Z * Math.cos(b));
      return [cx + X * scale * k, cy + Y * scale * k];
    };
    this.sheets.forEach((s, y) => {
      s.out += ((y === this.year ? 1 : 0) - s.out) * ease;
      s.ink = still ? 1 : y === this.year ? Math.min(1, s.ink + dt / 1100) : Math.max(0, s.ink - dt / 500);
    });
    const lifted = (y: number) => (this.sheets[y].out > 0.12 ? this.sheets[y].out : 0);
    const order = [...this.sheets.keys()].sort((a, b) => lifted(a) - lifted(b) || b - a);
    const rows = 39;
    for (const y of order) {
      const s = this.sheets[y];
      const on = y === this.year;
      const z = (y - (this.sheets.length - 1) / 2) * gap;
      const bob = still ? 0 : Math.sin(t / 1300 + y) * 0.008;
      const at = (u: number, v: number) => project((u - 0.5) * width, v - 0.5 + bob, z, s.out);
      const shape = [at(0, 0), at(1, 0), at(1, 1), at(0, 1)];
      this.corners.set(y, shape);
      const sheet = new Path2D();
      shape.forEach(([px, py], i) => (i === 0 ? sheet.moveTo(px, py) : sheet.lineTo(px, py)));
      sheet.closePath();
      g.fillStyle = colors.sheet;
      g.fill(sheet);
      g.strokeStyle = colors.ink;
      g.lineWidth = on ? 1.8 : 0.9;
      g.stroke(sheet);
      const ink = new Path2D();
      const marked = new Path2D();
      const under = new Path2D();
      s.marks.forEach((c, j) => {
        const u = 0.07 + ((j % PER_ROW) / PER_ROW) * 0.87;
        const v = 0.13 + (Math.floor(j / PER_ROW) / rows) * 0.83;
        const path = c === this.lit && s.ink * 1.25 > v ? marked : ink;
        path.moveTo(...at(u, v));
        path.lineTo(...at(u + 0.043, v));
        if (c !== this.lit) return;
        const sweep = Math.max(0, Math.min(1, (s.ink * 1.25 - v) / 0.14));
        if (sweep > 0) { under.moveTo(...at(u - 0.006, v)); under.lineTo(...at(u - 0.006 + 0.056 * sweep, v)); }
      });
      const thin = small ? 1.1 : 2;
      const stroke = (path: Path2D, color: string, size: number) => { g.strokeStyle = color; g.lineWidth = size; g.stroke(path); };
      stroke(under, colors.marker, small ? 4.5 : 8);
      stroke(marked, colors.onMarker, thin);
      stroke(ink, on ? colors.ink : colors.soft, thin);
      const [lx, ly] = at(0.07, 0.085);
      const [rx, ry] = at(0.6, 0.085);
      g.save();
      g.translate(lx, ly);
      g.rotate(Math.atan2(ry - ly, rx - lx));
      g.fillStyle = colors.ink;
      g.font = `700 ${small ? 14 : 24}px "STIX Two Text Variable", serif`;
      g.fillText(String(this.data.years[y]), 0, 0);
      g.restore();
    }
  }
}

customElements.define("year-stack", YearStack);
