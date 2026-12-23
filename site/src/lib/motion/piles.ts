/**
 * Compare in motion (FL-M10 T17): 100 marks for each company, one for each percent of its risk
 * paragraphs, in the row of their category. A new company's marks are the old one's: they fly to
 * their new rows. React sets data-companies; this draws.
 */
import { apportion } from "./data";
import { Stage } from "./stage";

export interface Pile { slot: number; ticker: string; shares: number[] }
interface Mark { slot: number; row: number; k: number; x: number; y: number; vx: number; vy: number; tx: number; ty: number; seed: number; on: boolean; alpha: number }
const ROW_MS = 2600;
const COLORS = ["#5aa5f5", "#ff8a4c", "#2bcfae"];

class ComparePiles extends Stage {
  static observedAttributes = ["data-companies"];
  private labels: string[] = [];
  private piles: Pile[] = [];
  private marks: Mark[] = [];
  private row = 0;
  private since = 0;
  private age = 0;
  private unit = 10;

  setup(data: { labels: string[] }) {
    this.labels = data.labels;
    this.marks = [0, 1, 2].flatMap((slot) => Array.from({ length: 100 }, (_, k) => ({ slot, row: 0, k, x: 0, y: 0, vx: 0, vy: 0, tx: 0, ty: 0, seed: Math.random(), on: false, alpha: 0 })));
    this.read();
  }

  attributeChangedCallback(_: string, before: string | null, now: string | null) {
    if (this.labels.length === 0 || before === now) return;
    this.read();
    if (this.w > 0) this.layout();
    this.redraw();
  }

  private read() {
    this.piles = JSON.parse(this.dataset.companies ?? "[]") as Pile[];
    for (const slot of [0, 1, 2]) {
      const pile = this.piles.find((p) => p.slot === slot);
      const mine = this.marks.filter((m) => m.slot === slot);
      mine.forEach((m) => { m.on = pile !== undefined; });
      if (!pile) continue;
      let i = 0;
      apportion(100, pile.shares).forEach((n, row) => { for (let k = 0; k < n; k += 1) Object.assign(mine[i++], { row, k }); });
    }
    this.age = 0;
    this.tell();
  }

  private tell() {
    const parts = this.piles.map((p) => `${p.ticker} ${(100 * p.shares[this.row]).toFixed(0)}%`);
    this.say(parts.length === 0 ? "Choose a company to start." : `${this.labels[this.row]}: ${parts.join(", ")}.`);
  }

  layout() {
    const { w, h, small, piles, labels } = this;
    const left = small ? 0 : 235;
    const high = h / labels.length;
    const top = small ? 17 : 5;
    const most = Math.max(20, ...piles.flatMap((p) => p.shares.map((s) => Math.ceil(s * 100) + 1)));
    const lane = (high - top - 5) / Math.max(1, piles.length);
    this.unit = (w - left - 8) / most;
    for (const m of this.marks) {
      const at = piles.findIndex((p) => p.slot === m.slot);
      m.tx = left + (m.k + 0.5) * this.unit;
      m.ty = at < 0 ? h + 60 : m.row * high + top + (at + 0.5) * lane;
      if (m.x === 0) { m.x = Math.random() * w; m.y = -30 - Math.random() * 200; }
      if (this.still) { m.x = m.tx; m.y = m.ty; }
    }
  }

  onPointer() {
    const row = Math.floor((this.pointer.y / this.h) * this.labels.length);
    if (row === this.row || row < 0 || row >= this.labels.length) return;
    this.row = row;
    this.since = 0;
    this.tell();
    if (this.still) this.redraw();
  }

  frame(t: number, dt: number) {
    const { g, w, h, small, still, labels, piles } = this;
    const high = h / labels.length;
    if (this.playing && !still && !this.pointer.over && (this.since += dt) > ROW_MS) {
      this.since = 0;
      this.row = (this.row + 1) % labels.length;
      this.tell();
    }
    this.age += dt;
    g.fillStyle = "rgba(255, 226, 61, 0.1)";
    g.fillRect(0, this.row * high, w, high - 2);
    this.label(small ? 12 : 15);
    g.textBaseline = "middle";
    labels.forEach((text, i) => {
      g.fillStyle = i === this.row ? "#ffe23d" : "#cbd6db";
      g.fillText(text, small ? 2 : 8, i * high + (small ? 9 : high / 2));
    });
    const k = dt / 16.7;
    const damp = Math.pow(0.8, k);
    const lane = (high - (small ? 17 : 5) - 5) / Math.max(1, piles.length);
    const mh = Math.min(7, lane * 0.55);
    for (const m of this.marks) {
      if (still) { m.x = m.tx; m.y = m.ty; m.alpha = m.on ? 1 : 0; }
      else {
        const pull = this.age > m.seed * 600 ? 0.028 * k : 0;
        const lift = m.row === this.row ? Math.sin(t / 260 - m.k * 0.35) * 1.6 : 0;
        m.vx += (m.tx - m.x) * pull;
        m.vy += (m.ty + lift - m.y) * pull * (m.row === this.row ? 2 : 1);
        m.vx *= damp;
        m.vy *= damp;
        m.x += m.vx * k;
        m.y += m.vy * k;
        m.alpha += ((m.on ? 1 : 0) - m.alpha) * (1 - Math.pow(0.93, k));
      }
      if (m.alpha < 0.02) continue;
      g.globalAlpha = m.alpha * (m.row === this.row ? 1 : 0.72);
      g.fillStyle = COLORS[m.slot];
      g.fillRect(m.x - this.unit * 0.38, m.y - mh / 2, this.unit * 0.76, mh);
    }
    g.globalAlpha = 1;
  }
}

customElements.define("compare-piles", ComparePiles);
