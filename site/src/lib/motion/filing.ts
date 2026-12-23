/**
 * The marked-up filing on a company page (FL-M10 T17): one block for every labeled risk paragraph.
 * When the year changes, new blocks fly in and get a marker stroke, and blocks that are gone fall
 * out. A block stands for a count, not for one particular paragraph.
 */
import { Stage } from "./stage";

export interface FilingData { ticker: string; years: number[]; rows: { label: string; n: number[] }[]; revenue: (string | null)[]; bars: (number | null)[] }
interface Block { row: number; k: number; x: number; y: number; vx: number; vy: number; tx: number; ty: number; on: boolean; fresh: boolean; alpha: number; ink: number; wait: number }
const YEAR_MS = 3800;

class MarkedFiling extends Stage {
  private data!: FilingData;
  private blocks: Block[] = [];
  private year = 0;
  private since = 0;
  private age = 0;
  private size = 20;
  private lines: { y: number; h: number }[] = [];

  setup(data: FilingData) {
    this.data = data;
    this.blocks = data.rows.flatMap((r, row) => Array.from({ length: Math.max(...r.n) }, (_, k) => ({
      row, k, x: 0, y: 0, vx: 0, vy: 0, tx: 0, ty: 0, on: false, fresh: false, alpha: 0, ink: 0, wait: 0,
    })));
    this.onChoice("year", (i) => { this.setPlaying(false); this.show(i); });
    this.show(this.still ? Math.max(0, data.years.indexOf(2020)) : 0);
  }

  private show(year: number) {
    const { rows, years, revenue, bars } = this.data;
    const before = year > 0 ? year - 1 : null;
    this.year = year;
    this.since = 0;
    this.age = 0;
    this.choose("year", year);
    for (const b of this.blocks) {
      const n = rows[b.row].n[year];
      const was = b.on;
      b.on = b.k < n;
      b.fresh = b.on && before !== null && b.k >= rows[b.row].n[before];
      b.ink = 0;
      if (b.on && !was) { b.wait = 100 + Math.random() * 600; b.x = this.w * (0.7 + Math.random() * 0.5); b.y = -20 - Math.random() * 120; b.vx = b.vy = 0; }
    }
    const total = rows.reduce((a, r) => a + r.n[year], 0);
    let text = `Fiscal ${years[year]}: ${total} labeled risk paragraphs.`;
    if (before !== null) {
      const change = total - rows.reduce((a, r) => a + r.n[before], 0);
      text = `Fiscal ${years[year]}: ${total} labeled risk paragraphs, ${change === 0 ? "as many as" : `${Math.abs(change)} ${change > 0 ? "more" : "fewer"} than`} in ${years[before]}.`;
      const most = rows.reduce((a, r) => (r.n[year] - r.n[before] > a.n[year] - a.n[before] ? r : a));
      const up = most.n[year] - most.n[before];
      if (up > 0) text += ` ${most.label} grew most, by ${up}.`;
    }
    this.say(text);
    const money = this.querySelector(".filing__money");
    if (money) {
      money.querySelector("strong")!.textContent = revenue[year] ?? "not reported";
      money.querySelector<HTMLElement>("i")!.style.width = `${bars[year] ?? 0}%`;
    }
    if (this.w > 0) { this.aim(); this.redraw(); }
  }

  layout() {
    const { w, h, small } = this;
    const left = small ? 0 : 228;
    const area = w - left - 44;
    const most = this.data.rows.map((r) => Math.max(...r.n));
    const extra = small ? 19 : 9; // on a phone the label stands above its blocks
    const need = (s: number) => most.reduce((sum, n) => sum + Math.max(1, Math.ceil(n / Math.max(1, Math.floor(area / s)))) * s * 0.62 + extra, 0);
    this.size = 34;
    while (this.size > 5 && need(this.size) > h) this.size -= 0.5;
    const spare = Math.max(0, h - need(this.size)) / most.length;
    let y = 0;
    this.lines = most.map((n) => {
      const high = Math.max(1, Math.ceil(n / Math.max(1, Math.floor(area / this.size)))) * this.size * 0.62;
      const line = { y: y + (small ? 17 : 0) + spare / 2, h: high };
      y += high + extra + spare;
      return line;
    });
    this.aim();
    if (this.still) for (const b of this.blocks) { b.x = b.tx; b.y = b.ty; b.alpha = b.on ? 1 : 0; b.ink = 1; }
  }

  private aim() {
    const left = this.small ? 0 : 228;
    const per = Math.max(1, Math.floor((this.w - left - 44) / this.size));
    for (const b of this.blocks) {
      const line = this.lines[b.row];
      if (!line) return;
      b.tx = left + (b.k % per) * this.size + this.size / 2;
      b.ty = b.on ? line.y + Math.floor(b.k / per) * this.size * 0.62 + this.size * 0.31 : this.h + 80;
    }
  }

  frame(_: number, dt: number) {
    const { g, w, small, still, colors, pointer, size } = this;
    if (this.playing && !still && (this.since += dt) > YEAR_MS) this.show((this.year + 1) % this.data.years.length);
    this.age += dt;
    const k = dt / 16.7;
    const damp = Math.pow(0.78, k);
    const bw = size * 0.78;
    const bh = size * 0.42;
    const lines = size > 13 ? 3 : size > 8 ? 2 : 1;
    const paint = (b: Block, color: string, part = 1, grow = 0) => {
      g.globalAlpha = b.alpha;
      g.fillStyle = color;
      if (grow > 0) { g.fillRect(b.x - bw / 2 - grow, b.y - bh / 2 - grow, (bw + 2 * grow) * part, bh + 2 * grow); return; }
      for (let i = 0; i < lines; i += 1) g.fillRect(b.x - bw / 2, b.y - bh / 2 + (i * bh) / Math.max(1, lines - 0.55), i === lines - 1 && lines > 1 ? bw * 0.7 : bw, Math.max(1, bh * (lines === 1 ? 0.6 : 0.2)));
    };
    for (const b of this.blocks) {
      if (still) { b.x = b.tx; b.y = b.ty; b.alpha = b.on ? 1 : 0; b.ink = b.fresh ? 1 : 0; }
      else {
        const pull = this.age > b.wait || !b.fresh ? 0.03 * k : 0;
        b.vx += (b.tx - b.x) * (b.on ? pull : 0);
        b.vy += b.on ? (b.ty - b.y) * pull : 0.55 * k;
        if (pointer.over && b.on) {
          const dx = b.x - pointer.x;
          const dy = b.y - pointer.y;
          const far = Math.hypot(dx, dy);
          if (far > 0.1 && far < 60) { b.vx += (dx / far) * (1 - far / 60) * 2.2 * k; b.vy += (dy / far) * (1 - far / 60) * 2.2 * k; }
        }
        b.vx *= damp;
        b.vy *= b.on ? damp : 1;
        b.x += b.vx * k;
        b.y += b.vy * k;
        b.alpha += ((b.on ? 1 : 0) - b.alpha) * (1 - Math.pow(b.on ? 0.85 : 0.96, k));
        if (b.fresh && this.age > b.wait + 700) b.ink = Math.min(1, b.ink + dt / 260);
      }
      if (b.alpha < 0.02) continue;
      if (b.fresh && b.ink > 0) paint(b, colors.marker, b.ink, Math.max(1.5, size * 0.11));
      paint(b, b.fresh && b.ink > 0.5 ? colors.onMarker : b.on ? colors.ink : colors.soft);
    }
    g.globalAlpha = 1;
    g.fillStyle = colors.ink;
    this.data.rows.forEach((r, i) => {
      const line = this.lines[i];
      const now = r.n[this.year];
      const more = this.year > 0 && now > r.n[this.year - 1];
      this.label(small ? 12 : 15, more ? 700 : 500);
      g.textBaseline = "middle";
      g.textAlign = "left";
      if (small) g.fillText(r.label, 0, line.y - 9);
      else g.fillText(r.label, 0, line.y + Math.min(line.h / 2, 12) + 1);
      g.textAlign = "right";
      g.fillText(String(now), w, small ? line.y - 9 : line.y + Math.min(line.h / 2, 12) + 1);
      g.textAlign = "left";
    });
  }
}

customElements.define("marked-filing", MarkedFiling);
