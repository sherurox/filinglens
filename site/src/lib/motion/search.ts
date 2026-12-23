/**
 * The search on the Ask page (FL-M10 T17): one mark for every risk paragraph of the chosen company,
 * by fiscal year. It follows the real request: it waits while the service wakes, scans while the
 * answer is written, and then lifts out one passage for each source, in the source's own year.
 */
import { Stage } from "./stage";

interface Mark { x: number; y: number; year: number; seed: number; heat: number }
interface Source { n: number; year: number }
type Data = { years: number[]; paragraphs: Record<string, number[]> };
const LIGHT = "159, 199, 209";

class PassageSearch extends Stage {
  static observedAttributes = ["data-step", "data-ticker", "data-sources"];
  private data?: Data;
  private marks: Mark[] = [];
  private size = { w: 6, h: 2 };
  private lens = { x: 0, y: 0 };
  private sources: (Source & { mark: Mark | null })[] = [];
  private since = 0;
  private names: [string, number][] = [];

  setup(data: Data) {
    this.data = data;
    this.tell();
  }

  attributeChangedCallback(name: string, before: string | null, now: string | null) {
    if (!this.data || before === now) return;
    this.since = 0;
    if (name === "data-ticker") this.marks = [];
    this.tell();
    if (this.w > 0) this.layout();
    this.redraw();
  }

  private get step() { return this.dataset.step ?? "idle"; }

  private tell() {
    const { years, paragraphs } = this.data!;
    const ticker = this.dataset.ticker!;
    const total = (paragraphs[ticker] ?? []).reduce((a, b) => a + b, 0);
    this.sources = (this.dataset.sources ?? "").split(",").filter(Boolean).map((s) => {
      const [n, year] = s.split(":").map(Number);
      return { n, year, mark: null };
    });
    const all = `${ticker}: ${total.toLocaleString("en-US")} risk paragraphs, fiscal ${years[0]} to ${years[years.length - 1]}`;
    this.say(
      this.step === "waking" ? "Contacting the service. It may have to wake up first."
        : this.step === "answering" ? `Searching ${ticker}’s risk paragraphs.`
          : this.sources.length > 0 ? `${this.sources.length} ${this.sources.length === 1 ? "source" : "sources"}, each from the year shown.`
            : `${all}. One mark each.`,
    );
  }

  layout() {
    const { w, h, small } = this;
    const { years, paragraphs } = this.data!;
    const counts = paragraphs[this.dataset.ticker!] ?? [];
    const gap = small ? 6 : 14;
    const wide = (w - 28 - gap * (years.length - 1)) / years.length;
    const high = h - 116;
    const most = Math.max(1, ...counts);
    // The largest marks that fit the fullest year.
    let dx = Math.min(26, wide / 2);
    while (dx > 3 && Math.ceil(most / Math.max(1, Math.floor(wide / dx))) * dx * 0.5 > high) dx -= 0.25;
    const per = Math.max(1, Math.floor(wide / dx));
    const dy = dx * 0.5;
    this.size = { w: dx * 0.74, h: Math.max(1, dy * 0.4) };
    this.names = years.map((y, i) => [small ? `’${String(y).slice(2)}` : String(y), 14 + i * (wide + gap)]);
    const old = this.marks;
    this.marks = counts.flatMap((n, year) => Array.from({ length: n }, (_, j) => ({
      x: 14 + year * (wide + gap) + (j % per) * dx + dx / 2, y: 40 + Math.floor(j / per) * dy, year, seed: Math.random(), heat: 0,
    })));
    if (old.length === this.marks.length) this.marks.forEach((m, i) => { m.seed = old[i].seed; });
    this.sources.forEach((s, i) => {
      const own = this.marks.filter((m) => years[m.year] === s.year);
      s.mark = own.length > 0 ? own[Math.floor(own.length * (0.2 + 0.13 * i)) % own.length] : null;
    });
    if (this.lens.x === 0) this.lens = { x: w / 2, y: h * 0.4 };
  }

  frame(t: number, dt: number) {
    const { g, w, h, small, still, marks, lens, pointer, step } = this;
    this.since += dt;
    const bottom = h - 74;
    const radius = small ? 34 : 52;
    const done = step === "done" && this.sources.length > 0;
    const busy = step === "answering";
    // Scanning goes column by column, up and down; otherwise the lens drifts or follows the pointer.
    const lap = (this.since / 5200) % 1;
    const goal = busy ? { x: lap * w, y: 40 + (0.5 - 0.5 * Math.cos(lap * Math.PI * 16)) * (bottom - 50) }
      : pointer.over ? { x: pointer.x, y: Math.min(bottom, pointer.y) }
        : { x: w * (0.5 + 0.36 * Math.sin(t / 3100)), y: h * 0.36 + Math.sin(t / 1900) * h * 0.16 };
    const ease = still ? 1 : 1 - Math.pow(busy ? 0.82 : 0.95, dt / 16.7);
    lens.x += (goal.x - lens.x) * ease;
    lens.y += (goal.y - lens.y) * ease;
    const wave = step === "waking" && !still;
    const { w: mw, h: mh } = this.size;
    for (const m of marks) {
      const far = Math.hypot(m.x - lens.x, m.y - lens.y);
      const near = !done && !wave && !still && far < radius ? 1 - (far / radius) ** 2 : 0;
      m.heat = Math.max(near, m.heat - dt / 1400);
      let alpha = done ? 0.2 : 0.42;
      if (wave) alpha = 0.16 + 0.4 * Math.max(0, Math.sin(t / 420 - m.x * 0.012 - m.y * 0.006)) ** 3;
      const grow = 1 + near * 0.8;
      g.fillStyle = m.heat > 0.04 ? `rgba(255, 226, 61, ${(0.4 + m.heat * 0.6).toFixed(2)})` : `rgba(${LIGHT}, ${alpha.toFixed(2)})`;
      g.fillRect(m.x - (mw * grow) / 2, m.y - (mh * grow) / 2, mw * grow, mh * grow);
    }
    g.fillStyle = "#cbd6db";
    this.label(small ? 11 : 13);
    g.textAlign = "left";
    for (const [text, x] of this.names) g.fillText(text, x, 24);

    if (!done && !wave) {
      g.beginPath();
      g.arc(lens.x, lens.y, radius, 0, Math.PI * 2);
      g.strokeStyle = "#e8eef0";
      g.lineWidth = small ? 3 : 4;
      g.stroke();
      if (busy) { g.beginPath(); g.arc(lens.x, lens.y, radius + 9, t / 160, t / 160 + 1.8); g.strokeStyle = "#ffe23d"; g.lineWidth = 3; g.stroke(); }
    }
    if (!done) return;
    const slot = Math.min(150, (w - 28) / this.sources.length);
    this.sources.forEach((s, i) => {
      if (!s.mark) return;
      const k = still ? 1 : Math.max(0, Math.min(1, (this.since - 250 - i * 260) / 900));
      const e = 1 - Math.pow(1 - k, 3);
      const x = s.mark.x + (14 + i * slot + slot * 0.42 - s.mark.x) * e;
      const y = s.mark.y + (h - 30 - s.mark.y) * e;
      g.strokeStyle = "rgba(255, 226, 61, 0.55)";
      g.lineWidth = 1.5;
      g.beginPath();
      g.moveTo(s.mark.x, s.mark.y);
      g.quadraticCurveTo(s.mark.x, (s.mark.y + y) / 2 + 20, x, y);
      g.stroke();
      const cw = mw + (slot * 0.84 - mw) * e;
      const ch = mh + (32 - mh) * e;
      g.fillStyle = "#ffe23d";
      g.fillRect(x - cw / 2, y - ch / 2, cw, ch);
      if (e < 0.8) return;
      g.fillStyle = "#13212b";
      this.label(small || slot < 90 ? 11 : 14, 700);
      g.textAlign = "center";
      g.fillText(slot < 90 ? `[${s.n}] ’${String(s.year).slice(2)}` : `[${s.n}]  FY${s.year}`, x, y + 5);
    });
  }
}

customElements.define("passage-search", PassageSearch);
