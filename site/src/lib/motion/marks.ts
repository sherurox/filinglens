/**
 * Fine print, taken apart (FL-M10 T17): about 4,000 marks, each for 50 risk paragraphs. They spell
 * the total, then rebuild as years, categories and companies. Springs move them, and the pointer
 * pushes them away.
 */
import { Stage } from "./stage";
import type { MarksData } from "./data";

interface Mark { category: number; year: number; delay: number; x: number; y: number; vx: number; vy: number; tx: number; ty: number }
const SCENES = ["number", "year", "category", "company"] as const;
const SCENE_MS = 5600;
const count = (n: number) => n.toLocaleString("en-US");

class FineMarks extends Stage {
  private data!: MarksData;
  private marks: Mark[] = [];
  private mixed: Mark[] = [];
  private scene = 0;
  private lit = 0;
  private hover = -1;
  private since = 0;
  private started = 0;
  private placed = false;
  private size = { w: 6, h: 2 };
  private goal = { w: 6, h: 2 };
  private grid = { cols: 1, w: 1, h: 1 };
  private names: [string, number, number][] = [];
  private bar!: HTMLElement;

  setup(data: MarksData) {
    this.data = data;
    this.bar = this.querySelector(".motion__time i")!;
    data.categories.forEach((c, category) => c.marks.forEach((n, year) => {
      for (let i = 0; i < n; i += 1) this.marks.push({ category, year, delay: Math.random(), x: 0, y: 0, vx: 0, vy: 0, tx: 0, ty: 0 });
    }));
    this.mixed = [...this.marks].sort((a, b) => a.delay - b.delay);
    this.onChoice("scene", (i) => { this.setPlaying(false); this.show(i); });
    this.onChoice("category", (i) => { this.lit = i; this.choose("category", i); this.tell(); this.redraw(); });
  }

  private show(scene: number) {
    this.scene = scene;
    this.since = 0;
    this.hover = -1;
    this.choose("scene", scene);
    this.tell();
    this.layout();
    if (this.still) this.redraw();
  }

  private tell() {
    const { categories, companies, total, years } = this.data;
    const c = categories[this.lit];
    const at = (year: number) => count(c.paragraphs[years.indexOf(year)]);
    const last = years[years.length - 1];
    const company = companies[this.hover];
    this.say(
      this.scene === 0 ? `${count(total)} risk paragraphs. Each mark stands for about 50 of them.`
        : this.scene === 1 ? `${c.label}: ${at(2019)} paragraphs in fiscal 2019, ${at(2020)} in 2020, ${at(last)} in ${last}.`
          : this.scene === 2 ? `${c.label}: ${count(c.paragraphs.reduce((a, b) => a + b, 0))} paragraphs from ${years[0]} to ${last}.`
            : company ? `${company.name}: ${company.paragraphs === 0 ? "no labeled risk paragraphs" : `${count(company.paragraphs)} labeled risk paragraphs`}.`
              : "One cluster for each company, sized by how much it warns. Point at one, or click to open it.",
    );
  }

  layout() {
    const { w, h, small, marks } = this;
    const { categories, companies, years } = this.data;
    const id = SCENES[this.scene];
    this.names = [];
    if (id === "number") this.spell(count(this.data.total));
    else if (id === "year") {
      const gap = small ? 7 : 26;
      const wide = (w - gap * (years.length - 1)) / years.length;
      const dx = small ? 6 : 11.4;
      const per = Math.max(3, Math.floor(wide / dx));
      const most = Math.max(...years.map((_, y) => categories.reduce((n, c) => n + c.marks[y], 0)));
      const dy = Math.min(small ? 5 : 9, (h - 40) / Math.ceil(most / per));
      const seen = years.map(() => 0);
      this.goal = { w: dx * 0.72, h: dy * 0.42 };
      for (const m of marks) {
        const i = seen[m.year]++;
        m.tx = m.year * (wide + gap) + (i % per) * dx + dx / 2;
        m.ty = h - 34 - Math.floor(i / per) * dy;
      }
      this.names = years.map((y, i) => [String(y), i * (wide + gap), h - 8]);
    } else if (id === "category") {
      const row = h / categories.length;
      const left = small ? 0 : 225;
      const top = small ? 17 : 5;
      const per = small ? 4 : 6;
      const most = Math.max(...categories.map((c) => c.marks.reduce((a, b) => a + b, 0)));
      const dx = (w - left - 8) / Math.ceil(most / per);
      const dy = (row - top - 5) / per;
      const seen = categories.map(() => 0);
      this.goal = { w: dx * 0.76, h: dy * 0.45 };
      for (const m of marks) {
        const i = seen[m.category]++;
        m.tx = left + Math.floor(i / per) * dx + dx / 2;
        m.ty = m.category * row + top + (i % per) * dy + dy / 2;
      }
      this.names = categories.map((c, i) => [c.label, 0, i * row + (small ? 12 : row / 2 + 5)]);
    } else {
      const cols = small ? 15 : 30;
      const cw = w / cols;
      const ch = h / Math.ceil(companies.length / cols);
      const unit = Math.min(cw, ch) / 2 / Math.sqrt(Math.max(...companies.map((c) => c.marks)) + 2);
      this.goal = { w: unit * 1.9, h: unit * 0.8 };
      this.grid = { cols, w: cw, h: ch };
      let next = 0;
      companies.forEach((c, j) => {
        for (let i = 0; i < c.marks; i += 1) {
          const m = this.mixed[next++];
          const turn = i * 2.39996; // the golden angle packs a round cluster
          const far = unit * 1.12 * Math.sqrt(i);
          m.tx = ((j % cols) + 0.5) * cw + Math.cos(turn) * far;
          m.ty = (Math.floor(j / cols) + 0.5) * ch + Math.sin(turn) * far;
        }
      });
    }
    this.canvas.style.cursor = id === "company" ? "pointer" : "default";
    if (!this.placed) for (const m of marks) { m.x = Math.random() * w; m.y = Math.random() * h; }
    if (!this.placed) this.size = { ...this.goal };
    this.placed = true;
    this.started = performance.now();
  }

  /** Put the marks on the pixels of a word, as large as fits. */
  private spell(word: string) {
    const { w, h, small } = this;
    const sheet = document.createElement("canvas");
    sheet.width = Math.round(w);
    sheet.height = Math.round(h);
    const g = sheet.getContext("2d", { willReadFrequently: true })!;
    const font = (px: number) => `700 ${px}px "STIX Two Text Variable", "Times New Roman", serif`;
    g.font = font(100);
    const px = Math.min((w / g.measureText(word).width) * 98, h * 1.12);
    g.font = font(px);
    g.textAlign = "center";
    g.textBaseline = "middle";
    g.fillText(word, w / 2, small ? px * 0.6 : h * 0.53); // near the controls on a phone
    const pixels = g.getImageData(0, 0, sheet.width, sheet.height).data;
    let spots: [number, number][] = [];
    for (let q = small ? 1.6 : 3; q < 14; q += 0.15) {
      spots = [];
      for (let y = q; y < h; y += q) for (let x = q; x < w; x += q * 1.9) {
        if (pixels[(Math.floor(y) * sheet.width + Math.floor(x)) * 4 + 3] > 120) spots.push([x, y]);
      }
      if (spots.length <= this.mixed.length) { this.goal = { w: q * 1.45, h: q * 0.55 }; break; }
    }
    if (spots.length > 0) this.mixed.forEach((m, i) => { [m.tx, m.ty] = spots[i % spots.length]; });
  }

  frame(t: number, dt: number) {
    const { g, marks, colors, small, pointer } = this;
    const id = SCENES[this.scene];
    const k = dt / 16.7;
    const age = t - this.started;
    if (this.still) {
      this.size = this.goal;
      for (const m of marks) { m.x = m.tx; m.y = m.ty; m.vx = 0; m.vy = 0; }
    } else {
      if (this.playing && (this.since += dt) > SCENE_MS) this.show((this.scene + 1) % SCENES.length);
      const ease = 1 - Math.pow(0.95, k);
      this.size = { w: this.size.w + (this.goal.w - this.size.w) * ease, h: this.size.h + (this.goal.h - this.size.h) * ease };
      const reach = small ? 40 : 74;
      const damp = Math.pow(0.8, k);
      for (const m of marks) {
        const pull = Math.max(0, Math.min(1, (age - m.delay * 700) / 500)) * 0.032 * k;
        m.vx += (m.tx - m.x) * pull;
        m.vy += (m.ty + Math.sin(t / 900 + m.tx * 0.012 + m.ty * 0.02) * 1.3 - m.y) * pull;
        if (pointer.over) {
          const dx = m.x - pointer.x;
          const dy = m.y - pointer.y;
          const far = Math.hypot(dx, dy);
          if (far > 0.1 && far < reach) {
            const push = ((reach - far) / reach) * 2.4 * k;
            m.vx += (dx / far) * push;
            m.vy += (dy / far) * push;
          }
        }
        m.vx *= damp;
        m.vy *= damp;
        m.x += m.vx * k;
        m.y += m.vy * k;
      }
    }
    const mw = this.size.w;
    const mh = Math.max(0.8, this.size.h);
    const lit = id === "company" ? -1 : this.lit; // which company has which category is not shown
    const bw = mw + (id === "category" ? 1.5 : 4);
    const bh = Math.max(mh * 2.4, small ? 3 : 5.4);
    g.fillStyle = colors.marker;
    for (const m of marks) if (m.category === lit) g.fillRect(m.x - bw / 2, m.y - bh / 2, bw, bh);
    g.fillStyle = colors.onMarker;
    for (const m of marks) if (m.category === lit) g.fillRect(m.x - mw / 2, m.y - mh / 2, mw, mh);
    g.fillStyle = colors.ink;
    for (const m of marks) if (m.category !== lit) g.fillRect(m.x - mw / 2, m.y - mh / 2, mw, mh);
    g.globalAlpha = this.still ? 1 : Math.max(0, Math.min(1, (age - 900) / 500));
    this.label(small ? 12 : 15);
    for (const [text, x, y] of this.names) g.fillText(text, x, y);
    g.globalAlpha = 1;
    this.bar.style.transform = `scaleX(${this.playing ? this.since / SCENE_MS : 0})`;
  }

  private companyAt(): number {
    if (SCENES[this.scene] !== "company") return -1;
    const { cols, w, h } = this.grid;
    const i = Math.floor(this.pointer.y / h) * cols + Math.floor(this.pointer.x / w);
    return i >= 0 && i < this.data.companies.length ? i : -1;
  }

  onPointer() {
    const i = this.companyAt();
    if (i >= 0 && i !== this.hover) { this.hover = i; this.since = 0; this.tell(); }
  }

  onPress() {
    const i = this.companyAt();
    if (i >= 0) location.assign(this.data.companies[i].href);
  }
}

customElements.define("fine-marks", FineMarks);
