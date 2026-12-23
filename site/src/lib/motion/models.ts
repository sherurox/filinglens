/** The models up close (FL-M10 T17): the adapter, the reranker and the router. */
import type { Plan } from "../models";
import { apportion } from "./data";
import { chance, glow, LIGHT, smooth } from "./glow";
import { Stage } from "./stage";

const LOOP_MS = 5200;

/** 1,000 cells for all of the model's numbers; the few that training may change are yellow. */
class ModelAdapter extends Stage {
  private data!: { trained: string; all: string; cells: number };
  private clock = 0;
  private cells: { x: number; y: number; on: boolean; seed: number }[] = [];
  private size = 10;
  private yellow!: HTMLCanvasElement;
  private blue!: HTMLCanvasElement;

  setup(data: { trained: string; all: string; cells: number }) {
    this.data = data;
    this.yellow = glow(LIGHT.yellow);
    this.blue = glow(LIGHT.blue);
  }

  layout() {
    const cols = this.small ? 25 : 50;
    const rows = 1000 / cols;
    this.size = Math.min(this.w / cols, this.h / rows);
    const [left, top] = [(this.w - this.size * cols) / 2, (this.h - this.size * rows) / 2];
    const every = 1000 / this.data.cells;
    this.cells = Array.from({ length: 1000 }, (_, i) => ({
      x: left + (Math.floor(i / rows) + 0.5) * this.size,
      y: top + ((i % rows) + 0.5) * this.size,
      on: false,
      seed: chance(i),
    }));
    for (let j = 0; j < this.data.cells; j += 1) this.cells[Math.floor((j + 0.15 + 0.7 * chance(j + 5000)) * every)].on = true;
  }

  frame(_: number, dt: number) {
    const { g, w, size, still, yellow, blue, pointer } = this;
    if (this.playing) this.clock = (this.clock + dt) % LOOP_MS;
    const at = still ? 0.8 : this.clock / LOOP_MS;
    const reading = at < 0.5;
    const front = reading ? -120 + (at / 0.44) * (w + 240) : w + 120 - ((at - 0.5) / 0.44) * (w + 240);
    this.say(still || !reading
      ? `Learning: of ${this.data.all} numbers, only the ${this.data.trained} in the adapter change.`
      : "Reading: a paragraph runs through the whole model.");
    for (const c of this.cells) {
      const away = still ? 1e3 : Math.abs(c.x - front);
      const near = Math.max(0, 1 - away / 110);
      const hover = pointer.over ? Math.max(0, 1 - Math.hypot(c.x - pointer.x, c.y - pointer.y) / 70) : 0;
      if (c.on) {
        const lit = reading ? near : Math.max(near, 0.35);
        const s = size * (0.72 + near * 0.5);
        g.globalCompositeOperation = "lighter";
        g.globalAlpha = 0.35 + lit * 0.65;
        const halo = size * (3.2 + near * 4);
        g.drawImage(yellow, c.x - halo / 2, c.y - halo / 2, halo, halo);
        g.globalCompositeOperation = "source-over";
        g.globalAlpha = 1;
        g.fillStyle = "#ffe23d";
        g.fillRect(c.x - s / 2, c.y - s / 2, s, s);
        continue;
      }
      const light = Math.max(reading ? near * (0.45 + 0.55 * c.seed) : 0, hover);
      g.fillStyle = `rgba(${LIGHT.blue}, ${(0.13 + c.seed * 0.1 + light * 0.75).toFixed(2)})`;
      const s = size * 0.72;
      g.fillRect(c.x - s / 2, c.y - s / 2, s, s);
    }
    if (still) return;
    g.globalCompositeOperation = "lighter";
    g.globalAlpha = 0.28;
    g.drawImage(reading ? blue : yellow, front - 70, -this.h * 0.4, 140, this.h * 1.8);
    g.globalAlpha = 1;
    g.globalCompositeOperation = "source-over";
  }
}

/** 100 marks for 100 test questions, by where the right passage is in the list. */
class ModelRerank extends Stage {
  private data!: { before: number[]; after: number[] };
  private marks: { x: number; y: number; tx: number; ty: number; zone: number; when: number }[] = [];
  private state = 0;
  private since = 0;
  private auto = true;
  private counts = [0, 0, 0];
  private light!: HTMLCanvasElement;
  private static zones = ["In the top 10", "Place 11 to 50", "Not among the 50"];

  setup(data: { before: number[]; after: number[] }) {
    this.data = data;
    this.light = glow(LIGHT.yellow);
    this.marks = Array.from({ length: 100 }, () => ({ x: 0, y: 0, tx: 0, ty: 0, zone: 0, when: 0 }));
    this.onChoice("rank", (i) => { this.auto = false; this.setPlaying(!this.still); this.show(i); });
    this.show(this.still ? 1 : 0);
  }

  private show(state: number) {
    this.state = state;
    this.since = 0;
    this.choose("rank", state);
    const [a, b] = [this.data.before, this.data.after];
    this.say(state === 0
      ? `Search alone puts a right passage in the top 10 for ${a[0]} of 100 questions.`
      : `The reranker reads all 50 passages again and moves the best ones up: ${b[0]} of 100. It can’t help the ${b[2]} that search didn’t find.`);
    if (this.w > 0) this.layout();
    this.redraw();
  }

  layout() {
    const { w, h, small } = this;
    const now = this.state === 0 ? this.data.before : this.data.after;
    const cols = small ? 20 : 34;
    const step = Math.min((w - (small ? 40 : 90)) / cols, h / 14);
    const first = this.marks[0].x === 0;
    this.marks.forEach((m, i) => {
      m.zone = i < now[0] ? 0 : i < now[0] + now[1] ? 1 : 2;
      const k = i - (m.zone === 0 ? 0 : m.zone === 1 ? now[0] : now[0] + now[1]);
      m.tx = (k % cols + 0.5) * step;
      m.ty = this.top(m.zone) + 30 + (Math.floor(k / cols) + 0.5) * step;
      m.when = 300 + (m.tx / w) * 1100;
      if (first || this.still) { m.x = m.tx; m.y = m.ty; }
    });
  }

  private top(zone: number) { return [0, 0.5, 0.77][zone] * this.h; }

  frame(_: number, dt: number) {
    const { g, w, h, small, still } = this;
    if (this.playing) {
      this.since += dt;
      if (this.auto && !still && this.since > 5200) { this.show(1 - this.state); return; }
    }
    const step = this.playing ? dt : 0;
    const now = this.state === 0 ? this.data.before : this.data.after;
    ModelRerank.zones.forEach((name, z) => {
      const y = this.top(z);
      g.fillStyle = "#2c414e";
      if (z > 0) g.fillRect(0, y - 6, w, 1);
      this.label(small ? 13 : 15);
      g.textBaseline = "top";
      g.textAlign = "left";
      g.fillStyle = z === 0 ? "#ffe23d" : "#cbd6db";
      g.fillText(name, 0, y + 6);
      this.counts[z] += (now[z] - this.counts[z]) * (still ? 1 : 1 - Math.pow(0.94, step / 16.7));
      this.label(small ? 26 : 44, 700);
      g.textAlign = "right";
      g.fillText(String(Math.round(this.counts[z])), w, y + 4);
    });
    g.textAlign = "left";
    const size = Math.min((w - (small ? 40 : 90)) / (small ? 20 : 34), h / 14) * 0.62;
    const beam = this.state === 1 && !still ? (this.since - 300) / 1100 : 2;
    for (const m of this.marks) {
      if (this.since > m.when) {
        const k = 1 - Math.pow(0.9, step / 16.7);
        m.x += (m.tx - m.x) * k;
        m.y += (m.ty - m.y) * k;
      }
      const moving = Math.min(1, Math.hypot(m.tx - m.x, m.ty - m.y) / 40);
      if (moving > 0.05 || Math.abs(m.x / w - beam) < 0.04) {
        g.globalCompositeOperation = "lighter";
        g.drawImage(this.light, m.x - size * 1.8, m.y - size * 1.8, size * 3.6, size * 3.6);
        g.globalCompositeOperation = "source-over";
      }
      g.fillStyle = m.zone === 0 ? "#ffe23d" : m.zone === 1 ? "#5aa5f5" : "#5d7380";
      g.fillRect(m.x - size / 2, m.y - size / 2, size, size);
    }
    if (beam > -0.1 && beam < 1.1) {
      g.globalCompositeOperation = "lighter";
      g.drawImage(this.light, beam * w - 40, -h * 0.3, 80, h * 1.6);
      g.globalCompositeOperation = "source-over";
      g.fillStyle = "#fff6c2";
      g.fillRect(beam * w - 1, 0, 2, h);
    }
  }
}

interface RouterData { kinds: string[]; traffic: number[]; backends: string[]; plans: Plan[][] }
interface Ride { kind: number; to: number; start: number; lane: number; share: number }
const DAY_MS = 7600;
const RIDE_MS = 1500;
const KIND_COLORS = ["#5aa5f5", "#ffe23d", "#2bcfae"];
const COLOR_RGB = [LIGHT.blue, LIGHT.yellow, "43, 207, 174"];

/** One day of requests on their way to three places. One light is 10 requests. */
class ModelRouter extends Stage {
  private data!: RouterData;
  private gpu = 0;
  private rule = 0;
  private clock = 0;
  private turn = 0;
  private auto = true;
  private rides: Ride[] = [];
  private halos: HTMLCanvasElement[] = [];
  private static tour = [[0, 0], [1, 1], [1, 0]];

  setup(data: RouterData) {
    this.data = data;
    this.halos = [...COLOR_RGB, LIGHT.orange].map(glow);
    this.onChoice("gpu", (i) => { this.auto = false; this.setPlaying(!this.still); this.show(i, this.rule); });
    this.onChoice("rule", (i) => { this.auto = false; this.setPlaying(!this.still); this.show(this.gpu, i); });
    if (this.still) this.show(1, 0);
    else this.show(0, 0);
  }

  layout() { /* everything is placed in frame() */ }

  private show(gpu: number, rule: number) {
    [this.gpu, this.rule, this.clock] = [gpu, rule, 0];
    this.choose("gpu", gpu);
    this.choose("rule", rule);
    const { cost, flows } = this.data.plans[gpu][rule];
    const total = this.data.traffic.reduce((a, b) => a + b, 0);
    let i = 0;
    this.rides = this.data.kinds.flatMap((_, kind) => {
      const mine = flows.filter((f) => f.kind === kind);
      const marks = apportion(Math.round(this.data.traffic[kind] / 10), mine.map((f) => f.n));
      const list = mine.flatMap((f, j) => Array.from({ length: marks[j] }, () => ({ to: f.to, share: f.n / marks[j] })));
      // Mix the places of one kind, always in the same way.
      return list.map((r, j) => ({ r, key: chance(j + kind * 100) })).sort((a, b) => a.key - b.key)
        .map(({ r }) => ({ ...r, kind, lane: chance(i) - 0.5, start: ((i++ * 10) / total) * (DAY_MS - RIDE_MS - 1400) }));
    });
    const lost = flows.filter((f) => f.to < 0).reduce((n, f) => n + f.n, 0);
    const price = `$${cost.toFixed(2)} a day at list prices`;
    this.say(lost > 0
      ? `The greedy rule gives Gemini’s whole daily limit to the first kind, so ${Math.round(lost)} long summaries find no place.`
      : gpu === 0 ? `GPU on: all ${total} requests have a place, for ${price}. Both rules agree.` : `GPU off: the linear program shares out Gemini’s limit, and all ${total} requests have a place, for ${price}.`);
    this.redraw();
  }

  frame(t: number, dt: number) {
    const { g, w, h, small, still, data } = this;
    if (this.playing) this.clock += dt;
    if (!still && this.clock > DAY_MS) {
      if (this.auto) {
        this.turn = (this.turn + 1) % ModelRouter.tour.length;
        const [gpu, rule] = ModelRouter.tour[this.turn];
        this.show(gpu, rule);
        return;
      }
      this.clock = 0;
    }
    const now = still ? DAY_MS : this.clock;
    const bw = small ? 104 : 168;
    const bh = small ? 58 : 66;
    const y = (i: number) => h * (small ? [0.16, 0.45, 0.74][i] : [0.18, 0.5, 0.82][i]);
    const [x0, x1] = [bw, w - bw];
    const curve = (kind: number, to: number) => {
      const p = new Path2D();
      p.moveTo(x0, y(kind));
      p.bezierCurveTo(x0 + (x1 - x0) * 0.5, y(kind), x0 + (x1 - x0) * 0.5, y(to), x1, y(to));
      return p;
    };
    const point = (kind: number, to: number, k: number) => {
      const u = 1 - k;
      const c = x0 + (x1 - x0) * 0.5;
      return [u * u * u * x0 + 3 * u * u * k * c + 3 * u * k * k * c + k * k * k * x1, y(kind) * (u * u * u + 3 * u * u * k) + y(to) * (3 * u * k * k + k * k * k)];
    };
    data.plans[this.gpu][this.rule].flows.forEach((f) => {
      if (f.to < 0) return;
      g.strokeStyle = `rgba(159, 199, 209, ${still ? 0.7 : 0.3})`;
      g.lineWidth = Math.max(1.5, (f.n / 500) * (small ? 7 : 12));
      g.stroke(curve(f.kind, f.to));
    });
    const sent = [0, 0, 0];
    const arrived = [0, 0, 0];
    const pulse = [0, 0, 0];
    for (const r of this.rides) {
      const age = now - r.start;
      if (age < 0) continue;
      sent[r.kind] += 10;
      const k = age / RIDE_MS;
      if (r.to < 0) {
        const fall = Math.min(1.4, k);
        const px = x0 + 18 + fall * (x1 - x0) * 0.3 + r.lane * (small ? 70 : 130);
        const py = y(r.kind) + fall * fall * h * 0.1 + r.lane * 10;
        g.globalAlpha = still || k > 1.4 ? 0.9 : 1;
        g.drawImage(this.halos[3], px - 11, py - 11, 22, 22);
        g.fillStyle = "#ff8a4c";
        g.fillRect(px - 3.5, py - 3.5, 7, 7);
        g.globalAlpha = 1;
        continue;
      }
      if (k >= 1) { arrived[r.to] += r.share; pulse[r.to] = Math.max(pulse[r.to], 1 - (age - RIDE_MS) / 350); continue; }
      const [px, py] = point(r.kind, r.to, smooth(k) * 0.5 + k * 0.5);
      const drift = r.lane * (small ? 14 : 26) * Math.sin(k * Math.PI);
      g.globalCompositeOperation = "lighter";
      g.drawImage(this.halos[r.kind], px - 13, py + drift - 13, 26, 26);
      g.globalCompositeOperation = "source-over";
      g.fillStyle = KIND_COLORS[r.kind];
      g.fillRect(px - 3.5, py + drift - 3.5, 7, 7);
    }
    const box = (x: number, cy: number, title: string, line: string, edge: string, dead = false) => {
      g.fillStyle = "#0f1e28";
      g.fillRect(x, cy - bh / 2, bw, bh);
      g.strokeStyle = edge;
      g.lineWidth = 1.5;
      g.setLineDash(dead ? [5, 5] : []);
      g.strokeRect(x + 0.75, cy - bh / 2 + 0.75, bw - 1.5, bh - 1.5);
      g.setLineDash([]);
      g.textAlign = "center";
      g.textBaseline = "middle";
      g.fillStyle = dead ? "#8fa1ac" : "#e8eef0";
      this.label(small ? 12 : 16);
      g.fillText(title, x + bw / 2, cy - 13);
      this.label(small ? 11 : 13, 500);
      g.fillStyle = "#cbd6db";
      g.fillText(line, x + bw / 2, cy + 9);
    };
    data.kinds.forEach((name, i) => box(0, y(i), name, `${sent[i]} of ${data.traffic[i]}`, KIND_COLORS[i]));
    data.backends.forEach((name, i) => {
      const dead = i === 0 && this.gpu === 1;
      const n = Math.round(arrived[i]);
      if (pulse[i] > 0 && !still) { g.globalAlpha = pulse[i] * 0.6; g.drawImage(this.halos[1], w - bw * 1.4, y(i) - bh * 1.2, bw * 1.8, bh * 2.4); g.globalAlpha = 1; }
      box(w - bw, y(i), name, dead ? "switched off" : i === 2 ? `${n} of 500` : `${n} requests`, pulse[i] > 0 ? "#ffe23d" : dead ? "#5d7380" : "#7d97a5", dead);
      if (dead) return;
      const full = i === 2 && n >= 499;
      g.fillStyle = full ? "#ff8a4c" : "#ffe23d";
      g.fillRect(w - bw + 8, y(i) + bh / 2 - 9, (bw - 16) * Math.min(1, n / (i === 2 ? 500 : 700)), 4);
    });
    g.textAlign = "left";
    void t;
  }
}

customElements.define("model-adapter", ModelAdapter);
customElements.define("model-rerank", ModelRerank);
customElements.define("model-router", ModelRouter);
