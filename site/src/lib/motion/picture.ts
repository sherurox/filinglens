/**
 * The small pictures on the document pages (FL-M10 T17): one element, one scene for each kind.
 * Where a light is depends only on the clock, so a scene can stop, go on and start again.
 */
import { glow, LIGHT, smooth } from "./glow";
import { Stage } from "./stage";

interface Lane { label: string; rate: number; per: number; text: string; main?: boolean }
interface Row { label: string; n: number; total: number; text: string; main?: boolean; miss?: boolean }
interface Scene {
  kind: "pace" | "cells" | "scan" | "sheets" | "meter" | "fork";
  lanes: Lane[]; stop: number | null; unit: string; rows: Row[]; items: string[]; done: string;
  sheets: { title: string; text: string }[]; requests: number; list: number; digits: number;
}
const MARK = "#ffe23d";
const INK = "#e8eef0";
const SOFT = "#cbd6db";

class PagePicture extends Stage {
  private data!: Scene;
  private clock = 0;
  private halos!: Record<"yellow" | "orange" | "blue", HTMLCanvasElement>;
  private stops: { y: number; chosen: boolean; node: HTMLElement }[] = [];

  setup(data: Scene) {
    this.data = data;
    this.halos = { yellow: glow(LIGHT.yellow), orange: glow(LIGHT.orange), blue: glow(LIGHT.blue) };
  }

  layout() {
    if (this.data.kind !== "fork") return;
    const top = this.canvas.getBoundingClientRect().top;
    this.stops = [...this.querySelectorAll<HTMLElement>(".fork li")].map((node) => {
      const box = node.getBoundingClientRect();
      return { y: box.top - top + Math.min(box.height / 2, 22), chosen: node.hasAttribute("data-chosen"), node };
    });
  }

  frame(t: number, dt: number) {
    if (this.playing) this.clock += dt;
    this.g.textBaseline = "middle";
    this[this.data.kind](this.still ? 1e7 : this.clock, t);
    this.g.globalAlpha = 1;
    this.g.textAlign = "left";
  }

  private light(x: number, y: number, size: number, color: "yellow" | "orange" | "blue", alpha = 1) {
    const { g } = this;
    g.globalCompositeOperation = "lighter";
    g.globalAlpha = alpha;
    g.drawImage(this.halos[color], x - size / 2, y - size / 2, size, size);
    g.globalCompositeOperation = "source-over";
    g.globalAlpha = 1;
  }

  private write(text: string, x: number, y: number, size: number, color: string, weight = 600, align: CanvasTextAlign = "left") {
    this.label(size, weight);
    this.g.fillStyle = color;
    this.g.textAlign = align;
    this.g.fillText(text, x, y);
  }

  /** Lights that pass at exactly the measured rate. */
  private pace(now: number) {
    const { g, w, h, small, still, data } = this;
    const ms = still ? 3000 : now;
    const high = h / data.lanes.length;
    const gate = w * 0.62;
    const speed = w / 2600;
    data.lanes.forEach((lane, i) => {
      const y = i * high + high * 0.62;
      const every = (1000 * lane.per) / lane.rate;
      const last = Math.floor(ms / every);
      this.write(lane.label, 0, i * high + 10, small ? 13 : 15, lane.main ? MARK : INK);
      const passed = Math.min(data.stop ?? Infinity, last * lane.per);
      this.write(`${passed.toLocaleString("en-US")} ${data.unit}`, w, i * high + 10, small ? 13 : 15, lane.main ? MARK : SOFT, 600, "right");
      g.fillStyle = "#22343f";
      g.fillRect(0, y - 0.5, w, 1);
      // A light is at the gate at the moment it is counted.
      const most = Math.ceil(gate / speed / every);
      for (let k = last + most; k > 0 && ms - k * every < (w - gate) / speed; k -= 1) {
        const x = gate + (ms - k * every) * speed;
        if (x < 0 || k * lane.per > (data.stop ?? Infinity)) continue;
        const near = Math.max(0, 1 - Math.abs(x - gate) / 26);
        const after = x >= gate;
        const size = 6 + near * 4;
        if (data.lanes.length === 1 || near > 0 || k % 3 === 0) this.light(x, y, size * 4.2, after ? "yellow" : "blue", 0.8);
        g.fillStyle = after ? MARK : "#8fc4e2";
        g.fillRect(x - size / 2, y - size / 2, size, size);
      }
      g.fillStyle = lane.main ? MARK : "#7d97a5";
      g.fillRect(gate - 1, y - high * 0.26, 2, high * 0.52);
    });
  }

  /** Rows of cells; a beam lights those that count. */
  private cells(now: number) {
    const { g, w, h, small, still, data } = this;
    const loop = 7500;
    const at = still ? 1 : Math.min(1, (now % loop) / 2300);
    const beam = smooth(at) * w * 1.06;
    const high = h / data.rows.length;
    const tight = high < 45;
    const left = tight ? (small ? 46 : 70) : 0;
    const right = tight ? (small ? 52 : 70) : 0;
    data.rows.forEach((row, i) => {
      const y = i * high;
      const step = tight ? Math.min((w - left - right) / Math.max(...data.rows.map((r) => r.total)), 60) : w / row.total;
      this.write(row.label, 0, tight ? y + high / 2 : y + 10, small ? 13 : 15, row.main ? MARK : INK);
      this.write(row.text, w, tight ? y + high / 2 : y + 10, small ? 14 : 18, row.main ? MARK : INK, 700, "right");
      const top = tight ? y + high * 0.16 : y + 24;
      const tall = tight ? high * 0.68 : Math.min(20, high - 34);
      for (let k = 0; k < row.total; k += 1) {
        const x = left + k * step;
        const on = x < beam;
        const lit = k < row.n;
        const near = at < 1 ? Math.max(0, 1 - Math.abs(x - beam) / 46) : 0;
        const wave = still || !lit ? 0 : Math.max(0, 1 - Math.abs(((now * 0.24) % (w + 900)) - x) / 60) * 0.5;
        if (near > 0.15 && lit) this.light(x + step / 2, top + tall / 2, tall * 2.4, row.main ? "yellow" : "blue", near);
        g.fillStyle = !on ? "#1b2c38" : lit ? (row.main ? MARK : "#6fb2dd") : row.miss ? "#ff8a4c" : "#2c414e";
        g.globalAlpha = on && !lit && row.miss ? 0.75 : 1;
        g.fillRect(x, top - wave * 4, Math.max(1, step - Math.max(1, step * 0.22)), tall);
        g.globalAlpha = 1;
      }
    });
  }

  /** Real numbers or file names on a board; a beam checks them, one board after the other. */
  private scan(now: number) {
    const { g, w, h, small, still, data } = this;
    const wide = Math.max(...data.items.map((s) => s.length)) > 16;
    const cols = wide ? (small ? 2 : 3) : small ? 4 : 7;
    const high = small ? 22 : 25;
    const rowsN = Math.floor((h - 26) / high);
    const page = cols * rowsN;
    const pages = Math.ceil(data.items.length / page);
    const each = 3600;
    const p = still ? 0 : Math.floor(now / each) % pages;
    const at = still ? 1 : Math.min(1, ((now % each) / each) * 1.25);
    const list = data.items.slice(p * page, (p + 1) * page);
    let ok = 0;
    list.forEach((item, i) => {
      const k = (i + 0.5) / list.length;
      const seen = k < at;
      if (seen) ok += 1;
      const near = still ? 0 : Math.max(0, 1 - Math.abs(k - at) * 12);
      const x = (i % cols) * (w / cols);
      const y = Math.floor(i / cols) * high + high / 2;
      if (near > 0.2) this.light(x + 24, y, 80, "yellow", near * 0.6);
      const most = Math.floor((w / cols - 18) / (small ? 6.8 : 7.8));
      this.write(item.length > most ? `${item.slice(0, most - 1)}…` : item, x + 12, y, small ? 12 : 14, near > 0.2 ? MARK : seen ? INK : "#7f95a2", near > 0.2 ? 700 : 500);
      g.fillStyle = seen ? MARK : "#2c414e";
      g.fillRect(x, y - 3, 6, 6);
    });
    this.write(`${p * page + ok} of ${data.items.length} ${data.done}`, w, h - 9, small ? 14 : 17, MARK, 700, "right");
  }

  private wrap(text: string, most: number): string[] {
    const lines = [""];
    for (const word of text.split(" ")) {
      const next = `${lines.at(-1)} ${word}`.trim();
      if (this.g.measureText(next).width > most && lines.at(-1) !== "") lines.push(word);
      else lines[lines.length - 1] = next;
    }
    return lines;
  }

  /** Sheets of paper that come forward one by one. */
  private sheets(now: number) {
    const { g, w, h, small, still, data } = this;
    const n = data.sheets.length;
    const each = 2600;
    const turn = still ? 0 : Math.floor(now / each) + smooth(((now % each) - each + 800) / 800);
    const sw = Math.min(w * (small ? 0.6 : 0.36), 270);
    const sh = h - 36;
    const order = data.sheets.map((s, i) => {
      let d = ((i - turn) % n + n) % n;
      if (d > n / 2) d -= n;
      return { s, d };
    }).sort((a, b) => Math.abs(b.d) - Math.abs(a.d));
    for (const { s, d } of order) {
      const far = Math.abs(d);
      if (far > 2.6) continue;
      const scale = 1 - Math.min(0.42, far * 0.17);
      const x = w / 2 + d * sw * (small ? 0.62 : 0.78);
      const front = Math.max(0, 1 - far);
      if (front > 0) this.light(x, h / 2, sw * 1.9, "yellow", front * 0.4);
      g.save();
      g.globalAlpha = Math.max(0, Math.min(1, 2.7 - far));
      g.translate(x, h / 2);
      g.scale(scale, scale);
      g.fillStyle = front > 0.5 ? "#f4f7f8" : "#243946";
      g.fillRect(-sw / 2, -sh / 2, sw, sh);
      g.strokeStyle = "#0a141b";
      g.lineWidth = 3;
      g.strokeRect(-sw / 2, -sh / 2, sw, sh);
      const ink = front > 0.5 ? "#13212b" : "#cbd6db";
      g.font = `600 ${small ? 19 : 22}px "STIX Two Text Variable", serif`;
      const title = this.wrap(s.title, sw - 36);
      let y = -sh / 2 + 30;
      if (front > 0) {
        g.fillStyle = MARK;
        title.forEach((line, i) => g.fillRect(-sw / 2 + 14, y + i * 27 - 13, (g.measureText(line).width + 8) * smooth(front * 1.6 - 0.6), 26));
      }
      g.fillStyle = ink;
      for (const line of title) { g.fillText(line, -sw / 2 + 18, y); y += 27; }
      y += 6;
      this.label(small ? 14 : 15, 500);
      if (s.text) for (const line of this.wrap(s.text, sw - 36)) { g.fillText(line, -sw / 2 + 18, y); y += 21; }
      g.fillStyle = front > 0.5 ? "#c2cdd3" : "#3a5160";
      for (y += 8; y < sh / 2 - 14; y += 13) g.fillRect(-sw / 2 + 18, y, (sw - 36) * (0.72 + 0.28 * Math.abs(Math.sin(y * 3.1))), 3);
      g.restore();
    }
  }

  /** The list price runs, the bill doesn't. */
  private meter(now: number) {
    const { g, w, h, small, still, data } = this;
    const loop = 9000;
    const at = still ? 1 : Math.min(1, (now % loop) / 5600);
    const count = Math.floor(at * data.requests);
    const half = w / 2;
    const dial = (x: number, name: string, value: string, color: string) => {
      this.write(name, x, 12, small ? 13 : 16, SOFT);
      this.write(value, x, 52, small ? 34 : 58, color, 700);
    };
    dial(0, "At list prices", `$${(at * data.list).toFixed(data.digits)}`, INK);
    dial(half, "Paid", "$0.00", MARK);
    const top = 100;
    const cols = small ? 28 : 63;
    const step = w / cols;
    const size = Math.min(step * 0.62, 8);
    const line = Math.min(step, (h - top - 26) / Math.ceil(data.requests / cols));
    for (let i = 0; i < data.requests; i += 1) {
      const x = ((i % cols) + 0.5) * step;
      const y = top + (Math.floor(i / cols) + 0.5) * line;
      const fresh = at < 1 ? Math.max(0, 1 - (count - i) / 14) : 0;
      if (i < count && fresh > 0) this.light(x, y, 34, "yellow", fresh);
      g.fillStyle = i >= count ? "#1f313d" : fresh > 0 ? MARK : "#6fb2dd";
      g.fillRect(x - size / 2, y - size / 2, size, size);
    }
    this.write(`${count} requests`, w, h - 9, small ? 13 : 15, SOFT, 600, "right");
  }

  /** A light tries every path; the last light takes the chosen one. */
  private fork(now: number, t: number) {
    const { g, w, still, stops } = this;
    if (stops.length === 0) return;
    const root = { x: 12, y: (stops[0].y + stops.at(-1)!.y) / 2 };
    const each = 850;
    const index = this.classList.contains("picture--index");
    const looking = stops.length * each;
    const loop = looking + (index ? 1500 : 5200);
    const ms = still ? looking + 2000 : now % loop;
    const point = (y: number, k: number) => {
      const u = 1 - k;
      const c = w * 0.55;
      return [u * u * u * root.x + 3 * u * u * k * c + 3 * u * k * k * c + k * k * k * (w - 6), root.y * (u * u * u + 3 * u * u * k) + y * (3 * u * k * k + k * k * k)];
    };
    const decided = ms > looking;
    stops.forEach((s, i) => {
      const tried = ms > (i + 0.75) * each;
      const here = !decided && Math.floor(ms / each) === i;
      const won = decided && s.chosen;
      const lost = decided && !s.chosen;
      s.node.toggleAttribute("data-here", here && tried);
      s.node.toggleAttribute("data-won", won);
      s.node.toggleAttribute("data-lost", lost);
      g.beginPath();
      g.moveTo(root.x, root.y);
      g.bezierCurveTo(w * 0.55, root.y, w * 0.55, s.y, w - 6, s.y);
      g.setLineDash(lost ? [3, 7] : []);
      g.strokeStyle = won ? MARK : lost ? "rgba(159, 176, 186, 0.35)" : "rgba(159, 199, 209, 0.5)";
      g.lineWidth = won ? 3 : 1.5;
      g.stroke();
      g.setLineDash([]);
      if (here) for (let k = 0; k < 6; k += 1) {
        const [x, y] = point(s.y, smooth((ms % each) / (each * 0.75) - k * 0.03));
        this.light(x, y, 40 - k * 4, "blue", 0.9 - k * 0.13);
      }
      if (won && !still) for (let k = 0; k < 4; k += 1) {
        const [x, y] = point(s.y, (t / 1500 + k / 4) % 1);
        this.light(x, y, 30, "yellow", 0.9);
      }
      this.light(w - 6, s.y, won ? 46 : 20, won ? "yellow" : "blue", won || here ? 0.9 : 0.35);
      g.fillStyle = won ? MARK : lost ? "#5d7380" : "#9fd0ea";
      g.fillRect(w - 10, s.y - 4, 8, 8);
    });
    this.light(root.x, root.y, 60, "yellow", 0.7);
    g.fillStyle = MARK;
    g.fillRect(root.x - 6, root.y - 6, 12, 12);
  }
}

customElements.define("page-picture", PagePicture);
