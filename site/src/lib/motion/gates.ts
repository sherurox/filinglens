/**
 * The test run as a race through six gates (FL-M10 T17): each card is one test question. It stops at
 * the first check it failed. Where a card is depends only on the time, so the run can start again.
 */
import { Stage } from "./stage";

export interface GatesData { gates: string[]; cards: { id: string; question: string; stop: number }[]; summary: string }
const EACH_MS = 260;
const RUN_MS = 6200;
const HOLD_MS = 6000;
const FALL_MS = 650;

class AnswerGates extends Stage {
  private data!: GatesData;
  private clock = 0;
  private at: { x: number; y: number }[] = [];
  private hover = -1;

  setup(data: GatesData) {
    this.data = data;
    this.at = data.cards.map(() => ({ x: -100, y: 0 }));
    this.say(data.summary);
  }

  layout() { this.canvas.style.cursor = "pointer"; }

  private near(): number {
    const { x, y } = this.pointer;
    return this.at.findIndex((p) => Math.abs(p.x - x) < 16 && Math.abs(p.y - y) < 14);
  }

  onPointer() {
    const i = this.near();
    if (i === this.hover) return;
    this.hover = i;
    const card = this.data.cards[i];
    this.say(card ? `Question ${i + 1}: ${card.question.length > 110 ? `${card.question.slice(0, 108)}…` : card.question}` : this.data.summary);
    if (this.still) this.redraw();
  }

  onPress() {
    const card = this.data.cards[this.near()];
    if (card) location.hash = card.id;
  }

  frame(t: number, dt: number) {
    const { g, w, h, small, still } = this;
    const { gates, cards } = this.data;
    const whole = cards.length * EACH_MS + RUN_MS + HOLD_MS;
    if (this.playing) this.clock = (this.clock + dt) % whole;
    const now = still ? whole : this.clock;
    const cw = small ? 21 : 30;
    const ch = small ? 17 : 21;
    const goalCols = small ? 2 : 3;
    const end = w - goalCols * (cw + 4) - 6;
    const gateX = (i: number) => ((i + 0.75) / gates.length) * (end - 6);
    const lanes = 3;
    const laneY = (j: number) => (small ? 34 : 58) + (j % lanes) * (ch + 12);
    const floor = h - 12;
    const passed = gates.map(() => -1e9);
    const stopped = gates.map(() => 0);
    const total = gates.map((_, i) => cards.filter((c) => c.stop === i).length);
    let through = 0;
    const draw: (() => void)[] = [];

    cards.forEach((card, j) => {
      const age = now - j * EACH_MS;
      const goal = card.stop >= 0 ? gateX(card.stop) - cw / 2 - 3 : end + 8;
      const x = Math.min(goal, -40 + (age / RUN_MS) * (end + 60));
      gates.forEach((_, i) => {
        const when = ((gateX(i) + 40) / (end + 60)) * RUN_MS;
        if ((card.stop < 0 || i < card.stop) && age > when) passed[i] = Math.max(passed[i], j * EACH_MS + when);
      });
      const arrival = ((goal + 40) / (end + 60)) * RUN_MS;
      const k = Math.max(0, Math.min(1, (age - arrival) / FALL_MS));
      const e = k * k * (3 - 2 * k);
      let px = x;
      let py = laneY(j);
      let color = "#e8eef0";
      if (card.stop >= 0) {
        const place = stopped[card.stop]++;
        const cols = small ? 1 : 2;
        const tx = goal - ((place % cols) * (cw + 3));
        const ty = floor - ch / 2 - Math.floor(place / cols) * (ch + 4);
        if (k > 0) { px = goal + (tx - goal) * e; py += (ty - py) * e; color = card.stop === 0 ? "#6d838f" : "#ff8a4c"; }
      } else {
        const place = through++;
        const tx = end + 8 + (place % goalCols) * (cw + 4) + cw / 2 - 4;
        const ty = floor - ch / 2 - Math.floor(place / goalCols) * (ch + 4);
        if (k > 0) { px = goal + (tx - goal) * e; py += (ty - py) * e; color = "#ffe23d"; }
      }
      this.at[j] = { x: px, y: py };
      draw.push(() => {
        const big = j === this.hover ? 3 : 0;
        g.fillStyle = color;
        g.fillRect(px - cw / 2 - big, py - ch / 2 - big, cw + 2 * big, ch + 2 * big);
        g.fillStyle = "#0a141b";
        this.label(small ? 10 : 12, 700);
        g.textAlign = "center";
        g.textBaseline = "middle";
        g.fillText(String(j + 1), px, py + 1);
      });
    });

    gates.forEach((name, i) => {
      const x = gateX(i);
      const flash = still ? 0 : Math.max(0, 1 - (now - passed[i]) / 420);
      const line = g.createLinearGradient(0, 0, 0, h);
      line.addColorStop(0, `rgba(255, 226, 61, ${0.35 + flash * 0.65})`);
      line.addColorStop(1, "rgba(255, 226, 61, 0.08)");
      g.save();
      g.shadowColor = "#ffe23d";
      g.shadowBlur = 6 + flash * 22;
      g.fillStyle = line;
      g.fillRect(x - 1, small ? 0 : 30, 2 + flash * 1.5, h);
      g.restore();
      g.fillStyle = "#cbd6db";
      this.label(small ? 11 : 13);
      g.textBaseline = "alphabetic";
      if (small) {
        g.save();
        g.translate(x - 5, 156);
        g.rotate(-Math.PI / 2);
        g.textAlign = "right";
        g.fillText(name, 0, 0);
        g.restore();
      } else { g.textAlign = "center"; g.fillText(name, x, 18); }
      if (total[i] === 0) return;
      const fallen = cards.filter((c, j) => c.stop === i && now - j * EACH_MS > ((gateX(i) + 40) / (end + 60)) * RUN_MS + FALL_MS).length;
      if (fallen > 0) { this.label(small ? 13 : 18, 700); g.textAlign = "right"; g.fillStyle = i === 0 ? "#9fb0ba" : "#ff8a4c"; g.fillText(String(fallen), x - 6, floor - Math.ceil(total[i] / (small ? 1 : 2)) * (ch + 4) - 8); }
    });
    draw.forEach((d) => d());
    const arrived = cards.filter((c, j) => c.stop < 0 && now - j * EACH_MS > RUN_MS).length;
    const all = cards.filter((c) => c.stop < 0).length;
    if (arrived > 0) {
      this.label(small ? 17 : 26, 700);
      g.textAlign = "left";
      g.fillStyle = "#ffe23d";
      g.fillText(String(arrived), end + 4, floor - Math.ceil(all / goalCols) * (ch + 4) - 8);
    }
    g.textAlign = "left";
    void t;
  }
}

customElements.define("answer-gates", AnswerGates);
