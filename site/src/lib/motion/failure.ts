/**
 * Failure and growth in motion (FL-M10 T17). Lights are questions on their way through the public
 * half; a switched-off part sends them to the recorded answers. The parts are buttons.
 */
import { chance, glow, LIGHT } from "./glow";
import { Stage } from "./stage";

interface Case { id: string; off: string | null; path: string[]; fails: boolean }
interface Light { path: string[]; leg: number; k: number; wait: number; color: 0 | 1 | 2; size: number; lane: number }
type Place = [number, number];
const SPEED = 0.3; // pixels a millisecond
const CASE_MS = 9500;
const WAKE_MS = 4200;
const WIDE: Record<string, Place> = { visitor: [9.5, 50], site: [39, 13], recorded: [39, 46], api: [39, 84], neon: [66, 62], gemini: [90, 84], laptop: [90, 13] };
const NARROW: Record<string, Place> = { site: [22, 7], laptop: [78, 7], visitor: [22, 34], api: [78, 34], recorded: [22, 62], neon: [78, 62], gemini: [22, 91] };
const LINES = [["laptop", "site"], ["site", "visitor"], ["visitor", "recorded"], ["visitor", "api"], ["api", "neon"], ["api", "gemini"]];
const COLORS = ["#ffe23d", "#ff8a4c", "#9fd0ea"];

class FailureMap extends Stage {
  private cases!: Case[];
  private at = new Map<string, Place>();
  private parts = new Map<string, HTMLElement>();
  private lights: Light[] = [];
  private rings: { x: number; y: number; age: number }[] = [];
  private now = 0;
  private clock = 0;
  private sent = 0;
  private next = 0;
  private nextPage = 0;
  private auto = true;
  private halos: HTMLCanvasElement[] = [];

  setup(data: { cases: Case[] }) {
    this.cases = data.cases;
    this.halos = [LIGHT.yellow, LIGHT.orange, LIGHT.blue].map(glow);
    this.querySelectorAll<HTMLElement>("[data-part]").forEach((node) => {
      const id = node.dataset.part!;
      this.parts.set(id, node);
      node.addEventListener("click", () => {
        const hit = this.cases.findLastIndex((c) => c.off === id);
        this.pick();
        this.show(hit < 0 || hit === this.now ? 0 : hit);
      });
    });
    this.onChoice("case", (i) => { this.pick(); this.show(i); });
    this.classList.add("is-live");
    this.show(this.still ? 2 : 0);
  }

  /** A choice ends the tour, and starts a paused picture. */
  private pick() { this.auto = false; this.setPlaying(!this.still); }

  private show(i: number) {
    this.now = i;
    [this.clock, this.sent, this.next, this.nextPage] = [0, 0, 0, 0];
    this.lights = [];
    this.rings = [];
    this.choose("case", i);
    const item = this.querySelectorAll('[data-group="case"] li')[i];
    this.querySelector(".map__now")!.innerHTML = `<strong>${item.querySelector("button")!.textContent}.</strong> <span>${item.querySelector("p")!.textContent}</span>`;
    this.mark();
    if (this.still && this.w > 0) this.settle();
    this.redraw();
  }

  private get down(): string | null {
    const { id, off } = this.cases[this.now];
    return id === "asleep" && this.clock > WAKE_MS ? null : off;
  }

  private mark() { this.parts.forEach((node, id) => node.toggleAttribute("data-off", id === this.down)); }

  layout() {
    const narrow = this.w < 620;
    this.toggleAttribute("data-narrow", narrow);
    this.toggleAttribute("data-tight", !narrow && this.w < 860);
    for (const [id, [x, y]] of Object.entries(narrow ? NARROW : WIDE)) {
      const place: Place = [(x / 100) * this.w, (y / 100) * this.h];
      this.at.set(id, place);
      const node = this.parts.get(id)!;
      node.toggleAttribute("data-on", true);
      node.style.transform = `translate(${place[0].toFixed(1)}px, ${place[1].toFixed(1)}px) translate(-50%, -50%)`;
    }
    if (this.still) this.settle();
  }

  /** For a picture that stands still: run the first seconds at once. */
  private settle() {
    this.lights = [];
    [this.clock, this.sent, this.next, this.nextPage] = [0, 0, 0, 0];
    for (let i = 0; i < 180; i += 1) this.advance(30);
    this.mark();
  }

  private send(path: string[], color: 0 | 1 | 2, size = 8) {
    this.lights.push({ path, leg: 0, k: 0, wait: 0, color, size, lane: (chance(this.sent * 3 + color) - 0.5) * 16 });
  }

  private advance(dt: number) {
    const { id, path, fails } = this.cases[this.now];
    const before = this.down;
    this.clock += dt;
    if (this.down !== before) this.mark();
    if (this.clock > this.nextPage) { this.nextPage += 900; this.send(["laptop", "site"].includes(this.down ?? "") ? ["site", "visitor"] : ["laptop", "site", "visitor"], 2, 5); }
    if (this.clock > this.next) {
      this.sent += 1;
      const many = id === "many";
      this.next = this.clock + (many ? 230 : 850);
      const refused = fails || (many && this.sent > 10);
      const asleep = id === "asleep" && this.down === "api";
      this.send(asleep ? ["visitor", "api"] : many && refused ? ["visitor", "api", "neon"] : path, 0, asleep ? 5 : 8);
      const light = this.lights.at(-1)!;
      if (refused || asleep) light.path = [...light.path, asleep ? "!" : "!!"];
      if (id === "gemini") light.path = ["visitor", "api", "neon", "api", "gemini", "~", "api", "gemini", "api", "visitor"];
    }
    this.rings.forEach((r) => { r.age += dt; });
    this.rings = this.rings.filter((r) => r.age < 700);
    this.lights = this.lights.filter((l) => {
      if (l.wait > 0) { l.wait -= dt; return true; }
      const [a, b] = [this.at.get(l.path[l.leg])!, this.at.get(l.path[l.leg + 1])!];
      l.k += (dt * SPEED) / Math.max(40, Math.hypot(b[0] - a[0], b[1] - a[1]));
      if (l.k < 1) return true;
      l.k = 0;
      l.leg += 1;
      const mark = l.path[l.leg + 1];
      if (mark === undefined) return false;
      const bump = () => { l.color = 1; this.rings.push({ x: b[0], y: b[1], age: 0 }); };
      if (mark === "~") { bump(); l.wait = 1300; l.path = l.path.toSpliced(l.leg + 1, 1); }
      else if (mark === "!") { bump(); return false; }
      else if (mark === "!!") { bump(); l.path = [l.path[l.leg], "visitor", "recorded", "visitor"]; if (l.path[0] === "neon") l.path.splice(1, 0, "api"); l.leg = 0; }
      else if (l.color === 1 && l.path[l.leg] === "recorded") l.color = 2;
      else if (l.color === 1 && l.path[l.leg] === "gemini") l.color = 0;
      return true;
    });
  }

  frame(t: number, dt: number) {
    const { g, still, at } = this;
    if (this.playing && !still) {
      if (this.auto && this.clock > CASE_MS) { this.show((this.now + 1) % this.cases.length); return; }
      this.advance(dt);
    }
    const down = this.down;
    for (const [a, b] of LINES) {
      const [p, q] = [at.get(a)!, at.get(b)!];
      const dead = a === down || b === down;
      g.strokeStyle = dead ? "rgba(255, 138, 76, 0.45)" : "rgba(159, 199, 209, 0.3)";
      g.lineWidth = 1.5;
      g.setLineDash(dead ? [4, 7] : []);
      g.beginPath();
      g.moveTo(...p);
      g.lineTo(...q);
      g.stroke();
    }
    g.setLineDash([]);
    for (const l of this.lights) {
      const [a, b] = [at.get(l.path[l.leg])!, at.get(l.path[l.leg + 1]) ?? at.get(l.path[l.leg])!];
      const far = Math.max(1, Math.hypot(b[0] - a[0], b[1] - a[1]));
      const side = (l.lane * Math.sin(l.k * Math.PI)) / far;
      const x = a[0] + (b[0] - a[0]) * l.k - (b[1] - a[1]) * side;
      const y = a[1] + (b[1] - a[1]) * l.k + (b[0] - a[0]) * side;
      const s = l.size;
      g.globalCompositeOperation = "lighter";
      g.drawImage(this.halos[l.color], x - s * 2.2, y - s * 2.2, s * 4.4, s * 4.4);
      g.globalCompositeOperation = "source-over";
      g.fillStyle = COLORS[l.color];
      g.fillRect(x - s / 2, y - s / 2, s, s);
    }
    if (still) return;
    for (const r of this.rings) {
      g.strokeStyle = `rgba(255, 138, 76, ${(0.9 * (1 - r.age / 700)).toFixed(2)})`;
      g.lineWidth = 2;
      const grow = r.age * 0.06;
      g.strokeRect(r.x - 70 - grow, r.y - 34 - grow, 140 + 2 * grow, 68 + 2 * grow);
    }
    void t;
  }
}

customElements.define("failure-map", FailureMap);
