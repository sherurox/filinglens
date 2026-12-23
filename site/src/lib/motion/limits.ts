/** Security in motion (FL-M10 T17): requests fly at three limits in front of the model. */
import { chance, glow, LIGHT } from "./glow";
import { Stage } from "./stage";

interface Attack { id: string; stop: number; pass: number; one: boolean }
interface Shot { x: number; y: number; vx: number; vy: number; stop: number; hit: boolean; age: number; big: number; odd: boolean }
const CASE_MS = 8500;

class RequestLimits extends Stage {
  private walls!: [string, string][];
  private attacks!: Attack[];
  private shots: Shot[] = [];
  private ripples: { wall: number; y: number; age: number; bad: boolean }[] = [];
  private passed = [0, 0, 0];
  private refused = [0, 0, 0];
  private reached = 0;
  private now = 0;
  private clock = 0;
  private next = 0;
  private sent = 0;
  private auto = true;
  private halos: HTMLCanvasElement[] = [];

  setup(data: { walls: [string, string][]; attacks: Attack[] }) {
    this.walls = data.walls;
    this.attacks = data.attacks;
    this.halos = [LIGHT.yellow, LIGHT.orange].map(glow);
    this.onChoice("case", (i) => { this.pick(); this.show(i); });
    this.classList.add("is-live");
    this.show(this.still ? 2 : 0);
  }

  /** A choice ends the tour, and starts a paused picture. */
  private pick() { this.auto = false; this.setPlaying(!this.still); }

  private show(i: number) {
    this.now = i;
    this.choose("case", i);
    const item = this.querySelectorAll('[data-group="case"] li')[i];
    this.querySelector(".map__now")!.innerHTML = `<strong>${item.querySelector("button")!.textContent}.</strong> <span>${item.querySelector("p")!.textContent}</span>`;
    this.begin();
    this.redraw();
  }

  private begin() {
    [this.clock, this.next, this.sent, this.reached] = [0, 0, 0, 0];
    this.shots = [];
    this.ripples = [];
    this.passed = [0, 0, 0];
    this.refused = [0, 0, 0];
    if (this.still && this.w > 0) for (let i = 0; i < 150; i += 1) this.advance(25);
  }

  layout() { if (this.still) this.begin(); }

  private wallX(i: number) { return this.w * (this.small ? [0.2, 0.44, 0.68] : [0.27, 0.48, 0.69])[i]; }

  private advance(dt: number) {
    const { w, h } = this;
    const { id, stop, pass, one } = this.attacks[this.now];
    this.clock += dt;
    if (this.clock > this.next && this.clock < CASE_MS - 1800) {
      const i = this.sent++;
      this.next = this.clock + (one ? 260 : id === "crowd" ? 190 : id === "huge" ? 900 : 620);
      const y = one ? h * 0.6 : h * (0.34 + chance(i + this.now * 50) * 0.52);
      const aim = h * (0.36 + chance(i + 77) * 0.48);
      const vx = w * 0.00042 + 0.06;
      this.shots.push({ x: -10, y, vx, vy: one ? ((aim - y) * vx) / (this.wallX(1) + 10) : 0, stop: i >= pass ? stop : -1, hit: false, age: 0, big: id === "huge" ? 34 : 9, odd: id === "trick" });
    }
    this.ripples.forEach((r) => { r.age += dt; });
    this.ripples = this.ripples.filter((r) => r.age < 800);
    this.shots = this.shots.filter((s) => {
      const was = s.x;
      s.x += s.vx * dt;
      s.y += s.vy * dt;
      if (s.hit) { s.age += dt; s.vy += 0.0006 * dt; return s.age < 1000; }
      for (let i = 0; i < 3; i += 1) {
        const x = this.wallX(i) - s.big / 2;
        if (was >= x || s.x < x) continue;
        this.ripples.push({ wall: i, y: s.y, age: 0, bad: i === s.stop });
        if (i !== s.stop) { this.passed[i] += 1; continue; }
        this.refused[i] += 1;
        s.x = x;
        s.hit = true;
        s.vx *= -0.55;
        s.vy = (chance(this.refused[i]) - 0.6) * 0.25;
        break;
      }
      if (s.x < w * 0.87) return true;
      this.reached += 1;
      return false;
    });
  }

  frame(t: number, dt: number) {
    const { g, w, h, small, still } = this;
    if (this.playing && !still) {
      if (this.clock > CASE_MS) { if (this.auto) this.show((this.now + 1) % this.attacks.length); else this.begin(); return; }
      this.advance(dt);
    }
    const top = small ? 46 : 58;
    // The model behind the limits.
    const gx = w * 0.9;
    const gy = h * 0.6;
    const beat = still ? 1 : 0.85 + 0.15 * Math.sin(t / 500);
    g.globalCompositeOperation = "lighter";
    g.globalAlpha = 0.75 * beat;
    const r = small ? 62 : 120;
    g.drawImage(this.halos[0], gx - r, gy - r, 2 * r, 2 * r);
    g.globalAlpha = 1;
    g.globalCompositeOperation = "source-over";
    for (let ring = 0; ring < 3; ring += 1) {
      g.strokeStyle = `rgba(255, 226, 61, ${0.7 - ring * 0.2})`;
      g.lineWidth = 1.5;
      const turn = still ? ring : t / (1400 + ring * 700) * (ring % 2 ? -1 : 1);
      const size = (small ? 15 : 26) + ring * (small ? 6 : 10);
      g.beginPath();
      g.arc(gx, gy, size, turn, turn + 4.4);
      g.stroke();
    }
    g.textAlign = "center";
    g.textBaseline = "alphabetic";
    const head = (x: number, name: string, line: string) => {
      this.label(small ? 13 : 17);
      g.fillStyle = "#e8eef0";
      g.fillText(name, x, small ? 13 : 18);
      this.label(small ? 10.5 : 13, 500);
      g.fillStyle = "#cbd6db";
      g.fillText(line, x, small ? 29 : 38);
    };
    head(gx, "Gemini", small ? "" : "8 s, one retry");

    this.walls.forEach(([name, line], i) => {
      const x = this.wallX(i);
      head(x, name, line);
      for (let y = top; y < h; y += 9) {
        let light = 0.22 + (still ? 0 : 0.08 * Math.sin(t / 400 + y * 0.05 + i));
        let bad = 0;
        let push = 0;
        for (const p of this.ripples) {
          if (p.wall !== i) continue;
          const d = Math.abs(Math.abs(y - p.y) - p.age * 0.16);
          const wave = Math.max(0, 1 - d / 26) * (1 - p.age / 800);
          light = Math.max(light, 0.3 + wave * 0.7);
          if (p.bad) { bad = Math.max(bad, wave); push = Math.max(push, wave * 9); }
        }
        g.fillStyle = bad > 0.08 ? `rgba(${LIGHT.orange}, ${light.toFixed(2)})` : `rgba(${LIGHT.blue}, ${light.toFixed(2)})`;
        g.fillRect(x - 2 + push, y, 4 + bad * 3, 7);
      }
      if (this.refused[i] > 0) {
        this.label(small ? 18 : 26, 700);
        g.fillStyle = "#ff8a4c";
        g.textAlign = "right";
        g.fillText(String(this.refused[i] * (this.attacks[this.now].id === "crowd" ? 10 : 1)), x - 9, h - 8);
        g.textAlign = "center";
      }
    });
    if (this.reached > 0) {
      this.label(small ? 18 : 26, 700);
      g.fillStyle = "#ffe23d";
      g.fillText(String(this.reached * (this.attacks[this.now].id === "crowd" ? 10 : 1)), gx, h - 8);
    }

    for (const s of this.shots) {
      const warm = s.hit || s.odd;
      g.globalAlpha = s.hit ? Math.max(0, 1 - s.age / 1000) : 1;
      const size = s.big;
      if (!s.hit) {
        const tail = g.createLinearGradient(s.x - 60, 0, s.x, 0);
        tail.addColorStop(0, "rgba(255, 226, 61, 0)");
        tail.addColorStop(1, warm ? "rgba(255, 138, 76, 0.6)" : "rgba(255, 226, 61, 0.5)");
        g.fillStyle = tail;
        g.fillRect(s.x - 60, s.y - size / 4, 60, size / 2);
      }
      g.globalCompositeOperation = "lighter";
      g.drawImage(this.halos[warm ? 1 : 0], s.x - size * 1.7, s.y - size * 1.7, size * 3.4, size * 3.4);
      g.globalCompositeOperation = "source-over";
      g.fillStyle = warm ? "#ff8a4c" : "#ffe23d";
      g.fillRect(s.x - size / 2, s.y - size / 2, size, size);
    }
    g.globalAlpha = 1;
    g.textAlign = "left";
  }
}

customElements.define("request-limits", RequestLimits);
