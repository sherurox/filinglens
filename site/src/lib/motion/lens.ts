/**
 * Under the lens (FL-M10 T17): lines of text pass through a lens and come out sorted by category.
 * A lane is as thick as the category's share in the chosen year. The lens follows the pointer.
 */
import { Stage } from "./stage";
import type { LensData } from "./data";

interface Line { along: number; row: number; pick: number; spread: number; speed: number; y: number }
const YEAR_MS = 3600;

class FineLens extends Stage {
  private data!: LensData;
  private lines: Line[] = [];
  private shares: number[] = [];
  private year = 0;
  private lit = 0;
  private since = 0;
  private lens = { x: 0, y: 0 };

  setup(data: LensData) {
    this.data = data;
    this.shares = data.rows.map((r) => r.shares[0]);
    this.lines = Array.from({ length: 3400 }, () => ({ along: Math.random(), row: Math.random(), pick: Math.random(), spread: Math.random() - 0.5, speed: 0.8 + Math.random() * 0.4, y: -1 }));
    // Standing still, start with the year that differs most from the others.
    if (this.still) this.show(data.years.indexOf(2020));
    this.onChoice("year", (i) => { this.setPlaying(false); this.show(i); });
    this.onChoice("category", (i) => { this.lit = i; this.choose("category", i); this.tell(); this.redraw(); });
  }

  private show(year: number) {
    this.year = year;
    this.since = 0;
    this.choose("year", year);
    this.tell();
    if (this.still) this.redraw();
  }

  private tell() {
    const row = this.data.rows[this.lit];
    this.say(`${row.label}: ${(100 * row.shares[this.year]).toFixed(1)}% of an average company’s risk paragraphs in fiscal ${this.data.years[this.year]}.`);
  }

  layout() {
    if (this.lens.x === 0) this.lens = { x: this.w * 0.38, y: this.h / 2 };
  }

  private categoryOf(pick: number, sum: number): number {
    let left = pick * sum;
    for (let c = 0; c < this.shares.length; c += 1) if ((left -= this.shares[c]) <= 0) return c;
    return this.shares.length - 1;
  }

  frame(t: number, dt: number) {
    const { g, w, h, small, still, colors, pointer, lens } = this;
    const { rows, years } = this.data;
    if (this.playing && !still && (this.since += dt) > YEAR_MS) this.show((this.year + 1) % years.length);
    const ease = still ? 1 : 1 - Math.pow(0.94, dt / 16.7);
    rows.forEach((r, c) => { this.shares[c] += (r.shares[this.year] - this.shares[c]) * ease; });
    const sum = this.shares.reduce((a, b) => a + b, 0);

    const end = w - (small ? 164 : 292);
    const slot = small ? 30 : 27;
    const free = h - slot * rows.length - 8;
    const radius = small ? 62 : 118;
    let top = 4;
    const lanes = this.shares.map((s) => {
      const thick = (s / sum) * free;
      const y = top + (slot + thick) / 2;
      top += slot + thick;
      return { y, thick: thick + 6 };
    });

    const calmX = (small ? w * 0.28 : w * 0.36) + (still ? 0 : Math.sin(t / 2100) * (small ? 14 : 60));
    const calmY = h / 2 + (still ? 0 : Math.sin(t / 1500) * h * 0.16);
    const goalX = pointer.over && !still ? Math.max(radius * 0.9, Math.min(end - radius * 1.2, pointer.x)) : calmX;
    const goalY = pointer.over && !still ? Math.max(radius, Math.min(h - radius, pointer.y)) : calmY;
    lens.x += (goalX - lens.x) * (still ? 1 : Math.min(1, ease * 1.4));
    lens.y += (goalY - lens.y) * (still ? 1 : Math.min(1, ease * 1.4));

    const lane = lanes[this.lit];
    const laneStart = lens.x + radius * 1.5;
    g.fillStyle = colors.marker;
    g.fillRect(laneStart, lane.y - lane.thick / 2 - 3, Math.max(0, end - laneStart), lane.thick + 6);

    const paths = { before: new Path2D(), after: new Path2D(), marked: new Path2D(), inside: new Path2D(), insideMarked: new Path2D() };
    const length = small ? 7 : 13;
    const textRows = small ? 26 : 34;
    const step = still ? 0 : dt / (small ? 9000 : 11000);
    for (const l of this.lines) {
      l.along += step * l.speed;
      if (l.along > 1) { l.along -= 1; l.row = Math.random(); l.pick = Math.random(); l.y = -1; }
      const c = this.categoryOf(l.pick, sum);
      const goal = lanes[c].y + l.spread * lanes[c].thick;
      l.y = l.y < 0 || still ? goal : l.y + (goal - l.y) * Math.min(1, ease * 1.5);
      const x = l.along * (end + 20) - 20;
      const s = Math.max(0, Math.min(1, (x - lens.x + radius * 0.7) / (radius * 2.1)));
      const from = ((Math.floor(l.row * textRows) + 0.5) * h) / textRows;
      const y = from + (l.y - from) * s * s * (3 - 2 * s);
      const dx = x - lens.x;
      const dy = y - lens.y;
      const far = Math.hypot(dx, dy);
      if (far < radius) {
        const zoom = 1.7 - 0.7 * (far / radius) ** 2;
        const X = lens.x + dx * zoom;
        const Y = lens.y + dy * zoom;
        if (far * zoom > radius - 8) continue;
        if (c === this.lit) { paths.insideMarked.moveTo(X - 3, Y); paths.insideMarked.lineTo(X + length * 1.7 + 3, Y); }
        paths.inside.moveTo(X, Y);
        paths.inside.lineTo(X + length * 1.7, Y);
        continue;
      }
      const past = x > lens.x;
      const path = !past ? paths.before : c === this.lit ? paths.marked : paths.after;
      path.moveTo(x, y);
      path.lineTo(x + length, y);
    }
    const stroke = (path: Path2D, color: string, width: number) => { g.strokeStyle = color; g.lineWidth = width; g.stroke(path); };
    const thin = small ? 1.4 : 2.2;
    stroke(paths.marked, colors.marker, small ? 5 : 7);
    stroke(paths.marked, colors.onMarker, thin);
    stroke(paths.before, colors.soft, thin);
    stroke(paths.after, colors.ink, thin);
    const ring = new Path2D();
    ring.arc(lens.x, lens.y, radius, 0, Math.PI * 2);
    g.save();
    g.fillStyle = "#ffffff"; // a light table under the lens, in both themes
    g.fill(ring);
    g.clip(ring);
    stroke(paths.insideMarked, colors.marker, small ? 9 : 14);
    stroke(paths.inside, colors.onMarker, small ? 2.6 : 4);
    g.restore();
    stroke(ring, colors.ink, small ? 5 : 9);

    g.fillStyle = colors.ink;
    g.textBaseline = "middle";
    lanes.forEach(({ y }, c) => {
      const value = `${(100 * this.shares[c]).toFixed(1)}%`;
      this.label(small ? 11 : 16, c === this.lit ? 700 : 500);
      g.fillText(rows[c].label, end + (small ? 6 : 16), small ? y - 6 : y);
      if (small) this.label(11, 700);
      if (small) g.fillText(value, end + 6, y + 7);
      else { g.textAlign = "right"; g.fillText(value, w, y); g.textAlign = "left"; }
    });
  }
}

customElements.define("fine-lens", FineLens);
