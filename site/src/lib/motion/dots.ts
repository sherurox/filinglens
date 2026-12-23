/**
 * Every warning is a dot (FL-M10 T17): one dot for each risk paragraph, about 200,000 of them, moved
 * by the graphics card through plain WebGL. They form a turning globe, then years, categories, or a
 * single category over the years. A small screen shows one dot for every four paragraphs.
 */
import { Stage } from "./stage";
import type { DotsData } from "./data";

const SCENES = ["globe", "year", "category", "one"] as const;
const SCENE_MS = 7000;
const MOVE_S = 1.9;
const count = (n: number) => n.toLocaleString("en-US");

const VERTEX = `
attribute vec3 from; attribute vec3 to; attribute float seed;
uniform vec2 half_size, pointer; uniform float t, turn, from_globe, to_globe, dot_size, reach;
vec3 place(vec3 p, float globe) {
  float a = turn, c = cos(a), s = sin(a);
  vec3 q = vec3(p.x * c + p.z * s, p.y, p.z * c - p.x * s);
  q = vec3(q.x, q.y * 0.96 - q.z * 0.28, q.z * 0.96 + q.y * 0.28);
  return mix(p, q, globe);
}
varying float depth;
void main() {
  float k = clamp((t - seed * 0.8) / 1.1, 0.0, 1.0);
  k = k * k * (3.0 - 2.0 * k);
  vec3 p = mix(place(from, from_globe), place(to, to_globe), k);
  p.xy += sin(k * 3.14159) * vec2(cos(seed * 40.0), sin(seed * 40.0)) * 46.0;
  float zoom = 1.0 + p.z / (half_size.y * 4.0);
  vec2 xy = p.xy * zoom;
  vec2 away = xy - pointer; float far = length(away);
  xy += normalize(away + 0.001) * pow(max(0.0, 1.0 - far / reach), 2.0) * reach * 0.55;
  depth = mix(1.0, 0.45 + 0.55 * smoothstep(-half_size.y * 0.9, half_size.y * 0.9, p.z), mix(from_globe, to_globe, k));
  gl_Position = vec4(xy / half_size, 0.0, 1.0);
  gl_PointSize = dot_size * zoom;
}`;
const FRAGMENT = `
precision mediump float; uniform vec4 color; varying float depth;
void main() {
  vec2 p = gl_PointCoord - 0.5;
  if (dot(p, p) > 0.25) discard;
  gl_FragColor = vec4(color.rgb, 1.0) * color.a * depth;
}`;

class WarningDots extends Stage {
  private data!: DotsData;
  private gl: WebGLRenderingContext | null = null;
  private back!: HTMLCanvasElement;
  private bar!: HTMLElement;
  private u: Record<string, WebGLUniformLocation | null> = {};
  private buffers: WebGLBuffer[] = [];
  private from = new Float32Array();
  private to = new Float32Array();
  private seed = new Float32Array();
  private ranges: { start: number; n: number; years: number[] }[] = [];
  private total = 0;
  private per = 1;
  private scene = 0;
  private before = 0;
  private lit = 0;
  private since = 0;
  private clock = 0;
  private turn = 0;
  private names: [string, number, number, CanvasTextAlign][] = [];

  setup(data: DotsData) {
    this.data = data;
    this.bar = this.querySelector(".motion__time i")!;
    this.back = document.createElement("canvas");
    this.back.className = "dots__back";
    this.canvas.before(this.back);
    this.gl = this.back.getContext("webgl", { alpha: true, antialias: false, premultipliedAlpha: true });
    if (this.gl) this.program(this.gl);
    else this.canvas.insertAdjacentHTML("afterend", "<p>This browser can’t draw the dots. The numbers below are the same.</p>");
    this.onChoice("scene", (i) => { this.setPlaying(false); this.show(i); });
    this.onChoice("category", (i) => {
      this.lit = i;
      this.choose("category", i);
      if (SCENES[this.scene] === "one") this.show(this.scene);
      this.tell();
      this.redraw();
    });
  }

  private program(gl: WebGLRenderingContext) {
    const program = gl.createProgram()!;
    for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]] as const) {
      const shader = gl.createShader(type)!;
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(`dots: ${gl.getProgramInfoLog(program)}`);
    gl.useProgram(program);
    ["from", "to", "seed"].forEach((name, i) => {
      const at = gl.getAttribLocation(program, name);
      this.buffers[i] = gl.createBuffer()!;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers[i]);
      gl.enableVertexAttribArray(at);
      gl.vertexAttribPointer(at, name === "seed" ? 1 : 3, gl.FLOAT, false, 0, 0);
    });
    for (const name of ["half_size", "pointer", "t", "turn", "from_globe", "to_globe", "dot_size", "reach", "color"]) this.u[name] = gl.getUniformLocation(program, name);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  /** One dot per paragraph, sorted by category and year, so that a category is one range. */
  private make(per: number) {
    this.per = per;
    this.ranges = [];
    let start = 0;
    for (const c of this.data.categories) {
      const years = c.paragraphs.map((n) => Math.round(n / per));
      const n = years.reduce((a, b) => a + b, 0);
      this.ranges.push({ start, n, years });
      start += n;
    }
    this.total = start;
    this.from = new Float32Array(start * 3);
    this.to = new Float32Array(start * 3);
    this.seed = Float32Array.from({ length: start }, () => Math.random());
    for (let i = 0; i < start * 3; i += 1) this.to[i] = (Math.random() - 0.5) * 2400;
  }

  private show(scene: number) {
    this.before = this.scene;
    this.scene = scene;
    this.since = 0;
    this.choose("scene", scene);
    this.tell();
    this.layout();
    if (this.still) this.redraw();
  }

  private tell() {
    const { categories, years, total } = this.data;
    const c = categories[this.lit];
    const all = c.paragraphs.reduce((a, b) => a + b, 0);
    const best = c.paragraphs.indexOf(Math.max(...c.paragraphs));
    const id = SCENES[this.scene];
    this.say(
      id === "globe" ? (this.per === 1 ? `${count(total)} dots, one for every risk paragraph.` : `${count(total)} risk paragraphs, one dot for every ${this.per}.`)
        : id === "year" ? `${count(this.inYear(0))} paragraphs in fiscal ${years[0]}, ${count(this.inYear(years.length - 1))} in ${years[years.length - 1]}. The later years also cover more companies.`
          : id === "category" ? `${c.label}: ${count(all)} of ${count(total)} paragraphs.`
            : `${c.label} peaks in fiscal ${years[best]}, with ${count(c.paragraphs[best])} paragraphs.`,
    );
  }

  private inYear(y: number) {
    return this.data.categories.reduce((n, c) => n + c.paragraphs[y], 0);
  }

  layout() {
    const per = this.small ? 4 : 1;
    if (this.total === 0 || per !== this.per) { this.make(per); this.tell(); }
    const { w, h, small, from, to, seed, ranges, total } = this;
    const { categories, years } = this.data;
    const id = SCENES[this.scene];
    // Leave from where the dots are now, also in the middle of a move.
    const mid = Math.min(1, this.clock / MOVE_S);
    if (mid >= 1 || this.clock === 0) from.set(to);
    else for (let i = 0; i < total * 3; i += 1) {
      const k = Math.max(0, Math.min(1, (this.clock - seed[Math.floor(i / 3)] * 0.8) / 1.1));
      from[i] += (to[i] - from[i]) * k * k * (3 - 2 * k);
    }
    const left = -w / 2;
    const floor = -h / 2 + 34;
    this.names = [];
    const put = (i: number, x: number, y: number, z = 0) => { to[i * 3] = x; to[i * 3 + 1] = y; to[i * 3 + 2] = z; };

    if (id === "globe") {
      const r = Math.min(h * 0.45, w * 0.44);
      for (let i = 0; i < total; i += 1) {
        // Evenly over the sphere (golden angle), in a shuffled order that mixes the categories.
        const j = (i * 7919) % total;
        const y = 1 - (2 * (j + 0.5)) / total;
        const ring = Math.sqrt(1 - y * y);
        const a = j * 2.39996;
        const far = r * (seed[i] < 0.12 ? 1 + seed[i] * 1.6 : 1);
        put(i, Math.cos(a) * ring * far, y * far, Math.sin(a) * ring * far);
      }
    } else if (id === "category") {
      const row = h / categories.length;
      const start = small ? 0 : 235;
      const top = small ? 17 : 6;
      const area = (w - start) * (row - top - 6);
      const step = Math.sqrt(area / Math.max(...ranges.map((x) => x.n)));
      const deep = Math.max(1, Math.floor((row - top - 6) / step));
      ranges.forEach((x, c) => {
        for (let i = 0; i < x.n; i += 1) put(x.start + i, left + start + Math.floor(i / deep) * step, h / 2 - c * row - top - (i % deep) * step - 1);
        this.names.push([categories[c].label, 0, c * row + (small ? 12 : row / 2 + 5), "left"]);
      });
    } else {
      const gap = small ? 8 : 28;
      const wide = (w - gap * (years.length - 1)) / years.length;
      const high = h - (id === "one" ? 92 : 62);
      const sums = years.map((_, y) => ranges.reduce((n, x) => n + x.years[y], 0));
      const one = ranges[this.lit];
      const most = id === "one" ? Math.max(...one.years) : Math.max(...sums);
      const step = Math.min(id === "one" ? 9 : 4, Math.sqrt((wide * high) / most));
      const cols = Math.max(1, Math.floor(wide / step));
      const seen = years.map(() => 0);
      ranges.forEach((x, c) => {
        let i = x.start;
        x.years.forEach((n, y) => {
          for (let j = 0; j < n; j += 1, i += 1) {
            if (id === "one" && c !== this.lit) put(i, (seed[i] - 0.5) * w, (((i * 0.618034) % 1) - 0.5) * h); // the others stay as faint dust
            else { const k = seen[y]++; put(i, left + y * (wide + gap) + (k % cols) * step + 1, floor + Math.floor(k / cols) * step); }
          }
          if (id === "one" && c === this.lit) this.names.push([count(categories[c].paragraphs[y]), y * (wide + gap), h / 2 - floor - Math.ceil(n / cols) * step - 9, "left"]);
        });
      });
      this.names.push(...years.map((y, i): [string, number, number, CanvasTextAlign] => [String(y), i * (wide + gap), h - 6, "left"]));
    }
    this.clock = 0.0001;
    const { gl } = this;
    if (!gl) return;
    this.back.width = this.canvas.width;
    this.back.height = this.canvas.height;
    gl.viewport(0, 0, this.back.width, this.back.height);
    [from, to, seed].forEach((list, i) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers[i]);
      gl.bufferData(gl.ARRAY_BUFFER, list, i === 2 ? gl.STATIC_DRAW : gl.DYNAMIC_DRAW);
    });
  }

  frame(_: number, dt: number) {
    const { gl, u, w, h, small, still, pointer, g } = this;
    this.clock = still ? MOVE_S + 1 : this.clock + dt / 1000;
    if (!still) this.turn += dt * 0.00022;
    if (this.playing && !still && (this.since += dt) > SCENE_MS) this.show((this.scene + 1) % SCENES.length);
    this.bar.style.transform = `scaleX(${this.playing ? this.since / SCENE_MS : 0})`;
    const id = SCENES[this.scene];
    if (gl) {
      const ratio = this.back.width / w;
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform2f(u.half_size, w / 2, h / 2);
      gl.uniform2f(u.pointer, pointer.over && !still ? pointer.x - w / 2 : 1e5, pointer.over && !still ? h / 2 - pointer.y : 1e5);
      gl.uniform1f(u.reach, small ? 60 : 120);
      gl.uniform1f(u.t, this.clock);
      gl.uniform1f(u.turn, this.turn);
      gl.uniform1f(u.from_globe, SCENES[this.before] === "globe" ? 1 : 0);
      gl.uniform1f(u.to_globe, id === "globe" ? 1 : 0);
      const size = id === "one" ? (small ? 1.6 : 2.4) : small ? 1.3 : 1.35;
      gl.uniform1f(u.dot_size, Math.max(1, size * ratio));
      gl.uniform4f(u.color, 0.62, 0.78, 0.82, id === "one" ? 0.09 : 0.62);
      gl.drawArrays(gl.POINTS, 0, this.total);
      const range = this.ranges[this.lit];
      gl.uniform1f(u.dot_size, Math.max(1.5, (size + (id === "globe" ? 1.3 : 0.5)) * ratio));
      gl.uniform4f(u.color, 1, 0.886, 0.239, 1);
      gl.drawArrays(gl.POINTS, range.start, range.n);
    }
    g.globalAlpha = Math.max(0, Math.min(1, (this.clock - 1.2) * 2));
    this.label(small ? 11 : 15);
    g.fillStyle = "#e8eef0";
    for (const [text, x, y, align] of this.names) { g.textAlign = align; g.fillText(text, x, y); }
    g.globalAlpha = 1;
  }
}

customElements.define("warning-dots", WarningDots);
