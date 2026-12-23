/** A soft round light, drawn once and stamped many times: cheaper than a shadow for every mark. */
export function glow(rgb: string): HTMLCanvasElement {
  const light = document.createElement("canvas");
  light.width = light.height = 64;
  const g = light.getContext("2d")!;
  const fade = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  fade.addColorStop(0, `rgba(${rgb}, 0.95)`);
  fade.addColorStop(0.3, `rgba(${rgb}, 0.4)`);
  fade.addColorStop(1, `rgba(${rgb}, 0)`);
  g.fillStyle = fade;
  g.fillRect(0, 0, 64, 64);
  return light;
}

export const LIGHT = { yellow: "255, 226, 61", orange: "255, 138, 76", blue: "120, 190, 235" };
/** Always the same "random" number for i, so a picture that stands still never changes. */
export const chance = (i: number) => { const x = Math.sin(i * 127.1 + 11.7) * 43758.5453; return x - Math.floor(x); };
export const smooth = (x: number) => { const k = Math.max(0, Math.min(1, x)); return k * k * (3 - 2 * k); };
