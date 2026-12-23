/**
 * The wall of companies (FL-M10 T17): every tile is a link, and its color is the share of one risk in
 * the chosen year. The tiles work without this script; it adds the colors and plays the years.
 */
import type { WallData } from "./data";

const YEAR_MS = 1500;

class CompanyWall extends HTMLElement {
  private tiles: HTMLElement[] = [];
  private data?: WallData;
  private year = 0;
  private timer = 0;
  private playing = false;
  private off = new AbortController();

  connectedCallback() {
    this.tiles = [...this.querySelectorAll<HTMLElement>("[data-i]")];
    const { signal } = this.off;
    this.control<HTMLButtonElement>(".motion__play").addEventListener("click", () => this.play(!this.playing), { signal });
    this.control<HTMLInputElement>("input").addEventListener("input", (e) => { this.play(false); this.show(Number((e.target as HTMLInputElement).value)); }, { signal });
    this.control<HTMLSelectElement>("select").addEventListener("change", () => this.show(this.year), { signal });
    // The search above the wall says which companies match.
    document.addEventListener("company-filter", (e) => {
      const { slugs } = (e as CustomEvent<{ slugs: Set<string> | null }>).detail;
      for (const tile of this.tiles) tile.toggleAttribute("data-off", slugs !== null && !slugs.has(tile.dataset.slug!));
    }, { signal });
    let first = true;
    const sight = new IntersectionObserver(async ([entry]) => {
      clearInterval(this.timer);
      if (!entry.isIntersecting) return;
      this.data ??= (await (await fetch(this.dataset.src!)).json()) as WallData;
      const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
      if (first) this.show(calm ? this.data.years.indexOf(2020) : 0);
      if (first && !calm) this.play(true);
      else if (this.playing) this.play(true);
      first = false;
    }, { threshold: 0.15 });
    sight.observe(this);
    signal.addEventListener("abort", () => sight.disconnect());
  }

  disconnectedCallback() {
    clearInterval(this.timer);
    this.off.abort();
  }

  private control<T extends Element>(selector: string): T {
    return this.querySelector<T>(selector)!;
  }

  private play(on: boolean) {
    if (!this.data) return;
    clearInterval(this.timer);
    this.playing = on;
    this.control(".motion__play").textContent = on ? "Pause" : "Play";
    if (!on) return;
    const last = this.data.years.length - 1;
    if (this.year === last) this.show(0);
    this.timer = window.setInterval(() => {
      if (this.year === last) this.play(false);
      else this.show(this.year + 1);
    }, YEAR_MS);
  }

  private show(year: number) {
    if (!this.data) return;
    this.year = year;
    const select = this.control<HTMLSelectElement>("select");
    const { full, shares } = this.data.risks[select.selectedIndex];
    const range = this.control<HTMLInputElement>("input");
    range.value = String(year);
    range.setAttribute("aria-valuetext", `fiscal ${this.data.years[year]}`);
    this.control(".wall__year").textContent = String(this.data.years[year]);
    let known = 0;
    let some = 0;
    this.tiles.forEach((tile, i) => {
      const share = shares[i][year];
      if (share !== null) known += 1;
      if (share) some += 1;
      tile.dataset.level = share === null ? "none" : share === 0 ? "zero" : "some";
      tile.style.setProperty("--share", String(Math.min(1, (share ?? 0) / full)));
      tile.title = `${tile.dataset.name}: ${share === null ? "no labeled paragraphs for this year" : `${share}%`}`;
    });
    this.control(".wall__text").textContent = `${some} of ${known} companies have at least one paragraph on it.`;
    this.control(".wall__full").textContent = `${full}% or more`;
  }
}

customElements.define("company-wall", CompanyWall);
