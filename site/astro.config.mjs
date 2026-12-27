// FilingLens site (FL-M9 T11): Astro + Starlight, served from GitHub Pages under /filinglens.
// Company pages come from the committed explorer export (src/data/export, FL-M9 T4); the project's
// documents become pages through scripts/build-docs.mjs (FL-M10 T8).
import react from "@astrojs/react";
import starlight from "@astrojs/starlight";
import { defineConfig } from "astro/config";
import { readdirSync } from "node:fs";
import { documentPages } from "./scripts/docs-lib.mjs";

const names = (folder) => readdirSync(new URL(`../docs/${folder}/`, import.meta.url));
const documents = documentPages(names("milestones"), names("adr"));
const pagesUnder = (folder) => documents.filter((d) => d.slug.startsWith(`${folder}/`)).map(({ slug }) => ({ slug }));

// Two small repairs in the browser (FL-M10 T8, T11):
// - A table wider than the screen scrolls sideways; tabindex lets the keyboard do it too.
// - Starlight's search button shows "Search Ctrl K" but is named "Search". WCAG 2.5.3 wants the
//   name to hold the visible text, so that voice control finds the button by what it shows.
const repairs = `
  const mark = () => document.querySelectorAll(".sl-markdown-content table, .table-wrap").forEach((t) =>
    t.scrollWidth > t.clientWidth ? t.setAttribute("tabindex", "0") : t.removeAttribute("tabindex"));
  addEventListener("load", mark);
  addEventListener("load", () => document.querySelectorAll("button[data-open-modal]").forEach((button) => {
    const parts = [...button.querySelectorAll("span, kbd > kbd")];
    parts.slice(0, -1).forEach((part) => part.after(" "));
    button.setAttribute("aria-label", parts.map((part) => part.textContent.trim()).join(" "));
  }));
  addEventListener("resize", mark);
  let due = 0; // tables that a component draws later, such as on Compare
  addEventListener("load", () => new MutationObserver(() => {
    cancelAnimationFrame(due);
    due = requestAnimationFrame(mark);
  }).observe(document.body, { childList: true, subtree: true }));`;

export default defineConfig({
  site: "https://sherurox.github.io",
  base: "/filinglens",
  integrations: [
    starlight({
      title: "FilingLens",
      description: "SEC 10-K filings for 300 companies: financials, risk categories and peers.",
      social: [{ icon: "github", label: "GitHub", href: "https://github.com/sherurox/filinglens" }],
      sidebar: [
        {
          label: "Explore",
          items: [
            { label: "Companies", link: "/" },
            { label: "Ask", link: "/ask/" },
            { label: "Compare", link: "/compare/" },
            { label: "Changes over time", link: "/drift/" },
            { label: "Question gallery", link: "/gallery/" },
            { label: "About", slug: "about" },
          ],
        },
        {
          label: "How it is built",
          items: [
            { label: "The system in motion", link: "/how-it-is-built/" },
            { slug: "architecture" },
            { label: "Failure and growth", slug: "system-design" },
            { slug: "security" },
            { label: "Milestones", collapsed: true, items: pagesUnder("milestones") },
            { label: "Decisions", collapsed: true, items: [{ label: "All records", slug: "decisions" }, ...pagesUnder("decisions")] },
          ],
        },
        {
          label: "Evidence",
          items: [
            { label: "Tech report", slug: "tech-report" },
            { label: "Post: one wrong figure", slug: "posts/one-wrong-figure" },
            { label: "Demo videos", slug: "demo" },
            { slug: "results" },
            { slug: "experiments" },
            { label: "Model card", slug: "model-card" },
            { label: "Data and licenses", slug: "data" },
            { slug: "reproduce" },
            { slug: "costs" },
            { slug: "provenance" },
          ],
        },
      ],
      components: { Hero: "./src/components/Hero.astro", SocialIcons: "./src/components/SiteLinks.astro", Footer: "./src/components/Footer.astro", PageTitle: "./src/components/PageTitle.astro" },
      customCss: ["@fontsource-variable/libre-franklin/wght.css", "@fontsource-variable/stix-two-text/wght.css", "./src/styles/theme.css", "./src/styles/viz.css", "./src/styles/docs.css"],
      lastUpdated: false,
      head: [{ tag: "script", content: repairs }],
    }),
    react(),
  ],
});
