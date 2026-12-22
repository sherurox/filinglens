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
            { label: "Drift", link: "/drift/" },
            { label: "Question gallery", link: "/gallery/" },
            { label: "About", slug: "about" },
          ],
        },
        {
          label: "How it is built",
          items: [
            { slug: "architecture" },
            { label: "Failure and growth", slug: "system-design" },
            { slug: "security" },
            { label: "Milestones", items: pagesUnder("milestones") },
            { label: "Decisions", collapsed: true, items: [{ label: "All records", slug: "decisions" }, ...pagesUnder("decisions")] },
          ],
        },
      ],
      customCss: ["./src/styles/viz.css", "./src/styles/docs.css"],
      lastUpdated: false,
    }),
    react(),
  ],
});
