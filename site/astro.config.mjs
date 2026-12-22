// FilingLens site (FL-M9 T11): Astro + Starlight, served from GitHub Pages under /filinglens.
// Pages are generated from the committed explorer export (src/data/export, FL-M9 T4).
import react from "@astrojs/react";
import starlight from "@astrojs/starlight";
import { defineConfig } from "astro/config";

export default defineConfig({
  site: "https://sherurox.github.io",
  base: "/filinglens",
  integrations: [
    starlight({
      title: "FilingLens",
      description: "SEC 10-K filings for 300 companies: financials, risk categories and peers.",
      social: [{ icon: "github", label: "GitHub", href: "https://github.com/sherurox/filinglens" }],
      sidebar: [
        { label: "Companies", link: "/" },
        { label: "Ask", link: "/ask/" },
        { label: "Compare", link: "/compare/" },
        { label: "Drift", link: "/drift/" },
        { label: "Question gallery", link: "/gallery/" },
        { label: "About", slug: "about" },
      ],
      customCss: ["./src/styles/viz.css"],
      lastUpdated: false,
    }),
    react(),
  ],
});
