// The README's pictures of the site (FL-M10 T12), taken from the built site so that they can be
// renewed after a design change: npm run build && npm run screenshots
import { mkdirSync } from "node:fs";
import { chromium } from "@playwright/test";
import { preview } from "astro";
import { BASE } from "./docs-lib.mjs";

const site = new URL("..", import.meta.url).pathname;
const out = new URL("../../docs/img/", import.meta.url).pathname;
const shots = [
  { name: "site-home", path: "", ready: "fine-marks canvas" },
  { name: "site-company", path: "companies/dal/", ready: "marked-filing canvas" },
  { name: "site-system", path: "how-it-is-built/", ready: "system-map.is-live canvas" },
];

mkdirSync(out, { recursive: true });
const server = await preview({ root: site, server: { port: 4329 }, logLevel: "error" });
const browser = await chromium.launch();
try {
  for (const colorScheme of ["light", "dark"]) {
    const context = await browser.newContext({ viewport: { width: 1280, height: 860 }, deviceScaleFactor: 1.5, colorScheme, reducedMotion: "reduce" });
    for (const { name, path, ready } of shots) {
      const page = await context.newPage();
      await page.goto(`http://localhost:${server.port}${BASE}/${path}`);
      await page.locator(ready).first().waitFor();
      await page.evaluate(() => document.fonts.ready);
      await page.waitForTimeout(2000); // fonts and layout settle; pictures stand still for reduced motion
      const file = `${out}${name}-${colorScheme}.png`;
      await page.screenshot({ path: file });
      console.log(file);
    }
    await context.close();
  }
} finally {
  await browser.close();
  await server.stop();
}
