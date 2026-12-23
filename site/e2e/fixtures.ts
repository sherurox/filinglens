import { test as base, expect, type Page, type Route } from "@playwright/test";
import { readFileSync } from "node:fs";
import { API_URL } from "../src/lib/ask";

export { expect, API_URL };

/** A JSON file of the site's data: expected values come from the data, not from copies in tests. */
export function data<T>(path: string): T {
  return JSON.parse(readFileSync(new URL(`../src/data/${path}`, import.meta.url), "utf8")) as T;
}

/**
 * Every test fails on a console error or warning, an uncaught exception or a request to another
 * host. The live API is always blocked unless a test fakes it: CI must never spend its quota.
 * A test that fakes a failing API lists the browser's own message about it in `expectedErrors`.
 */
export const test = base.extend<{ expectedErrors: RegExp[]; watch: void }>({
  expectedErrors: [[], { option: true }],
  watch: [
    async ({ page, expectedErrors }, use) => {
      const problems: string[] = [];
      page.on("console", (m) => {
        const text = m.text();
        // Said by the graphics driver on machines without a graphics card, such as CI's (T17: the dots).
        if (/GL Driver Message .* GPU stall due to ReadPixels/.test(text)) return;
        if (["error", "warning"].includes(m.type()) && !expectedErrors.some((e) => e.test(text))) problems.push(`console: ${text}`);
      });
      page.on("pageerror", (e) => problems.push(`exception: ${e.message}`));
      await page.route(
        (url) => url.hostname !== "localhost",
        (route) => {
          problems.push(`request to ${route.request().url()}`);
          return route.abort();
        },
      );
      await use();
      expect(problems).toEqual([]);
    },
    { auto: true },
  ],
});

const CORS = { "access-control-allow-origin": "*", "access-control-allow-headers": "content-type,x-user" };
export const json = (route: Route, status: number, body: unknown) => route.fulfill({ status, json: body, headers: CORS });

/** Fake the API; returns how often each route was called (preflights aside). */
export async function fakeApi(
  page: Page,
  handlers: { health?: (route: Route, n: number) => Promise<void>; answer?: (route: Route) => Promise<void> },
): Promise<{ health: number; answer: number }> {
  const calls = { health: 0, answer: 0 };
  await page.route(`${API_URL}/health`, (route) => {
    calls.health += 1;
    return (handlers.health ?? ((r) => json(r, 200, { status: "ok" })))(route, calls.health);
  });
  await page.route(`${API_URL}/answer`, (route) => {
    if (route.request().method() === "OPTIONS") return route.fulfill({ status: 200, headers: CORS });
    calls.answer += 1;
    return handlers.answer ? handlers.answer(route) : route.abort();
  });
  return calls;
}
