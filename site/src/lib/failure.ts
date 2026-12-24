/**
 * What happens when a part fails, and what stops a request (FL-M10 T17). The same facts as
 * docs/SYSTEM_DESIGN.md and SECURITY.md, as stories.
 */
import { measured } from "./system";

/** `path` is the way of one question; a question that fails at its end gets a recorded answer. */
export interface Failure { id: string; label: string; off: string | null; path: string[]; fails: boolean; text: string }
const LIVE = ["visitor", "api", "neon", "api", "gemini", "api", "visitor"];

export const FAILURE_PARTS: Record<string, [string, string]> = {
  visitor: ["You", "in the browser"],
  site: ["Website", "static pages"],
  recorded: ["Recorded", "ten answers"],
  api: ["API", "one free instance"],
  neon: ["Database", "Postgres on Neon"],
  gemini: ["Gemini", "hosted model"],
  laptop: ["Local machine", "pipeline, models"],
};

export const FAILURES: Failure[] = [
  { id: "ok", label: "All working", off: null, path: LIVE, fails: false, text: "Your question gets a live answer with sources. The pages come from another host and don’t need the API." },
  { id: "asleep", label: "API asleep", off: "api", path: LIVE, fails: false, text: `The page knocks until the API wakes, then sends the question once. Measured: awake after ${measured("ask_cold_ready_s", " s")}. The picture is faster.` },
  { id: "api", label: "API down", off: "api", path: ["visitor", "api"], fails: true, text: "The page says so and offers its recorded answers. All other pages work as before. Browser tests check this." },
  { id: "neon", label: "Database down", off: "neon", path: ["visitor", "api", "neon"], fails: true, text: "No search is possible, and the daily counter can’t be reached, so the model isn’t called either. You get the recorded answers." },
  { id: "gemini", label: "Model stalls", off: "gemini", path: LIVE, fails: false, text: "After 8 seconds the API gives up and tries once more. If that fails too, you get the recorded answers. No live run has needed the second try." },
  { id: "many", label: "Ten times the visitors", off: null, path: LIVE, fails: false, text: "The first limit is the daily cap: after 100 live answers, everyone is offered the recorded ones until the next day. The cap protects the free quota." },
  { id: "laptop", label: "Local machine lost", off: "laptop", path: LIVE, fails: false, text: "The site and the API keep running. The trained adapter exists only there, so it would have to be trained again. Nobody has tested this." },
];

/** `stop` is the wall that turns requests away; `pass` is how many of them it lets through first. */
export interface Attack { id: string; label: string; stop: number; pass: number; one: boolean; text: string }
export const WALLS: [string, string][] = [["Size", "4,096 bytes"], ["Address", "5 a minute"], ["Day", "100 answers"]];
export const ATTACKS: Attack[] = [
  { id: "usual", label: "A normal question", stop: -1, pass: 0, one: false, text: "It passes three limits before the model is called." },
  { id: "huge", label: "A huge request", stop: 0, pass: 0, one: false, text: "Anything over 4,096 bytes is turned away before it is even read as a question." },
  { id: "flood", label: "One visitor floods it", stop: 1, pass: 5, one: true, text: "Five answers a minute for each address. The sixth has to wait, and trying again doesn’t make the wait longer." },
  { id: "forged", label: "A forged address", stop: 1, pass: 5, one: true, text: "The address is read from the part of the header that the host’s own proxies wrote, so invented ones are ignored." },
  { id: "crowd", label: "Many visitors", stop: 2, pass: 10, one: false, text: "At most 100 answers a day for everyone together. One light is 10 requests. If the counter can’t be reached, the answer is no." },
  { id: "trick", label: "A trick question", stop: -1, pass: 0, one: false, text: "Nothing filters this one, and the model may well follow it. But it has no tools and no secrets, and only the person who asked sees the answer." },
];
