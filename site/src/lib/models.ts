/**
 * The numbers for "The models up close" (FL-M10 T17), from bench/ through numbers.json and from the
 * router's own result file. Nothing here is typed by hand.
 */
import router from "../../../bench/router_results.json";
import numbers from "../data/numbers.json";

const value = (text: string) => Number(text.replace(/[,%]/g, ""));
export const trained = value(numbers.model_params_trained.text);
export const all = value(numbers.model_params_all.text);

/** Of 100 test questions: right passage in the top 10, at places 11 to 50, not among the 50. */
const found = value(numbers.ab_hits_depth.text);
const zones = (top: number) => [top, found - top, 100 - found];
export const rerankData = { before: zones(value(numbers.ab_hits_before.text)), after: zones(value(numbers.ab_hits_after.text)) };

const KINDS = ["extraction", "short_qa", "long_synthesis"] as const;
const BACKENDS = ["vllm", "gguf", "gemini"] as const;
export interface Plan { cost: number; flows: { kind: number; to: number; n: number }[] }
/** `to` is -1 for requests that found no place. */
function plan(situation: "S1_gpu_on/main" | "S2_gpu_off/main", rule: "lp" | "greedy"): Plan {
  const result = router.results[situation][rule];
  const requests = result.requests as Record<string, number>;
  const flows = KINDS.flatMap((k, kind) => {
    const to = BACKENDS.map((b, i) => ({ kind, to: i, n: requests[`${k}/${b}`] ?? 0 }));
    const lost = "unrouted" in result ? (result.unrouted as Record<string, number>)[k] : 0;
    return [...to, { kind, to: -1, n: lost }].filter((f) => f.n > 0.5);
  });
  return { cost: result.cost_usd_per_day, flows };
}
export const routerData = {
  kinds: ["Extract facts", "Short question", "Long summary"],
  traffic: KINDS.map((k) => router.results["S1_gpu_on/main"].traffic_per_day[k]),
  backends: ["Student on GPU", "Student on CPU", "Gemini"],
  plans: [
    [plan("S1_gpu_on/main", "lp"), plan("S1_gpu_on/main", "greedy")],
    [plan("S2_gpu_off/main", "lp"), plan("S2_gpu_off/main", "greedy")],
  ],
};
