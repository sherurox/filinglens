/** The recorded answers of the Ask page (src/data/ask_recorded.json, app/record_ask.py; FL-M9 T13). */
import doc from "../data/ask_recorded.json";
import { parseAnswer, type Answer } from "./ask";

/** Checked with the same rules as a live response, so a bad file fails the build. */
function checked(): Answer[] {
  return doc.answers.map((a) => {
    const answer = parseAnswer(a);
    if (!answer) throw new Error(`ask_recorded.json: the answer for ${a.ticker} isn't valid`);
    return answer;
  });
}

export const recordedAnswers = checked();
export const recordedOn = doc.recorded_utc;
export const askCompanies: { ticker: string; sector: string }[] = doc.companies;
