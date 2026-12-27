"""Labels one risk paragraph with the FilingLens student.

    pip install "transformers>=5" peft torch huggingface_hub
    python example.py

Downloads the base model (about 4 GB) and the adapter (about 78 MB) on the first run.
A GPU is faster, but a CPU works too.
"""

import json
import sys

import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ADAPTER = sys.argv[1] if len(sys.argv) > 1 else "ShreyasKhandale/filinglens-risk-student-qwen3-1.7b"
BASE = "Qwen/Qwen3-1.7B"
BASE_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"  # the revision that was measured

# An invented company and an invented paragraph.
PARAGRAPH = {
    "ticker": "EXMP",
    "sector": "transport_utilities",
    "period_year": 2024,
    "heading": "Our business depends on the price and availability of fuel.",
    "text": (
        "Fuel is one of our largest expenses. Fuel prices can change quickly for reasons we do not "
        "control, and we may not be able to raise ticket prices fast enough to cover higher costs. "
        "A long period of high fuel prices could reduce our profit."
    ),
    # The most similar paragraph of the same company in each earlier year, as
    # (year, word-overlap score, heading, text). Leave it empty if you have no earlier reports;
    # first_seen_year then says nothing.
    "earlier": [],
}


def user_message(p: dict) -> str:
    """Exactly the format the model was trained on."""
    lines = [
        f"Company: {p['ticker']} ({p['sector']}). Paragraph's fiscal year: {p['period_year']}.",
        f"Heading (context only): {p['heading'] or '(none)'}",
        f"Paragraph: {p['text']}",
        "",
        "Most similar paragraph of the same company in each earlier year (year, overlap score):",
    ]
    for year, score, heading, text in p["earlier"]:
        lines.append(f"- {year} ({score:.2f}): {heading} | {text}")
    if not p["earlier"]:
        lines.append("- none (no earlier 10-K in the corpus)")
    return "\n".join(lines)


def main() -> None:
    local = "/" in ADAPTER and ADAPTER.startswith((".", "/", "~"))
    prompt = f"{ADAPTER}/prompt.md" if local else hf_hub_download(ADAPTER, "prompt.md")
    with open(prompt, encoding="utf-8") as f:
        rules = f.read()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=BASE_REVISION, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, ADAPTER).to(device).eval()

    messages = [
        {"role": "system", "content": rules},
        {"role": "user", "content": user_message(PARAGRAPH)},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True,
    ).to(device)  # fmt: skip
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=400, do_sample=False)
    raw = tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    print(json.dumps(json.loads(raw), indent=2))


if __name__ == "__main__":
    main()
