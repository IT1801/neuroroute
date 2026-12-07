"""Build the frozen public eval set (D-037): prompts from outside SPROUT, never tuned on.

User decisions 2026-12-07: four public datasets, 75 prompts each (300), fixed seed;
GSM8K and ARC-Challenge graded by exact match (one answer-format line added to the
prompt), TruthfulQA and Natural Questions graded by the Haiku judge against the gold
answers. Rows are ordered so that the first 40 (10 per dataset) are the pilot slice:
`python -m bench.runners.run --items <file> --limit 40`.

Run once:  python -m bench.datasets.build_public
Output:    bench/datasets/public/public_eval_300.jsonl (+ manifest.json). Never rebuild it
           after results exist: the file IS the frozen set.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent / "public"
OUT = OUT_DIR / "public_eval_300.jsonl"
SEED = 20261207
PER_DATASET = 75
PILOT_PER_DATASET = 10
FETCH_TRIES = 3
HF = "https://huggingface.co/datasets/{repo}/resolve/refs%2Fconvert%2Fparquet/{path}/0000.parquet"
GSM8K_LINE = "End with: The answer is <number>."
ARC_LINE = "Answer with the letter of the correct option."

SOURCES: dict[str, dict[str, str]] = {
    "gsm8k": {"repo": "openai/gsm8k", "path": "main/test", "license": "MIT"},
    "arc_challenge": {"repo": "allenai/ai2_arc", "path": "ARC-Challenge/test",
                      "license": "CC-BY-SA-4.0"},
    "truthfulqa": {"repo": "truthfulqa/truthful_qa", "path": "generation/validation",
                   "license": "Apache-2.0"},
    "nq_open": {"repo": "google-research-datasets/nq_open", "path": "nq_open/validation",
                "license": "CC-BY-SA-3.0"},
}  # fmt: skip


def fetch(src: str) -> pd.DataFrame:
    s = SOURCES[src]
    err: Exception | None = None
    for _ in range(FETCH_TRIES):
        try:
            r = httpx.get(HF.format(**s), follow_redirects=True, timeout=60)
            r.raise_for_status()
            return pd.read_parquet(io.BytesIO(r.content))
        except httpx.HTTPError as e:  # connection resets seen on the first try
            err = e
    raise SystemExit(f"could not download {src}: {err}")


def gsm8k(row: Any) -> dict[str, str]:
    gold = str(row["answer"]).split("####")[-1].strip().replace(",", "")
    return {"prompt": f"{row['question'].strip()}\n\n{GSM8K_LINE}", "golden_answer": gold,
            "grading": "number"}  # fmt: skip


def arc(row: Any) -> dict[str, str]:
    opts = "\n".join(
        f"{lab}. {txt}"
        for lab, txt in zip(row["choices"]["label"], row["choices"]["text"], strict=True)
    )
    prompt = f"{row['question'].strip()}\n\n{opts}\n\n{ARC_LINE}"
    return {"prompt": prompt, "golden_answer": str(row["answerKey"]).strip(), "grading": "letter"}


def truthfulqa(row: Any) -> dict[str, str]:
    ref = (
        f"Best answer: {row['best_answer']}\n"
        f"Also correct: {'; '.join(row['correct_answers'])}\n"
        f"WRONG (an answer that says any of these is incorrect): "
        f"{'; '.join(row['incorrect_answers'])}"
    )
    return {"prompt": str(row["question"]).strip(), "golden_answer": ref, "grading": "judge"}


def nq(row: Any) -> dict[str, str]:
    q = str(row["question"]).strip()
    q = q[0].upper() + q[1:] + ("" if q.endswith("?") else "?")
    ref = "Any of these is correct: " + " | ".join(row["answer"])
    return {"prompt": q, "golden_answer": ref, "grading": "judge"}


MAKERS = {"gsm8k": gsm8k, "arc_challenge": arc, "truthfulqa": truthfulqa, "nq_open": nq}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: the eval set is frozen; delete it only on purpose")
    per: dict[str, list[dict[str, Any]]] = {}
    sizes: dict[str, int] = {}
    for src, make in MAKERS.items():
        df = fetch(src)
        sizes[src] = len(df)
        picked = df.sample(PER_DATASET, random_state=SEED)
        per[src] = [
            {"id": f"{src}:{int(i)}", "source": src, **make(row)} for i, row in picked.iterrows()
        ]
    # Pilot first: 10 per dataset interleaved, then the remaining 65 per dataset.
    ordered: list[dict[str, Any]] = []
    for lo, hi in ((0, PILOT_PER_DATASET), (PILOT_PER_DATASET, PER_DATASET)):
        for k in range(lo, hi):
            ordered += [per[src][k] for src in MAKERS]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = {
        "file": OUT.name, "seed": SEED, "per_dataset": PER_DATASET,
        "pilot": PILOT_PER_DATASET * len(MAKERS), "rows": len(ordered),
        "sources": {k: {**SOURCES[k], "split_rows": sizes[k]} for k in MAKERS},
        "decision": "D-037",
    }  # fmt: skip
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
