"""Judge spot-check (docs/08): a sheet of random judged answers, then judge–human agreement.

  python -m bench.reporting.spotcheck make  runs/bench-<name>-<ts>   # writes spotcheck.csv (+ key)
  # a human fills `human_agrees` with y / n (and optionally `human_note`)
  python -m bench.reporting.spotcheck agree runs/bench-<name>-<ts>
  # ^ writes spotcheck_agreement.json

The sheet never shows which policy produced an answer (docs/08: the judge, and the
checker, are blind to the system); `spotcheck_key.csv` maps rows to policies separately.
Rows are distinct (item, answer) pairs, so an answer shared by two policies is checked once.
In a REPLAY run the judge is SPROUT's, not ours; the sheet says so in its `judge` column.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from bench.core.contracts import ItemOutcome
from bench.core.settings import DEFAULT_CONFIG, BenchConfig, load_config
from bench.reporting.report import BenchReport

SHEET = "spotcheck.csv"
KEY = "spotcheck_key.csv"
RESULT = "spotcheck_agreement.json"
COLUMNS = ["row", "item_id", "source", "question", "reference", "answer", "judge",
           "judge_score", "judge_verdict", "human_agrees", "human_note"]  # fmt: skip


class Agreement(BaseModel):
    model_config = ConfigDict(frozen=True)

    n_rows: int
    n_marked: int
    agreement: float | None
    # Agreement within rows the judge passed / failed: a judge can look fine overall
    # while being wrong on most of its failures.
    agreement_on_judge_pass: float | None
    agreement_on_judge_fail: float | None
    # Cohen's kappa between the judge verdict and the human's implied verdict.
    cohen_kappa: float | None


def _outcomes(run_dir: Path) -> list[ItemOutcome]:
    lines = (run_dir / "scores.jsonl").read_text().splitlines()
    return [ItemOutcome.model_validate_json(x) for x in lines if x.strip()]


def make_sheet(run_dir: Path, cfg: BenchConfig) -> Path:
    report = BenchReport.model_validate_json((run_dir / "report.json").read_text())
    items = {
        r["id"]: r for r in map(json.loads, (run_dir / "sample.jsonl").read_text().splitlines())
    }
    seen: dict[tuple[str, str], ItemOutcome] = {}
    for o in _outcomes(run_dir):
        if o.score is not None and o.answer and (o.item_id, o.answer) not in seen:
            seen[(o.item_id, o.answer)] = o
    pool = list(seen.values())
    rng = np.random.default_rng(cfg.spotcheck.seed)
    pick = [pool[i] for i in rng.permutation(len(pool))[: cfg.spotcheck.n]]
    thr = cfg.quality.pass_threshold
    sheet, key = run_dir / SHEET, run_dir / KEY
    with sheet.open("w", newline="") as f, key.open("w", newline="") as k:
        w, kw = csv.DictWriter(f, COLUMNS), csv.writer(k)
        w.writeheader()
        kw.writerow(["row", "policy", "item_id"])
        for i, o in enumerate(pick, 1):
            it = items[o.item_id]
            w.writerow({
                "row": i, "item_id": o.item_id, "source": o.source,
                "question": it["prompt"], "reference": it.get("golden_answer") or "",
                "answer": o.answer, "judge": report.judge, "judge_score": o.score,
                "judge_verdict": "pass" if (o.score or 0) >= thr else "fail",
                "human_agrees": "", "human_note": "",
            })  # fmt: skip
            kw.writerow([i, o.policy, o.item_id])
    return sheet


def _rate(xs: list[bool]) -> float | None:
    return float(np.mean(xs)) if xs else None


def agreement(rows: list[dict[str, str]]) -> Agreement:
    """Agreement from a filled sheet. Rows without y/n in `human_agrees` are skipped."""
    marked = [r for r in rows if r["human_agrees"].strip().lower() in {"y", "n"}]
    judge = [r["judge_verdict"] == "pass" for r in marked]
    agree = [r["human_agrees"].strip().lower() == "y" for r in marked]
    human = [j if a else not j for j, a in zip(judge, agree, strict=True)]
    kappa = None
    if marked:
        po = float(np.mean(agree))
        pj, ph = float(np.mean(judge)), float(np.mean(human))
        pe = pj * ph + (1 - pj) * (1 - ph)
        kappa = None if pe >= 1 else (po - pe) / (1 - pe)
    return Agreement(
        n_rows=len(rows),
        n_marked=len(marked),
        agreement=_rate(agree),
        agreement_on_judge_pass=_rate([a for a, j in zip(agree, judge, strict=True) if j]),
        agreement_on_judge_fail=_rate([a for a, j in zip(agree, judge, strict=True) if not j]),
        cohen_kappa=kappa,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("action", choices=["make", "agree"])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args()
    if args.action == "make":
        print(make_sheet(args.run_dir, load_config(args.config)))
        return
    with (args.run_dir / SHEET).open(newline="") as f:
        a = agreement(list(csv.DictReader(f)))
    (args.run_dir / RESULT).write_text(a.model_dump_json(indent=2))
    print(a.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
