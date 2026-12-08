"""Export the demo's replay set (D-047) from recorded benchmark runs.

    uv run python -m bench.reporting.export_replay_set \
        --run v1=runs/bench-public-pilot-20261207T130607Z:scores_regraded.jsonl \
        --run v2=runs/bench-public-pilot-v2strict-20261207T131940Z:scores.jsonl \
        --out deploy/replay/pilot40.jsonl.gz

Each `--run VERSION=RUN_DIR:SCORES_FILE` takes, from RUN_DIR/spans.jsonl, every trace of
that router version and pairs it with its request record, the sample item (sample.jsonl,
matched on the prompt text) and its score row (policy `neuroroute` for v1, `neuroroute_v2`
for v2). Every prompt must appear exactly once per version, and the score files must be
the ones the README's results table was computed from.

The output is one `neuroroute.api.playback.Recording` per line, gzipped.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

from neuroroute.api.playback import Grade, Recording
from neuroroute.core.contracts.enums import RouterVersion
from neuroroute.core.contracts.trace import RequestStart, Trace

POLICY = {RouterVersion.V1: "neuroroute", RouterVersion.V2: "neuroroute_v2"}


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def export_run(version: RouterVersion, run: Path, scores_file: str) -> list[Recording]:
    meta = json.loads((run / "meta.json").read_text())
    threshold = float(meta["bench_config"]["quality"]["pass_threshold"])
    items = {i["prompt"]: i for i in _jsonl(run / "sample.jsonl")}
    scores = {r["item_id"]: r for r in _jsonl(run / scores_file) if r["policy"] == POLICY[version]}
    starts: dict[str, RequestStart] = {}
    out: list[Recording] = []
    for rec in _jsonl(run / "spans.jsonl"):
        if rec.get("type") == "request":
            starts[rec["request_id"]] = RequestStart.model_validate(rec)
        elif rec.get("type") == "trace":
            trace = Trace.model_validate(rec)
            if trace.version is not version:
                continue
            item = items[trace.request.text]
            row = scores[item["id"]]
            start = starts[trace.request_id].model_copy(update={"version": version})
            grade = Grade(
                item_id=item["id"],
                source=item["source"],
                grading=item["grading"],
                golden_answer=str(item["golden_answer"]),
                score=float(row["score"]),
                pass_threshold=threshold,
                run_id=meta["run_id"],
            )
            out.append(Recording(version=version, grade=grade, start=start, trace=trace))
    ids = [r.grade.item_id for r in out]
    if sorted(ids) != sorted(items[p]["id"] for p in items) or len(set(ids)) != len(ids):
        raise SystemExit(f"{run}: {version.value} traces do not cover each prompt exactly once")
    order = {items[p]["id"]: n for n, p in enumerate(items)}
    return sorted(out, key=lambda r: order[r.grade.item_id])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, help="VERSION=RUN_DIR:SCORES")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    recs: list[Recording] = []
    for spec in args.run:
        ver, rest = spec.split("=", 1)
        run, scores = rest.rsplit(":", 1)
        recs += export_run(RouterVersion(ver), Path(run), scores)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8", compresslevel=9) as f:
        for r in recs:
            f.write(r.model_dump_json() + "\n")
    print(f"{len(recs)} recordings -> {args.out} ({args.out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
