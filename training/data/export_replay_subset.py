"""Small SPROUT extract for the deployed demo's replay mode (D-028).

Keeps the 300 prompts of the replay benchmark sample (runs/bench-sprout300-*/sample.jsonl)
and only the columns the runtime reads: key, dataset, prompt, golden_answer and each
models.yaml role's `sprout_column`. Same schema as SPROUT, so the replay client reads it
unchanged; point runtime `replay.sprout_dir` at the output directory.

Also writes examples.json: a few short prompts (one per source) for the query box.

    python training/data/export_replay_subset.py --sample runs/bench-sprout300-<ts>/sample.jsonl \
        --out deploy/replay
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import yaml

ROOT = Path(__file__).resolve().parents[2]
KEEP = ["key", "dataset", "prompt", "golden_answer"]
EXAMPLE_MAX_CHARS = 200  # short enough to show as a chip
EXAMPLES_PER_SOURCE = 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--sprout-dir", type=Path, default=ROOT / "training/cache/sprout")
    ap.add_argument("--out", type=Path, default=ROOT / "deploy/replay")
    args = ap.parse_args()

    ids = {json.loads(line)["id"] for line in args.sample.read_text().splitlines() if line.strip()}
    roles = yaml.safe_load((ROOT / "config/base/models.yaml").read_text())["roles"]
    cols = KEEP + sorted({r["sprout_column"] for r in roles.values() if r.get("sprout_column")})

    parts = []
    for f in sorted(args.sprout_dir.glob("*.parquet")):
        tb = pq.read_table(f, columns=cols)
        mask = pa.array([k in ids for k in tb.column("key").to_pylist()])
        parts.append(tb.filter(mask))
    table = pa.concat_tables(parts)
    if table.num_rows != len(ids):
        raise SystemExit(f"found {table.num_rows} of {len(ids)} sample prompts in SPROUT")

    args.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, args.out / "sprout_demo.parquet", compression="zstd")

    examples: list[dict[str, str]] = []
    seen: dict[str, int] = {}
    rows = sorted(table.select(["dataset", "prompt"]).to_pylist(), key=lambda r: len(r["prompt"]))
    for r in rows:
        p = r["prompt"].strip()
        src = "/".join(r["dataset"].split("/")[:2])  # e.g. lighteval/MATH
        if len(p) <= EXAMPLE_MAX_CHARS and seen.get(src, 0) < EXAMPLES_PER_SOURCE:
            seen[src] = seen.get(src, 0) + 1
            examples.append({"source": src, "prompt": p})
    (args.out / "examples.json").write_text(json.dumps(examples, indent=2) + "\n")
    size = (args.out / "sprout_demo.parquet").stat().st_size / 1e6
    print(f"{table.num_rows} prompts, columns {cols}, {size:.1f} MB; {len(examples)} examples")


if __name__ == "__main__":
    main()
