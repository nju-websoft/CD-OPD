"""Prepare the pinned 14,116-row English DAPO training split."""
import argparse
import json
from pathlib import Path
import re

from huggingface_hub import hf_hub_download
import pyarrow as pa
import pyarrow.parquet as pq

from opd.contextual_digest.prompts import reasoning_messages


def prepare(rows):
    prepared = []
    for row in rows:
        problem = row["prompt"].strip()
        answer = row["solution"]
        if isinstance(answer, float) and answer.is_integer():
            answer = int(answer)
        if not problem or not re.fullmatch(r"[+-]?\d+", str(answer).strip()):
            raise ValueError("Training problems require text and an integer reference")
        prepared.append({"data_source": "math_dapo", "prompt": reasoning_messages(problem),
                         "reward_model": {"style": "rule", "ground_truth": str(int(answer))}})
    if len(prepared) != 14116:
        raise ValueError(f"Expected 14,116 English problems, got {len(prepared)}")
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path("configs/data_sources.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("runtime/downloads"))
    args = parser.parse_args()
    source = json.loads(args.sources.read_text())["train"]
    target = args.output_dir / "train.parquet"
    if target.exists():
        raise FileExistsError(f"Prepared split already exists at {target}")
    raw = hf_hub_download(repo_id=source["repo_id"], repo_type="dataset",
                         revision=source["revision"], filename=source["file"], local_dir=args.cache_dir)
    rows = prepare(pq.read_table(raw).to_pylist())
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), target, compression="zstd")
    print(f"Wrote {len(rows)} problems to {target}")


if __name__ == "__main__":
    main()
