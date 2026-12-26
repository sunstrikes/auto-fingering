"""Materialize locally authorized gated fingering sources for V2 training.

This command keeps the restricted archives outside the repository.  It writes
only the normalized note/label JSON consumed by ``train.py`` and records the
same evaluation overlap, motif masking and hygiene checks as the full corpus
builder.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import (
    assert_zero_leakage,
    filter_and_dedup_against_eval,
    group_by_piece,
    is_clean_hand,
    piece_fingerprint,
    write_json,
)
from gated_importers import import_skypiano, import_thumbset


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--eval-json", type=Path, nargs="*", default=[])
    cli.add_argument(
        "--dedup-against-json",
        type=Path,
        nargs="*",
        default=[],
        help="Optional existing training JSONs to deduplicate imported sources against (removes cross-corpus duplicates).",
    )
    cli.add_argument(
        "--reuse-json",
        type=Path,
        default=None,
        help="Optional prior gated JSON from which to carry forward specific --reuse-sources.",
    )
    cli.add_argument("--reuse-sources", nargs="*", default=[])
    cli.add_argument("--thumbset-dir", type=Path, default=None)
    cli.add_argument("--thumbset-max-windows-per-score", type=int, default=32)
    cli.add_argument("--thumbset-min-labels", type=int, default=2)
    cli.add_argument("--skypiano-dir", type=Path, default=None)
    cli.add_argument("--skypiano-include-motion-tier-c", action="store_true")
    args = cli.parse_args()

    candidates = []
    if args.reuse_json and args.reuse_json.exists() and args.reuse_sources:
        keep_srcs = set(args.reuse_sources)
        reused = [r for r in json.loads(args.reuse_json.read_bytes()) if r.get("source") in keep_srcs]
        print(f"[reuse] Loaded {len(reused)} rows from {args.reuse_json} for sources={sorted(keep_srcs)}", flush=True)
        candidates.extend(reused)
    if args.thumbset_dir:
        candidates.extend(
            import_thumbset(
                args.thumbset_dir,
                max_windows_per_score=args.thumbset_max_windows_per_score,
                min_labels=args.thumbset_min_labels,
            )
        )
    if args.skypiano_dir:
        candidates.extend(
            import_skypiano(
                args.skypiano_dir,
                include_motion_tier_c=args.skypiano_include_motion_tier_c,
            )
        )
    if not candidates:
        raise SystemExit("No gated source was supplied or produced any rows")

    eval_rows = []
    for path in args.eval_json:
        eval_rows.extend(json.loads(path.read_bytes()))
    kept, dedup_stats = filter_and_dedup_against_eval(candidates, eval_rows)

    if args.dedup_against_json:
        existing_rows = []
        for path in args.dedup_against_json:
            existing_rows.extend(json.loads(path.read_bytes()))
        existing_motifs = set()
        for pair in group_by_piece(existing_rows).values():
            existing_motifs.update(piece_fingerprint(pair, 13))
        deduped = []
        dropped_existing = 0
        for _pid, pair in group_by_piece(kept).items():
            fp = piece_fingerprint(pair, 13)
            if fp and len(fp & existing_motifs) >= 0.30 * len(fp):
                dropped_existing += 1
                continue
            deduped.extend(pair)
        kept = deduped
        dedup_stats["dropped_existing_train_overlap"] = dropped_existing
    clean = []
    hygiene = Counter()
    for row in kept:
        ok, reason = is_clean_hand(row)
        hygiene[(row.get("source", "unknown"), ok, reason)] += 1
        if ok:
            clean.append(row)
    assert_zero_leakage(clean, eval_rows)
    digest = write_json(args.output, clean)
    by_source = Counter(row.get("source", "unknown") for row in clean)
    labels = sum(sum(bool(f) for f in row["labels"][0]) for row in clean)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": digest,
                "candidates": len(candidates),
                "kept": len(kept),
                "clean": len(clean),
                "labels": labels,
                "bySource": dict(by_source),
                "dedup": dedup_stats,
                "hygiene": {"/".join(map(str, key)): value for key, value in hygiene.items()},
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
