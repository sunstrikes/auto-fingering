"""Build zero-leakage multi-pianist / multi-edition Bag-CRF reference sets (`bag_multi_ref_v5.pt`) for W1.5.

Recovers all multi-pianist interpretations from `pig_fingering_data_{left,right}.npz` (150 pieces / 309 sets)
plus multi-edition / multi-take groups in `train_v2_clean.json` and `train_gated_v31_train.json`,
verifies strict zero-leakage against ALL frozen eval sets (`dev_v2`, `test_v2`, `dev_gated_v31_holdout`,
`chopin`, `mut`, `abc`), and stores aligned `(K, N)` int8 label bags in `orig` encoded note order.
"""

from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
V2_PY_DIR = Path(__file__).resolve().parent
V2_SCR_DIR = ROOT / "scripts" / "fingering" / "v2"
V1_SCR_DIR = ROOT / "scripts" / "fingering"
for d in (V1_SCR_DIR, V2_SCR_DIR, V2_PY_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from common import piece_fingerprint  # noqa: E402
from lumikey_pig_v2 import extract_lumikey_pig_v2  # noqa: E402
from pdmx import mask_shared  # noqa: E402

if sys.path[0] != str(V2_PY_DIR):
    sys.path.insert(0, str(V2_PY_DIR))
from features import encode_sequence  # noqa: E402


def _eval_rows(v1_dir: Path, v2_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for p in (
        v2_dir / "dev_v2.json",
        v2_dir / "test_v2.json",
        v2_dir / "dev_gated_v31_holdout.json",
        v1_dir / "chopin.json",
        v1_dir / "mut.json",
        v1_dir / "abc.json",
    ):
        if p.exists():
            rows.extend(json.loads(p.read_bytes()))
    return rows


def main() -> None:
    t0 = time.perf_counter()
    v1_dir = ROOT / ".scratch" / "fingering"
    v2_dir = v1_dir / "v2"
    raw_dir = v2_dir / "raw"

    eval_rows = _eval_rows(v1_dir, v2_dir)
    eval_fps = [
        piece_fingerprint([r], 13)
        for r in eval_rows
        if len(r["notes"]) >= 24
    ]
    eval_fps = [fp for fp in eval_fps if fp]

    real_cache = torch.load(v2_dir / "cache" / "encoded_v4_real.pt", map_location="cpu", weights_only=False)
    train_items = real_cache["train"]

    # Map (hand, tuple(midis_ord)) -> list of training items
    key_to_items: dict[tuple[str, tuple[int, ...]], list[dict]] = collections.defaultdict(list)
    for it in train_items:
        hand = it["meta"]["hand"]
        midis = tuple(int(m) for m in it["orig"]["midis"])
        key_to_items[(hand, midis)].append(it)

    # 1. Recover ALL multi-pianist recordings from raw PIG .npz (strictly zero-leakage filtered)
    lk_rows, _ = extract_lumikey_pig_v2(raw_dir)
    pig_raw = [r for r in lk_rows if r["source"] == "pig_v2"]
    pig_safe: list[dict] = []
    dropped_eval = 0
    for r in pig_raw:
        fp = piece_fingerprint([r], 13)
        if fp and any(len(fp & efp) >= 0.25 * min(len(fp), len(efp)) for efp in eval_fps):
            dropped_eval += 1
            continue
        pig_safe.append(r)
    pig_safe = mask_shared(pig_safe, eval_rows)

    # Group raw safe PIG label arrays by (hand, ordered midis)
    extra_labels_by_key: dict[tuple[str, tuple[int, ...]], list[np.ndarray]] = collections.defaultdict(list)
    for r in pig_safe:
        enc = encode_sequence(r)
        key = (r["hand"], tuple(int(m) for m in enc["midis"]))
        if key in key_to_items:
            y = enc["y"].astype(np.int8)
            if (y > 0).any():
                extra_labels_by_key[key].append(y)

    # 2. Also collect distinct valid labelings across same-pitch training items (skypiano/thumbset/scales/multi-edition)
    bag_map: dict[str, np.ndarray] = {}
    stats = collections.Counter()

    for key, items in key_to_items.items():
        # Gather unique label sequences from both items and recovered PIG interpretations
        seen: set[bytes] = set()
        uniq_ys: list[np.ndarray] = []
        for it in items:
            y = it["orig"]["y"].astype(np.int8)
            b = y.tobytes()
            if b not in seen and (y > 0).any():
                seen.add(b)
                uniq_ys.append(y)
        for y in extra_labels_by_key.get(key, ()):
            b = y.tobytes()
            if b not in seen and len(y) == len(items[0]["orig"]["y"]):
                seen.add(b)
                uniq_ys.append(y)

        if len(uniq_ys) >= 2:
            # Cap at K=8 distinct interpretations for GPU batch efficiency
            arr = np.stack(uniq_ys[:8], axis=0)  # (K, N) int8
            for it in items:
                nm = it["meta"]["name"]
                src = it["meta"]["source"]
                # Place this item's own label first so y_bag[0] matches orig y
                y0 = it["orig"]["y"].astype(np.int8)
                ordered = [y0] + [y for y in uniq_ys[:8] if not np.array_equal(y, y0)]
                bag_map[nm] = np.stack(ordered[:8], axis=0)
                stats[f"src:{src}"] += 1
                stats["total_bag_hands"] += 1
                stats["total_refs"] += len(ordered[:8])

    out_path = v2_dir / "cache" / "bag_multi_ref_v5.pt"
    torch.save(bag_map, out_path)
    print(
        f"Saved multi-reference Bag-CRF sets -> {out_path}: {len(bag_map):,} hands "
        f"(avg K={stats['total_refs']/max(1,len(bag_map)):.2f}, pig_dropped_eval={dropped_eval}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    for k, v in sorted(stats.items()):
        if k.startswith("src:"):
            print(f"  {k[4:]:24s}: {v:4d} hands", flush=True)


if __name__ == "__main__":
    main()
