"""Plug-and-play importers for gated academic fingering corpora (PIG, PianoVid-R, ThumbSet, SKY-Piano)."""

from __future__ import annotations

import csv
import gzip
import json
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from common import cluster_hand_onsets, mask_nonmonotonic_chords, normalize_notes, validate_sequence

TICK_HZ = 200  # 5 ms tick resolution for performance/PIG timestamps


def parse_pig_file(path: Path) -> list[dict]:
    """
    Parse one PIG FingeringFiles/*.txt file into paired RH and LH sequence dicts.
    Format columns: noteID onset offset pitch velocity channel finger [extra...]
    channel 0 = RH, channel 1 = LH; finger can be e.g. '3', '-3', or '3_1' (substitution).
    """
    by_hand: dict[str, list[tuple[int, int, int, int]]] = {"RH": [], "LH": []}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "//")):
            continue
        cols = s.split()
        if len(cols) < 7:
            continue
        try:
            onset = float(cols[1])
            offset = max(float(cols[2]), onset + 0.05)
            midi = int(cols[3])
            ch = int(cols[5])
            f_tok = cols[6].split("_")[0]
            finger = abs(int(f_tok))
        except ValueError:
            continue
        if ch not in (0, 1) or not (21 <= midi <= 108) or not (1 <= finger <= 5):
            continue
        hand = "RH" if ch == 0 else "LH"
        t = max(0, round(onset * TICK_HZ))
        d = max(1, round((offset - onset) * TICK_HZ))
        by_hand[hand].append((t, d, midi, finger))

    pid = f"pig_{path.stem}"
    out: list[dict] = []
    for hand, raw in by_hand.items():
        notes, labels = normalize_notes(raw)
        if not notes or not any(labels):
            continue
        row = {
            "name": f"{pid}-{hand}",
            "piece_id": pid,
            "cat": "train",
            "hand": hand,
            "sec": 1.0 / TICK_HZ,
            "notes": notes,
            "labels": [labels],
            "source": "pig",
            "tier": 1,
            "domain": "score",
            "license": "pig-academic",
        }
        validate_sequence(row)
        out.append(row)
    return out


def import_pig(pig_dir: Path | None) -> list[dict]:
    """Load PIG FingeringFiles when manually placed by the user; otherwise print official URL."""
    if not pig_dir or not pig_dir.exists():
        print(
            "[gated] PIG directory not provided/found. Register & download at "
            "https://beam.kisarazu.ac.jp/saito/research/PianoFingeringDataset/",
            flush=True,
        )
        return []
    fdir = pig_dir / "FingeringFiles" if (pig_dir / "FingeringFiles").exists() else pig_dir
    rows: list[dict] = []
    for txt in sorted(fdir.glob("*.txt")):
        rows.extend(parse_pig_file(txt))
    print(f"[pig] Loaded {len(rows)} hands from {fdir}", flush=True)
    return rows


def evaluate_pig_metrics(
    predictions_by_piece_hand: dict[str, list[int]],
    references_by_piece_hand: dict[str, list[list[int]]],
) -> dict[str, float]:
    """Compute standard Nakamura et al. M_gen, M_high, and M_soft metrics across multi-annotator PIG pieces."""
    gen_hits = gen_total = 0
    high_hits = high_total = 0
    soft_hits = soft_total = 0
    for key, refs in references_by_piece_hand.items():
        pred = predictions_by_piece_hand.get(key)
        if not pred or not refs:
            continue
        n = len(pred)
        per_ref = [sum(1 for a, b in zip(pred, r) if a == b and b > 0) for r in refs]
        valid_counts = [sum(1 for b in r if b > 0) for r in refs]
        gen_hits += sum(per_ref)
        gen_total += sum(valid_counts)
        best_idx = max(range(len(refs)), key=lambda idx: per_ref[idx])
        high_hits += per_ref[best_idx]
        high_total += valid_counts[best_idx]
        for i in range(n):
            options = {r[i] for r in refs if r[i] > 0}
            if options:
                soft_total += 1
                if pred[i] in options:
                    soft_hits += 1
    return {
        "M_gen": gen_hits / max(1, gen_total),
        "M_high": high_hits / max(1, high_total),
        "M_soft": soft_hits / max(1, soft_total),
    }


def check_pianovidr_access() -> bool:
    """Check HF_TOKEN access to Timbermorph/PianoVid-R cleanly (never bypass 403 gate)."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        print(
            "[gated] HF_TOKEN not set; skipping Timbermorph/PianoVid-R "
            "(https://huggingface.co/datasets/Timbermorph/PianoVid-R).",
            flush=True,
        )
        return False
    r = subprocess.run(
        [
            "curl",
            "-sSI",
            "-o",
            "/dev/null",
            "-w",
            "%{http_code}",
            "--max-time",
            "15",
            "-H",
            f"Authorization: Bearer {token}",
            "https://huggingface.co/datasets/Timbermorph/PianoVid-R/resolve/main/README.md",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    code = r.stdout.strip()
    if code not in ("200", "302", "307"):
        print(
            f"[gated] Timbermorph/PianoVid-R returned HTTP {code} — accept license terms at "
            "https://huggingface.co/datasets/Timbermorph/PianoVid-R to unlock.",
            flush=True,
        )
        return False
    return True


def import_thumbset(
    thumbset_dir: Path | None,
    max_windows_per_score: int = 32,
    min_labels: int = 2,
) -> list[dict]:
    """Import deterministic, score-balanced ThumbSet windows.

    ThumbSet is distributed as overlapping PIG-encoded windows rather than
    reversible MusicXML.  ``windows_metadata.json`` already contains the
    onset, offset, MIDI pitch and partial finger arrays, so importing that
    index avoids reparsing 178k text files.  Windows are sampled evenly per
    source score and kept as independent training pieces.  Treating all
    windows from one score as a single sequence would make the corpus
    deduplicator discard almost the entire source.

    ``thumbset_dir`` may point at an extracted ``ThumbSet_v1.0`` directory or
    directly at the restricted ZIP supplied by Zenodo.  The importer never
    downloads or republishes the gated archive.
    """
    if not thumbset_dir or not thumbset_dir.exists():
        print(
            "[gated] ThumbSet directory not provided/found. Request access at "
            "https://zenodo.org/records/6433702",
            flush=True,
        )
        return []

    max_per_score = int(max_windows_per_score)
    min_labels = int(min_labels)

    metadata_name = "ThumbSet_v1.0/windows_metadata.json"
    if thumbset_dir.is_file() and thumbset_dir.suffix.lower() == ".zip":
        with ZipFile(thumbset_dir) as archive:
            names = set(archive.namelist())
            if metadata_name not in names:
                candidates = [n for n in names if n.endswith("/windows_metadata.json")]
                if not candidates:
                    raise FileNotFoundError(f"ThumbSet archive has no windows_metadata.json: {thumbset_dir}")
                metadata_name = min(candidates)
            windows = json.loads(archive.read(metadata_name))
    else:
        root = thumbset_dir
        if (root / "ThumbSet_v1.0").is_dir():
            root = root / "ThumbSet_v1.0"
        metadata_path = root / "windows_metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Missing ThumbSet windows_metadata.json under {thumbset_dir}")
        windows = json.loads(metadata_path.read_bytes())

    def score_id(meta: dict, fallback: str) -> str:
        path = str(meta.get("musicxml_path", ""))
        match = re.search(r"(?:^|/)([^/]+)\.musicxml/", path)
        if match:
            return match.group(1).split(".", 1)[0]
        alias = str(meta.get("alias", ""))
        if alias:
            return alias.split(".", 1)[0]
        return fallback.split("-", 1)[0]

    grouped: dict[tuple[str, str], list[tuple[str, dict]]] = defaultdict(list)
    for filename, meta in sorted(windows.items()):
        hand_raw = str(meta.get("hand", "")).lower()
        hand = "RH" if hand_raw in ("right", "rh", "0") else "LH" if hand_raw in ("left", "lh", "1") else ""
        onsets = meta.get("onsets") or []
        offsets = meta.get("offsets") or []
        pitches = meta.get("pitchs") or meta.get("pitches") or []
        fingers = meta.get("fingers") or []
        if not hand or not (len(onsets) == len(offsets) == len(pitches) == len(fingers)):
            continue
        label_count = sum(1 for f in fingers if 1 <= abs(int(f)) <= 5)
        if len(pitches) < 8 or label_count < min_labels:
            continue
        sid = score_id(meta, filename)
        grouped[(sid, hand)].append((filename, meta))

    selected: list[tuple[str, str, dict]] = []
    for (sid, hand), items in sorted(grouped.items()):
        items.sort(key=lambda pair: (int(pair[1].get("idx_om", 0)), pair[0]))
        if max_per_score > 0:
            # Keep an even coverage over the score while avoiding duplicate
            # neighbouring windows from the same target annotation.
            quota = max(1, max_per_score // 2)
            if len(items) > quota:
                indices = [round(i * (len(items) - 1) / (quota - 1)) for i in range(quota)] if quota > 1 else [len(items) // 2]
                items = [items[i] for i in indices]
        selected.extend((sid, hand, meta | {"_filename": filename}) for filename, meta in items)

    rows: list[dict] = []
    for sid, hand, meta in selected:
        onsets = [float(v) for v in meta["onsets"]]
        offsets = [float(v) for v in meta["offsets"]]
        pitches = [int(v) for v in (meta.get("pitchs") or meta.get("pitches"))]
        fingers = [int(v) for v in meta["fingers"]]
        if not onsets:
            continue
        base_t = onsets[0]
        raw = []
        for onset, offset, pitch, finger in zip(onsets, offsets, pitches, fingers, strict=True):
            if not (21 <= pitch <= 108) or not (offset > onset):
                continue
            tick = max(0, round((onset - base_t) * 1000.0))
            dur = max(1, round((offset - onset) * 1000.0))
            label = abs(finger) if 1 <= abs(finger) <= 5 else 0
            raw.append((tick, dur, pitch, label))
        notes, labels = normalize_notes(raw)
        if len(notes) < 8 or sum(bool(f) for f in labels) < min_labels:
            continue
        filename = str(meta.get("_filename", "")).rsplit("/", 1)[-1].removesuffix("_fingering.txt")
        idx = int(meta.get("idx_om", 0))
        window_id = f"{sid}-{hand.lower()}-{idx:05d}-{filename}"
        row = {
            "name": f"thumbset_{window_id}",
            # Each window is independent.  ``source_piece_id`` retains the
            # score-level provenance for later grouped holdout checks.
            "piece_id": f"thumbset_{window_id}",
            "source_piece_id": f"thumbset_{sid}",
            "cat": "train",
            "hand": hand,
            "sec": 0.001,
            "notes": notes,
            "labels": [labels],
            "source": "thumbset_v1",
            "tier": 2,
            "domain": "score",
            "license": "thumbset-research-only",
        }
        validate_sequence(row)
        rows.append(row)

    print(
        f"[thumbset] Loaded {len(rows)} balanced windows from {len(grouped)} score/hand groups "
        f"(max_per_score={max_per_score}, min_labels={min_labels})",
        flush=True,
    )
    return rows


def import_skypiano(skypiano_dir: Path | None, include_motion_tier_c: bool = False) -> list[dict]:
    """Import locally downloaded SKY-Piano fingering CSV files when present.

    The Hugging Face release is access-gated, and file layouts can change
    between pre-1.0 tags.  This importer intentionally accepts the stable
    semantic columns documented by the dataset card (onset, offset, pitch,
    hand and finger) instead of depending on a generated schema.  Human audit
    files are preferred over motion-derived files when both exist.
    """
    if not skypiano_dir or not skypiano_dir.exists():
        print(
            "[gated] SKY-Piano directory not provided/found. Request access at "
            "https://huggingface.co/datasets/SKY-Piano/SKY-Piano",
            flush=True,
        )
        return []

    root = skypiano_dir
    human_files = sorted(root.rglob("fingering_human.csv*"))
    all_files = sorted(root.rglob("fingering.csv*"))
    selected = human_files + [p for p in all_files if p.parent not in {q.parent for q in human_files}]
    rows: list[dict] = []

    def norm_header(value: str) -> str:
        return re.sub(r"[^a-z0-9]", "", value.lower())

    def field(row: dict[str, str], *names: str) -> str:
        norm = {norm_header(k): (v or "") for k, v in row.items()}
        for name in names:
            if norm_header(name) in norm:
                return norm[norm_header(name)]
        return ""

    def hand_value(token: str, finger: int) -> str:
        t = token.strip().lower()
        if t in ("r", "rh", "right", "right_hand", "0"):
            return "RH"
        if t in ("l", "lh", "left", "left_hand", "1"):
            return "LH"
        return "LH" if finger < 0 else "RH"

    for path in selected:
        is_human_file = "fingering_human" in path.name
        opener = gzip.open if path.suffix == ".gz" else open
        raw_by_hand: dict[str, list[tuple[float, float, int, int]]] = {"RH": [], "LH": []}
        try:
            with opener(path, "rt", encoding="utf-8", errors="ignore", newline="") as handle:
                reader = csv.DictReader(handle)
                raw_rows = list(reader)
        except (OSError, csv.Error):
            continue
        if not raw_rows:
            continue
        onset_values: list[float] = []
        parsed: list[tuple[float, float, int, str, int]] = []
        for row in raw_rows:
            try:
                onset = float(field(row, "onset", "onset_s", "onset_sec", "onset_time", "time"))
                offset_token = field(row, "offset", "offset_s", "offset_sec", "offset_time")
                duration_token = field(row, "duration", "duration_s", "duration_sec")
                offset = float(offset_token) if offset_token else onset + max(0.05, float(duration_token or 0.05))
                pitch = round(float(field(row, "pitch", "midi", "midi_pitch", "key")))
                finger_token = field(row, "finger", "fingering", "finger_number")
                finger = int(float(finger_token.split("_", 1)[0])) if finger_token else 0
            except (TypeError, ValueError):
                continue
            if not (21 <= pitch <= 108) or not (offset > onset):
                continue
            if not is_human_file and not include_motion_tier_c and field(row, "tier").strip().upper() == "C":
                # Tier C is model-filled in the upstream release.  Keep the
                # note as context but do not turn a symbolic prior into a hard
                # supervised label unless explicitly requested.
                finger = 0
            hand = hand_value(field(row, "hand", "hand_label", "channel"), finger)
            onset_values.append(onset)
            parsed.append((onset, offset, pitch, hand, finger))
        if not parsed:
            continue
        base = min(onset_values)
        for onset, offset, pitch, hand, finger in parsed:
            raw_by_hand[hand].append(
                (
                    max(0.0, onset - base),
                    max(0.05, offset - base),
                    pitch,
                    abs(finger) if 1 <= abs(finger) <= 5 else 0,
                )
            )
        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            rel = path.as_posix()
        rel_stem = re.sub(r"[^A-Za-z0-9_.-]", "_", rel.rsplit(".", 2)[0])
        pid_base = "skypiano_" + rel_stem
        # Derive performer- & take-independent piece ID for leak-free grouped holdouts
        parts = [p for p in Path(rel).parent.parts if p not in ("data", ".")]
        if parts and re.fullmatch(r"P\d+", parts[0], re.IGNORECASE):
            parts = parts[1:]
        if parts and re.fullmatch(r"[rt]\d+", parts[-1], re.IGNORECASE):
            parts = parts[:-1]
        piece_slug = re.sub(r"[^A-Za-z0-9_.-]", "_", "_".join(parts)) if parts else rel_stem
        is_repertoire = any(p.lower() in ("graded", "free") for p in parts)
        if is_human_file:
            source = "skypiano_human"
            tier = 1
        elif is_repertoire:
            source = "skypiano_repertoire"
            tier = 2
        else:
            source = "skypiano_technique"
            tier = 2
        for hand, raw_sec in raw_by_hand.items():
            clustered = cluster_hand_onsets(raw_sec, tick_hz=TICK_HZ, chord_cluster_sec=0.025)
            notes, labels = normalize_notes(clustered)
            labels = mask_nonmonotonic_chords(notes, labels, hand, tier)
            if len(notes) < 8 or sum(bool(f) for f in labels) < 2:
                continue
            row = {
                "name": f"{pid_base}-{hand}",
                # Shared recording piece_id (without -{hand}) lets dedup link RH/LH other_hand_notes.
                "piece_id": pid_base,
                "source_piece_id": f"skypiano_piece_{piece_slug}",
                "cat": "train",
                "hand": hand,
                "sec": 1.0 / TICK_HZ,
                "notes": notes,
                "labels": [labels],
                "source": source,
                "tier": tier,
                "domain": "performance",
                "license": "cc-by-nc-nd-4.0-research",
            }
            validate_sequence(row)
            rows.append(row)

    print(f"[skypiano] Loaded {len(rows)} hands from {len(selected)} fingering CSV files", flush=True)
    return rows
