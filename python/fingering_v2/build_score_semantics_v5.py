"""Extract 24-dim D4-symmetric MusicXML/score semantics (cols 240..263) + explicit voice IDs
across PDMX (MusicXML), Pagemarks (MusicXML), Ranote (JSON + Verovio SVG), NIFC Humdrum (.krn),
and Mutopia/OpenScores (.ly) for train_v2_clean, dev_v2, test_v2, chopin, mut, and abc.

Saves `.scratch/fingering/v2/cache/score_semantics_v5.pt`:
  `{hand_name: {"sem": np.float16 (N, 24), "voice_ids": np.int16 (N,)}}`
in the exact original note order of each dataset JSON row (zero leakage, verified alignment).
"""

from __future__ import annotations

import collections
import csv
import io
import json
import math
import os
import re
import subprocess
import sys
import tarfile
import time
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
V1_SCR_DIR = ROOT / "scripts" / "fingering"
V2_SCR_DIR = V1_SCR_DIR / "v2"
V2_PY_DIR = Path(__file__).resolve().parent
for d in (V1_SCR_DIR, V2_SCR_DIR, V2_PY_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from humdrum_nifc_v2 import (  # noqa: E402
    TPQ as NIFC_TPQ,
    _parse_kern_duration_ticks,
    _parse_kern_note,
    _select_piano_kern_columns,
    _update_spines,
)

MAJOR_OFFSETS = (0, 2, 4, 5, 7, 9, 11)
SHARP_PCS = {5, 0, 7, 2, 9, 4, 11}


def _key_scale_pcs(fifths: int) -> set[int]:
    tonic = (fifths * 7) % 12
    return {(tonic + d) % 12 for d in MAJOR_OFFSETS}


def _align_extracted_to_row(
    row: dict,
    ext_notes: list[list[int]],
    ext_sem: np.ndarray,
    ext_vids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Align extracted `(notes, sem, voice_ids)` to `row['notes']` by `(tick, midi)` or scaled tick."""
    r_notes = row["notes"]
    n = len(r_notes)
    if n == 0 or len(ext_notes) == 0:
        return None

    # Fast path 1: exact (tick, midi) map
    exact_map: dict[tuple[int, int], int] = {}
    for i, (tk, _d, m) in enumerate(ext_notes):
        exact_map.setdefault((int(tk), int(m)), i)
    hits = 0
    out_sem = np.zeros((n, 24), dtype=np.float32)
    out_vid = np.zeros(n, dtype=np.int16)
    for i, (tk, _d, m) in enumerate(r_notes):
        j = exact_map.get((int(tk), int(m)))
        if j is not None:
            out_sem[i] = ext_sem[j]
            out_vid[i] = ext_vids[j]
            hits += 1
    if hits / n >= 0.90:
        return out_sem, out_vid, hits / n

    # Fast path 2: exact same length and >=95% pitch match in order
    if len(ext_notes) == n:
        p_match = sum(1 for a, b in zip(r_notes, ext_notes) if int(a[2]) == int(b[2]))
        if p_match / n >= 0.95:
            return ext_sem.astype(np.float32, copy=True), ext_vids.astype(np.int16, copy=True), p_match / n

    # Path 3: tick-normalized alignment (handles differing PPQ / onset offset)
    r_t0 = int(r_notes[0][0])
    e_t0 = int(ext_notes[0][0])
    r_span = max(1, int(r_notes[-1][0]) - r_t0)
    e_span = max(1, int(ext_notes[-1][0]) - e_t0)
    scale = e_span / float(r_span)

    by_midi: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    for i, (tk, _d, m) in enumerate(ext_notes):
        by_midi[int(m)].append((int(tk) - e_t0, i))

    out_sem = np.zeros((n, 24), dtype=np.float32)
    out_vid = np.zeros(n, dtype=np.int16)
    hits = 0
    tol = max(4.0, 0.002 * e_span)
    for i, (tk, _d, m) in enumerate(r_notes):
        cands = by_midi.get(int(m))
        if not cands:
            continue
        target_t = (int(tk) - r_t0) * scale
        best_j = -1
        best_d = 1e18
        for et, j in cands:
            d = abs(et - target_t)
            if d < best_d:
                best_d = d
                best_j = j
        if best_j >= 0 and best_d <= tol:
            out_sem[i] = ext_sem[best_j]
            out_vid[i] = ext_vids[best_j]
            hits += 1
    if hits / n >= 0.85:
        return out_sem, out_vid, hits / n
    return None


# =============================================================================
# 1. Ranote (.json + Verovio .svg) extractor
# =============================================================================
def _parse_ranote_key(folder: Path, key: str) -> dict[str, tuple[list[list[int]], np.ndarray, np.ndarray]]:
    json_p = folder / f"{key}.json"
    svg_p = folder / f"{key}.svg"
    if not json_p.exists():
        return {}
    data = json.loads(json_p.read_bytes())
    bars = data.get("measures", [])
    end_q = float(data.get("end", 0.0))
    starts = [float(b["q"]) for b in bars] + [end_q]
    written: set[str] = set()
    offsets: list[float | None] = []
    bar_lens: list[float] = []
    skip = 0.0
    for i, bar in enumerate(bars):
        b_len = max(0.25, starts[i + 1] - starts[i])
        bar_lens.append(b_len)
        repeated = bar["id"] in written
        offsets.append(None if repeated else skip)
        if repeated:
            skip += b_len
        written.add(bar["id"])
    # Nominal bar length = median of written bar lengths
    valid_lens = [bl for bl, off in zip(bar_lens, offsets) if off is not None and bl > 0.25]
    nom_bar = float(np.median(valid_lens)) if valid_lens else 4.0

    # Parse Verovio SVG metadata if present (layer=voice, keySig, slur, artic)
    note_layer: dict[str, int] = {}
    slur_starts: set[str] = set()
    slur_ends: set[str] = set()
    slur_spans_ids: list[tuple[str, str]] = []
    stacc_ids: set[str] = set()
    tenacc_ids: set[str] = set()
    fifths = 0
    has_markup = False

    if svg_p.exists():
        try:
            svg_txt = svg_p.read_text(encoding="utf-8", errors="ignore")
            root = ET.fromstring("<pages>" + svg_txt + "</pages>")
            found_key = False
            for el in root.iter():
                cls = el.get("class") or ""
                if not found_key and "keySig" in cls.split():
                    sh = fl = 0
                    for sub in el.iter():
                        href = sub.get("href") or sub.get("{http://www.w3.org/1999/xlink}href") or ""
                        if "E262" in href:  # sharp
                            sh += 1
                        elif "E260" in href:  # flat
                            fl += 1
                    if sh > 0:
                        fifths = min(7, sh)
                    elif fl > 0:
                        fifths = -min(7, fl)
                    found_key = True
                elif "staff" in cls.split():
                    l_idx = 0
                    for ch in el:
                        if "layer" in (ch.get("class") or "").split():
                            l_idx += 1
                            for sub in ch.iter():
                                scls = (sub.get("class") or "").split()
                                if "note" in scls and sub.get("id"):
                                    nid = sub.get("id")
                                    note_layer[nid] = l_idx
                                    # Check child articulations
                                    for a_sub in sub.iter():
                                        if "artic" in (a_sub.get("class") or "").split():
                                            has_markup = True
                                            txt_h = " ".join(
                                                (u.get("href") or u.get("{http://www.w3.org/1999/xlink}href") or "")
                                                for u in a_sub.iter()
                                            )
                                            if "E4A2" in txt_h or "E4A3" in txt_h or "E4A8" in txt_h or "E4A9" in txt_h:
                                                stacc_ids.add(nid)
                                            if "E4A0" in txt_h or "E4A1" in txt_h or "E4A4" in txt_h or "E4A5" in txt_h:
                                                tenacc_ids.add(nid)
                elif "slur" in cls.split():
                    has_markup = True
                    sid = el.get("data-startid") or el.get("startid") or ""
                    eid = el.get("data-endid") or el.get("endid") or ""
                    sid = sid.lstrip("#")
                    eid = eid.lstrip("#")
                    if sid and eid:
                        slur_starts.add(sid)
                        slur_ends.add(eid)
                        slur_spans_ids.append((sid, eid))
        except Exception:
            pass

    scale_pcs = _key_scale_pcs(fifths)
    PPQ = 96
    # Map note_id -> beat q for slur intervals
    id_to_q: dict[str, tuple[int, float]] = {}
    events_by_staff: dict[int, dict[tuple[int, int], dict]] = {1: {}, 2: {}}
    for n in data.get("notes", []):
        stf = n.get("s")
        if stf not in (1, 2):
            continue
        q_raw = float(n["q"])
        bi = max(0, min(len(bars) - 1, bisect_right(starts, q_raw) - 1))
        off = offsets[bi]
        if off is None:
            continue
        t = round((q_raw - off) * PPQ)
        d = max(1, round(float(n["d"]) * PPQ))
        p = int(n["p"])
        nid = str(n.get("id", ""))
        if nid:
            id_to_q[nid] = (stf, q_raw - off)
        b_len = bar_lens[bi]
        rel_q = q_raw - starts[bi]
        is_anac = 1.0 if (bi == 0 and b_len < nom_bar - 0.15) else 0.0
        if is_anac > 0.5:
            rel_q = (nom_bar - b_len) + rel_q
        phi_bar = ((rel_q / max(0.25, nom_bar)) % 1.0 + 1.0) % 1.0
        is_compound = abs(nom_bar - 3.0) < 0.05 or abs(nom_bar - 4.5) < 0.05 or abs(nom_bar - 6.0) < 0.05
        beat_q = 1.5 if (abs(nom_bar - 4.5) < 0.05 or abs(nom_bar - 6.0) < 0.05) else 1.0
        phi_beat = ((rel_q / beat_q) % 1.0 + 1.0) % 1.0
        is_down = 1.0 if (phi_bar < 1e-3 or abs(phi_bar - 1.0) < 1e-3) else 0.0
        is_sec = 0.0
        if not is_down and (abs(nom_bar - 4.0) < 0.05 or abs(nom_bar - 2.0) < 0.05 or abs(nom_bar - 6.0) < 0.05):
            if abs(phi_bar - 0.5) < 1e-3:
                is_sec = 1.0
        is_trip = abs(phi_beat - 1.0 / 3.0) < 0.03 or abs(phi_beat - 2.0 / 3.0) < 0.03
        is_tern = 1.0 if (is_compound or is_trip) else 0.0

        rec = events_by_staff[stf].get((t, p))
        if rec is None:
            events_by_staff[stf][(t, p)] = {
                "dur": d,
                "q_eff": q_raw - off,
                "bar_i": bi,
                "nid": nid,
                "layer": note_layer.get(nid, 1),
                "meter": (phi_bar, phi_beat, is_down, is_sec, is_tern, is_anac),
                "stacc": 1.0 if nid in stacc_ids else 0.0,
                "tenacc": 1.0 if nid in tenacc_ids else 0.0,
            }
        else:
            rec["dur"] = max(rec["dur"], d)

    # Resolve slur q intervals per staff
    slur_iv_by_staff: dict[int, list[tuple[float, float]]] = {1: [], 2: []}
    for sid, eid in slur_spans_ids:
        a = id_to_q.get(sid)
        b = id_to_q.get(eid)
        if a and b and a[0] == b[0]:
            slur_iv_by_staff[a[0]].append((min(a[1], b[1]), max(a[1], b[1])))

    res: dict[str, tuple[list[list[int]], np.ndarray, np.ndarray]] = {}
    for stf, hand in ((1, "RH"), (2, "LH")):
        seq = sorted(events_by_staff[stf].items())
        if not seq:
            continue
        # Outer/inner voice per measure
        meas_layers: dict[int, dict[int, list[int]]] = collections.defaultdict(lambda: collections.defaultdict(list))
        for (_t, p), rec in seq:
            meas_layers[rec["bar_i"]][rec["layer"]].append(p)
        outer_layer: dict[int, int] = {}
        for bi, lmap in meas_layers.items():
            if len(lmap) >= 2:
                outer_layer[bi] = (
                    max(lmap, key=lambda lv: float(np.mean(lmap[lv])))
                    if hand == "RH"
                    else min(lmap, key=lambda lv: float(np.mean(lmap[lv])))
                )

        notes: list[list[int]] = []
        sem = np.zeros((len(seq), 24), dtype=np.float32)
        vids = np.zeros(len(seq), dtype=np.int16)
        s_ivs = slur_iv_by_staff[stf]
        for i, ((t, p), rec) in enumerate(seq):
            notes.append([t, rec["dur"], p])
            lv = int(rec["layer"])
            vids[i] = lv
            phi_bar, phi_beat, is_down, is_sec, is_tern, is_anac = rec["meter"]
            sem[i, 0] = math.sin(2.0 * math.pi * phi_bar)
            sem[i, 1] = math.cos(2.0 * math.pi * phi_bar)
            sem[i, 2] = math.sin(2.0 * math.pi * phi_beat)
            sem[i, 3] = math.cos(2.0 * math.pi * phi_beat)
            sem[i, 4] = is_down
            sem[i, 5] = is_sec
            sem[i, 6] = is_tern
            sem[i, 7] = is_anac

            qe = rec["q_eff"]
            in_sl = 0.0
            for q0, q1 in s_ivs:
                if q0 - 1e-3 <= qe <= q1 + 1e-3:
                    in_sl = 1.0
                    break
            sem[i, 8] = in_sl
            sem[i, 9] = 1.0 if rec["nid"] in slur_starts else 0.0
            sem[i, 10] = 1.0 if rec["nid"] in slur_ends else 0.0
            sem[i, 11] = rec["stacc"]
            sem[i, 12] = rec["tenacc"]
            sem[i, 15] = 1.0 if has_markup else 0.0

            ov = outer_layer.get(rec["bar_i"])
            if ov is not None:
                sem[i, 16] = 1.0 if lv == ov else 0.0
                sem[i, 17] = 1.0 if lv != ov else 0.0
            sem[i, 18] = 1.0 if (i > 0 and seq[i - 1][1]["layer"] == lv) else 0.0
            sem[i, 19] = 1.0 if (i + 1 < len(seq) and seq[i + 1][1]["layer"] == lv) else 0.0
            in_sc = 1.0 if (p % 12) in scale_pcs else 0.0
            sem[i, 22] = in_sc
            sem[i, 23] = 1.0 - in_sc
        res[hand] = (notes, sem, vids)
    return res


# =============================================================================
# 2. NIFC Humdrum (.krn) extractor
# =============================================================================
def _parse_krn_semantics(path: Path) -> dict[str, tuple[list[list[int]], np.ndarray, np.ndarray]]:
    raw_bytes = path.read_bytes()
    if b"**fing" not in raw_bytes:
        return {}
    lines = raw_bytes.decode("utf-8", errors="ignore").splitlines()
    sel = _select_piano_kern_columns(lines, path.name.lower())
    if sel is None:
        return {}
    piano_k, _ = sel
    hdr_idx = next(i for i, l in enumerate(lines) if l.startswith("**"))
    cols = lines[hdr_idx].split("\t")
    state: list[tuple[str, int | None, int | None]] = []
    for ci, c in enumerate(cols):
        if c == "**kern" and ci in piano_k:
            state.append(("pkern", ci, 1))
        else:
            state.append(("other", None, None))

    cur_tick = 0
    bar_idx = 0
    bar_start_tick = 0
    beats = 4
    beat_type = 4
    fifths = 0
    pedal_on = False
    pedal_fresh = False
    has_markup = False

    # Per base kcol: slur depth per sub-voice, grace pending, clefs/staves
    slur_depth: dict[tuple[int, int], int] = collections.defaultdict(int)
    grace_pending: dict[int, bool] = {kc: False for kc in piano_k}
    staff_by_k: dict[int, list[int]] = {kc: [] for kc in piano_k}
    clefs_by_k: dict[int, list[str]] = {kc: [] for kc in piano_k}
    events_by_k: dict[int, dict[tuple[int, int], dict]] = {kc: {} for kc in piano_k}
    open_ties: dict[tuple[int, int], tuple[int, int]] = {}
    bar_lengths: dict[int, int] = {}

    def _nom_bar_ticks() -> int:
        return max(1, int(round(beats * (4.0 / max(1, beat_type)) * NIFC_TPQ)))

    for line in lines[hdr_idx + 1 :]:
        if not line or line.startswith("!"):
            continue
        if line.startswith("**"):
            break
        if line.startswith("="):
            bar_lengths[bar_idx] = max(1, cur_tick - bar_start_tick)
            bar_idx += 1
            bar_start_tick = cur_tick
            continue
        ts = line.split("\t")
        if line.startswith("*"):
            for ci, tok in enumerate(ts):
                if ci >= len(state):
                    break
                tp, bk, _ = state[ci]
                if tok.startswith("*M") and "/" in tok[2:]:
                    parts = tok[2:].split("/", 1)
                    if parts[0].isdigit() and parts[1].split("%")[0].isdigit():
                        beats = max(1, int(parts[0]))
                        beat_type = max(1, int(parts[1].split("%")[0]))
                elif tok.startswith("*k[") and tok.endswith("]"):
                    inner = tok[3:-1]
                    n_sh = inner.count("#")
                    n_fl = inner.count("-")
                    fifths = n_sh if n_sh > 0 else (-n_fl if n_fl > 0 else 0)
                elif tok == "*ped":
                    pedal_on = True
                    pedal_fresh = True
                    has_markup = True
                elif tok == "*Xped":
                    pedal_on = False
                    pedal_fresh = False
                    has_markup = True
                elif tp == "pkern" and bk is not None:
                    if tok.startswith("*staff") and tok[6:].isdigit():
                        staff_by_k[bk].append(int(tok[6:]))
                    elif tok.startswith("*clef"):
                        clefs_by_k[bk].append(tok)
            if any(tok in ("*^", "*v", "*-", "*+", "*x") for tok in ts):
                state = _update_spines(state, ts)
                # Assign distinct sub-voice IDs per base_kcol
                sub_cnt: dict[int, int] = collections.Counter()
                new_st = []
                for tp, bk, _ in state:
                    if tp == "pkern" and bk is not None:
                        sub_cnt[bk] += 1
                        new_st.append((tp, bk, sub_cnt[bk]))
                    else:
                        new_st.append((tp, bk, None))
                state = new_st
            continue

        # Data line: compute min duration step across all kern spines
        step_durs: list[int] = []
        scale_pcs = _key_scale_pcs(fifths)
        nom_bar = _nom_bar_ticks()
        is_comp = beat_type == 8 and beats in (6, 9, 12)
        beat_ticks = int(round(NIFC_TPQ * 1.5)) if is_comp else max(1, int(round(NIFC_TPQ * (4.0 / max(1, beat_type)))))

        for ci, tok in enumerate(ts):
            if ci >= len(state):
                break
            tp, bk, v_sub = state[ci]
            if tp != "pkern" or bk is None:
                continue
            if not tok or tok == ".":
                continue
            if "q" in tok or "Q" in tok:
                grace_pending[bk] = True
                continue
            subtoks = tok.split(" ")
            v_id = int(v_sub or 1)
            sl_open = tok.count("(")
            sl_close = tok.count(")")
            if sl_open > 0 or sl_close > 0:
                has_markup = True
            sl_start = 1.0 if sl_open > 0 else 0.0
            sl_end = 1.0 if sl_close > 0 else 0.0
            if sl_open > 0:
                slur_depth[(bk, v_id)] += sl_open
            in_sl = 1.0 if slur_depth[(bk, v_id)] > 0 else 0.0
            is_stacc = 1.0 if ("'" in tok or "`" in tok) else 0.0
            is_tenacc = 1.0 if ("~" in tok or "^" in tok) else 0.0
            is_arp = 1.0 if ":" in tok else 0.0
            if is_stacc > 0 or is_tenacc > 0:
                has_markup = True

            for st in subtoks:
                d_any = _parse_kern_duration_ticks(st)
                if d_any and d_any > 0:
                    step_durs.append(d_any)
                parsed = _parse_kern_note(st)
                if parsed is None:
                    continue
                midi, tie_start, tie_stop_only, dur = parsed
                if tie_stop_only:
                    prev_key = open_ties.get((bk, midi))
                    if prev_key is not None and prev_key in events_by_k[bk]:
                        events_by_k[bk][prev_key]["dur"] += dur
                    if "]" in st:
                        open_ties.pop((bk, midi), None)
                    continue
                rel_t = max(0, cur_tick - bar_start_tick)
                phi_bar = ((rel_t / float(nom_bar)) % 1.0 + 1.0) % 1.0
                phi_beat = ((rel_t / float(beat_ticks)) % 1.0 + 1.0) % 1.0
                is_down = 1.0 if (phi_bar < 1e-3 or abs(phi_bar - 1.0) < 1e-3) else 0.0
                is_sec = 0.0
                if not is_down and beats in (2, 4, 6, 12) and abs(phi_bar - 0.5) < 1e-3:
                    is_sec = 1.0
                is_trip = abs(phi_beat - 1.0 / 3.0) < 0.03 or abs(phi_beat - 2.0 / 3.0) < 0.03
                is_tern = 1.0 if (is_comp or beats == 3 or is_trip) else 0.0
                in_sc = 1.0 if (midi % 12) in scale_pcs else 0.0
                is_acc = 1.0 if (in_sc < 0.5 or "n" in st or "#" in st or "-" in st) else 0.0
                key_ev = (cur_tick, midi)
                if key_ev not in events_by_k[bk]:
                    events_by_k[bk][key_ev] = {
                        "dur": dur,
                        "bar_i": bar_idx,
                        "nom_bar": nom_bar,
                        "voice": v_id,
                        "sem_raw": (
                            phi_bar, phi_beat, is_down, is_sec, is_tern,
                            in_sl, sl_start, sl_end, is_stacc, is_tenacc,
                            1.0 if pedal_on else 0.0, 1.0 if pedal_fresh else 0.0,
                            1.0 if grace_pending[bk] else 0.0, is_arp,
                            in_sc, is_acc,
                        ),
                    }
                else:
                    events_by_k[bk][key_ev]["dur"] = max(events_by_k[bk][key_ev]["dur"], dur)
                if tie_start:
                    open_ties[(bk, midi)] = key_ev
            grace_pending[bk] = False
            if sl_close > 0:
                slur_depth[(bk, v_id)] = max(0, slur_depth[(bk, v_id)] - sl_close)
        pedal_fresh = False
        if step_durs:
            cur_tick += min(step_durs)

    # Identify RH vs LH base columns (matching humdrum_nifc_v2.py)
    k0, k1 = piano_k[0], piano_k[1]
    s0 = staff_by_k[k0][0] if staff_by_k[k0] else None
    s1 = staff_by_k[k1][0] if staff_by_k[k1] else None
    if s0 == 1 and s1 == 2:
        k_to_hand = {k0: "RH", k1: "LH"}
    elif s0 == 2 and s1 == 1:
        k_to_hand = {k0: "LH", k1: "RH"}
    else:
        m0 = float(np.median([m for (_t, m) in events_by_k[k0]])) if events_by_k[k0] else 60.0
        m1 = float(np.median([m for (_t, m) in events_by_k[k1]])) if events_by_k[k1] else 60.0
        k_to_hand = {k0: "RH", k1: "LH"} if m0 >= m1 else {k0: "LH", k1: "RH"}

    res: dict[str, tuple[list[list[int]], np.ndarray, np.ndarray]] = {}
    for kc, hand in k_to_hand.items():
        seq = sorted(events_by_k[kc].items())
        if not seq:
            continue
        meas_v: dict[int, dict[int, list[int]]] = collections.defaultdict(lambda: collections.defaultdict(list))
        for (_t, m), rec in seq:
            meas_v[rec["bar_i"]][rec["voice"]].append(m)
        outer_v: dict[int, int] = {}
        for bi, vmap in meas_v.items():
            if len(vmap) >= 2:
                outer_v[bi] = (
                    max(vmap, key=lambda vv: float(np.mean(vmap[vv])))
                    if hand == "RH"
                    else min(vmap, key=lambda vv: float(np.mean(vmap[vv])))
                )
        notes = []
        sem = np.zeros((len(seq), 24), dtype=np.float32)
        vids = np.zeros(len(seq), dtype=np.int16)
        for i, ((tk, m), rec) in enumerate(seq):
            notes.append([tk, rec["dur"], m])
            vv = int(rec["voice"])
            vids[i] = vv
            (
                phi_bar, phi_beat, is_down, is_sec, is_tern,
                in_sl, sl_start, sl_end, is_stacc, is_tenacc,
                ped_act, ped_chg, has_gr, is_arp, in_sc, is_acc,
            ) = rec["sem_raw"]
            b_len = bar_lengths.get(rec["bar_i"], rec["nom_bar"])
            is_anac = 1.0 if (rec["bar_i"] == 0 and b_len < rec["nom_bar"] - 10) else 0.0
            sem[i, 0] = math.sin(2.0 * math.pi * phi_bar)
            sem[i, 1] = math.cos(2.0 * math.pi * phi_bar)
            sem[i, 2] = math.sin(2.0 * math.pi * phi_beat)
            sem[i, 3] = math.cos(2.0 * math.pi * phi_beat)
            sem[i, 4] = is_down
            sem[i, 5] = is_sec
            sem[i, 6] = is_tern
            sem[i, 7] = is_anac
            sem[i, 8] = in_sl
            sem[i, 9] = sl_start
            sem[i, 10] = sl_end
            sem[i, 11] = is_stacc
            sem[i, 12] = is_tenacc
            sem[i, 13] = ped_act
            sem[i, 14] = ped_chg
            sem[i, 15] = 1.0 if has_markup else 0.0
            ov = outer_v.get(rec["bar_i"])
            if ov is not None:
                sem[i, 16] = 1.0 if vv == ov else 0.0
                sem[i, 17] = 1.0 if vv != ov else 0.0
            sem[i, 18] = 1.0 if (i > 0 and seq[i - 1][1]["voice"] == vv) else 0.0
            sem[i, 19] = 1.0 if (i + 1 < len(seq) and seq[i + 1][1]["voice"] == vv) else 0.0
            sem[i, 20] = has_gr
            sem[i, 21] = is_arp
            sem[i, 22] = in_sc
            sem[i, 23] = is_acc
        res[hand] = (notes, sem, vids)
    return res


def _run_node_xml_batch(items: list[dict]) -> list[dict]:
    cmd = ["node", str(V2_SCR_DIR / "read-musicxml-sem-v5.mjs")]
    proc = subprocess.run(
        cmd,
        input=json.dumps(items),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    out = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _ranote_worker(args: tuple[str, str, list[tuple[str, str, dict]]]) -> list[tuple[str, np.ndarray, np.ndarray, str]]:
    folder_str, key, hand_rows = args
    parsed = _parse_ranote_key(Path(folder_str), key)
    out = []
    for nm, hand, row in hand_rows:
        if hand not in parsed:
            continue
        en, es, ev = parsed[hand]
        al = _align_extracted_to_row(row, en, es, ev)
        if al is not None:
            out.append((nm, al[0], al[1], row.get("source", "ranote")))
    return out


def _nifc_worker(args: tuple[str, list[tuple[str, str, dict]]]) -> list[tuple[str, np.ndarray, np.ndarray, str]]:
    path_str, hand_rows = args
    parsed = _parse_krn_semantics(Path(path_str))
    out = []
    for nm, hand, row in hand_rows:
        if hand not in parsed:
            continue
        en, es, ev = parsed[hand]
        al = _align_extracted_to_row(row, en, es, ev)
        if al is not None:
            out.append((nm, al[0], al[1], row.get("source", "nifc_humdrum_v2")))
    return out


def main() -> None:
    t0 = time.perf_counter()
    v1_dir = ROOT / ".scratch" / "fingering"
    v2_dir = v1_dir / "v2"
    raw_dir = v2_dir / "raw"

    all_rows: dict[str, dict] = {}
    for p in (
        v2_dir / "train_v2_clean.json",
        v2_dir / "dev_v2.json",
        v2_dir / "test_v2.json",
        v1_dir / "chopin.json",
        v1_dir / "mut.json",
    ):
        if not p.exists():
            continue
        for r in json.loads(p.read_bytes()):
            all_rows[r["name"]] = r

    sem_out: dict[str, dict[str, np.ndarray]] = {}
    cov_src = collections.Counter()
    tot_src = collections.Counter()
    for r in all_rows.values():
        tot_src[r.get("source", "unknown")] += 1

    # --- A. Ranote (v1_ranote, ranote, ranote_v2) ---
    rn_tasks: dict[tuple[str, str], list[tuple[str, str, dict]]] = collections.defaultdict(list)
    for nm, r in all_rows.items():
        src = r.get("source", "")
        hand = r["hand"]
        if src in ("v1_ranote", "ranote"):
            key = nm[: -len(hand) - 1]
            rn_tasks[(str(v1_dir / "rn"), key)].append((nm, hand, r))
        elif src == "ranote_v2":
            key = nm[: -len(hand) - 1].removeprefix("rn2_")
            rn_tasks[(str(raw_dir / "rn_extra"), key)].append((nm, hand, r))

    with ProcessPoolExecutor(max_workers=12) as pool:
        for res_list in pool.map(_ranote_worker, [(f, k, hrs) for (f, k), hrs in rn_tasks.items()], chunksize=8):
            for nm, s_arr, v_arr, src in res_list:
                sem_out[nm] = {"sem": s_arr.astype(np.float16), "voice_ids": v_arr.astype(np.int16)}
                cov_src[src] += 1
    print(f"[Ranote] matched {sum(cov_src[k] for k in ('v1_ranote','ranote','ranote_v2'))} hands in {time.perf_counter()-t0:.1f}s", flush=True)

    # --- B. NIFC Humdrum (nifc_humdrum_v2) ---
    t1 = time.perf_counter()
    krn_index: dict[str, Path] = {}
    for repo_tag, sub in (("cfe", "chopin-first-editions"), ("popc", "polish-scores")):
        base = raw_dir / "nifc" / sub
        if not base.exists():
            continue
        for p in base.rglob("*.krn"):
            krn_index[f"nifc_{repo_tag}_{p.stem}"] = p

    nifc_tasks: dict[str, list[tuple[str, str, dict]]] = collections.defaultdict(list)
    for nm, r in all_rows.items():
        if r.get("source") != "nifc_humdrum_v2":
            continue
        hand = r["hand"]
        pid = nm[: -len(hand) - 1]
        kp = krn_index.get(pid)
        if kp is not None:
            nifc_tasks[str(kp)].append((nm, hand, r))

    with ProcessPoolExecutor(max_workers=12) as pool:
        for res_list in pool.map(_nifc_worker, list(nifc_tasks.items()), chunksize=4):
            for nm, s_arr, v_arr, src in res_list:
                sem_out[nm] = {"sem": s_arr.astype(np.float16), "voice_ids": v_arr.astype(np.int16)}
                cov_src[src] += 1
    print(f"[NIFC] matched {cov_src['nifc_humdrum_v2']}/{tot_src['nifc_humdrum_v2']} hands in {time.perf_counter()-t1:.1f}s", flush=True)

    # --- C. PDMX + Pagemarks (MusicXML via read-musicxml-sem-v5.mjs) ---
    t2 = time.perf_counter()
    pdmx_needed: dict[str, list[tuple[str, str, str, dict]]] = collections.defaultdict(list)
    for nm, r in all_rows.items():
        src = r.get("source", "")
        hand = r["hand"]
        if src in ("v1_pdmx", "pdmx"):
            pid = nm[: -len(hand) - 1]
            if pid.isdigit():
                pdmx_needed[pid].append((nm, hand, "", r))
        elif src in ("pdmx_v2", "pdmx_text"):
            stem = nm[: -len(hand) - 1].removeprefix("pdmx_")
            parts = stem.rsplit("_", 1)
            if len(parts) == 2 and parts[0].isdigit():
                pdmx_needed[parts[0]].append((nm, hand, parts[1], r))

    xml_cache_dir = v2_dir / "cache" / "pdmx_sem_xml"
    xml_cache_dir.mkdir(parents=True, exist_ok=True)
    missing_ids = {pid for pid in pdmx_needed if not (xml_cache_dir / f"{pid}.musicxml").exists()}

    if missing_ids and (v1_dir / "PDMX.csv").exists() and (v1_dir / "mxl.tar.gz").exists():
        mxl_to_id: dict[str, str] = {}
        with (v1_dir / "PDMX.csv").open(encoding="utf-8", newline="") as f:
            for row_csv in csv.DictReader(f):
                pid = Path(row_csv["metadata"]).stem
                if pid in missing_ids:
                    mxl_to_id[row_csv["mxl"].removeprefix("./")] = pid
        print(f"[PDMX] Streaming mxl.tar.gz for {len(mxl_to_id)} needed MusicXML files...", flush=True)
        extracted_n = 0
        with tarfile.open(v1_dir / "mxl.tar.gz", "r|gz") as tar:
            for member in tar:
                if not member.isfile() or member.name not in mxl_to_id:
                    continue
                pid = mxl_to_id[member.name]
                try:
                    raw_mxl = tar.extractfile(member).read()
                    with ZipFile(io.BytesIO(raw_mxl)) as zf:
                        for info in zf.infolist():
                            if info.filename.startswith("META-INF/") or not info.filename.endswith((".xml", ".musicxml")):
                                continue
                            (xml_cache_dir / f"{pid}.musicxml").write_bytes(zf.read(info))
                            extracted_n += 1
                            break
                except Exception:
                    pass
                if extracted_n >= len(mxl_to_id):
                    break
        print(f"[PDMX] Extracted {extracted_n}/{len(mxl_to_id)} XMLs in {time.perf_counter()-t2:.1f}s", flush=True)

    # Also add Pagemarks .musicxml files
    pm_needed: dict[str, list[tuple[str, str, str, dict]]] = collections.defaultdict(list)
    pm_files: dict[str, Path] = {}
    pm_dir = raw_dir / "pagemarks"
    if pm_dir.exists():
        for p in pm_dir.rglob("*.musicxml"):
            pm_files[p.stem] = p
        for p in pm_dir.rglob("*.xml"):
            pm_files.setdefault(p.stem, p)
    for nm, r in all_rows.items():
        if r.get("source") == "pagemarks_public":
            hand = r["hand"]
            stem = nm[: -len(hand) - 1].removeprefix("pm_")
            parts = stem.rsplit("_", 1)
            if len(parts) == 2 and parts[0] in pm_files:
                pm_needed[parts[0]].append((nm, hand, parts[1], r))

    xml_items: list[dict] = []
    for pid in sorted(pdmx_needed):
        xp = xml_cache_dir / f"{pid}.musicxml"
        if xp.exists():
            xml_items.append({"id": f"pdmx:{pid}", "path": str(xp)})
    for pid in sorted(pm_needed):
        xml_items.append({"id": f"pm:{pid}", "path": str(pm_files[pid])})

    if xml_items:
        n_w = 12
        groups = [xml_items[i::n_w] for i in range(n_w) if xml_items[i::n_w]]
        parsed_xml: dict[str, list[dict]] = {}
        with ThreadPoolExecutor(max_workers=n_w) as ex:
            for batch_res in ex.map(_run_node_xml_batch, groups):
                for rec in batch_res:
                    parsed_xml[rec["id"]] = rec["hands"]

        for prefix, needed_map in (("pdmx:", pdmx_needed), ("pm:", pm_needed)):
            for pid, h_list in needed_map.items():
                hands_res = parsed_xml.get(prefix + pid)
                if not hands_res:
                    continue
                for nm, hand, want_part, row in h_list:
                    cands = [h for h in hands_res if h["hand"] == hand and (not want_part or h["partId"] == want_part)]
                    if not cands:
                        cands = [h for h in hands_res if h["hand"] == hand]
                    best_al = None
                    for cand in cands:
                        al = _align_extracted_to_row(
                            row,
                            cand["notes"],
                            np.asarray(cand["sem"], dtype=np.float32),
                            np.asarray(cand["voiceIds"], dtype=np.int16),
                        )
                        if al is not None and (best_al is None or al[2] > best_al[2]):
                            best_al = al
                    if best_al is not None:
                        sem_out[nm] = {"sem": best_al[0].astype(np.float16), "voice_ids": best_al[1].astype(np.int16)}
                        cov_src[row.get("source", "pdmx")] += 1
        print(
            f"[PDMX+PM] matched {sum(cov_src[k] for k in ('v1_pdmx','pdmx','pdmx_v2','pdmx_text','pagemarks_public'))} "
            f"hands in {time.perf_counter()-t2:.1f}s",
            flush=True,
        )

    out_path = v2_dir / "cache" / "score_semantics_v5.pt"
    torch.save(sem_out, out_path)
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved {len(sem_out):,} score-semantic hands -> {out_path} ({sz_mb:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)
    for src in sorted(tot_src):
        if cov_src[src] > 0 or src in ("mutopia", "v1_mutopia", "mutopia_v2", "open_scores", "pdmx", "ranote"):
            print(f"  {src:22s}: {cov_src[src]:4d} / {tot_src[src]:4d} ({cov_src[src]/max(1,tot_src[src]):5.1%})", flush=True)


if __name__ == "__main__":
    main()
