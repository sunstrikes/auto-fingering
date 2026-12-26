from __future__ import annotations

import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from gated_importers import import_skypiano, import_thumbset


class GatedImporterTest(unittest.TestCase):
    def test_thumbset_zip_uses_metadata_and_preserves_partial_labels(self) -> None:
        metadata = {
            "0000000000123000000-1_fingering.txt": {
                "alias": "123.musicxml-right-0",
                "musicxml_path": "windows/123.musicxml/123.musicxml-right-0.musicxml",
                "hand": "right",
                "idx_om": 0,
                "onsets": [i / 10 for i in range(8)],
                "offsets": [i / 10 + 0.05 for i in range(8)],
                "pitchs": [60 + i for i in range(8)],
                "fingers": [1, 0, 2, 0, 3, 0, 4, 5],
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / "thumbset.zip"
            with ZipFile(archive_path, "w") as archive:
                archive.writestr(
                    "ThumbSet_v1.0/windows_metadata.json",
                    json.dumps(metadata),
                )
            rows = import_thumbset(archive_path, max_windows_per_score=32, min_labels=2)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["hand"], "RH")
        self.assertEqual(rows[0]["sec"], 0.001)
        self.assertEqual(rows[0]["labels"][0], [1, 0, 2, 0, 3, 0, 4, 5])

    def test_skypiano_tier_c_is_context_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data/P01/graded/clementi_op36/r1"
            path.mkdir(parents=True)
            rows = [
                {"onset": i / 10, "offset": i / 10 + 0.05, "pitch": 60 + i, "hand": "R", "finger": (i % 5) + 1, "tier": "A" if i < 4 else "C"}
                for i in range(8)
            ]
            csv_path = path / "fingering.csv.gz"
            with gzip.open(csv_path, "wt", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            default_rows = import_skypiano(Path(tmp))
            all_rows = import_skypiano(Path(tmp), include_motion_tier_c=True)
        self.assertEqual(len(default_rows), 1)
        self.assertEqual(default_rows[0]["source"], "skypiano_repertoire")
        self.assertEqual(default_rows[0]["source_piece_id"], "skypiano_piece_graded_clementi_op36")
        self.assertEqual(sum(bool(f) for f in default_rows[0]["labels"][0]), 4)
        self.assertEqual(sum(bool(f) for f in all_rows[0]["labels"][0]), 8)

    def test_skypiano_pairs_hands_and_clusters_performance_chords(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data/P02/technique1/fink_14/r1"
            path.mkdir(parents=True)
            rows = []
            # Create 4 clustered 2-note chords (10ms apart) in both RH and LH
            for k in range(4):
                t = k * 0.4
                rows.append({"onset": t, "offset": t + 0.2, "pitch": 60 + k, "hand": "R", "finger": 1, "tier": "A"})
                rows.append({"onset": t + 0.010, "offset": t + 0.2, "pitch": 64 + k, "hand": "R", "finger": 3, "tier": "A"})
                rows.append({"onset": t, "offset": t + 0.2, "pitch": 48 + k, "hand": "L", "finger": 5, "tier": "A"})
                rows.append({"onset": t + 0.012, "offset": t + 0.2, "pitch": 52 + k, "hand": "L", "finger": 2, "tier": "A"})
            csv_path = path / "fingering.csv.gz"
            with gzip.open(csv_path, "wt", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            out = import_skypiano(Path(tmp))
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["piece_id"], out[1]["piece_id"])
        self.assertEqual(out[0]["source"], "skypiano_technique")
        self.assertEqual(out[0]["source_piece_id"], "skypiano_piece_technique1_fink_14")
        # Each 2-note chord within 25ms must share the exact same onset tick
        rh = next(r for r in out if r["hand"] == "RH")
        self.assertEqual(rh["notes"][0][0], rh["notes"][1][0])


if __name__ == "__main__":
    unittest.main()
