# MusicXML piano auto-fingering

Open a MusicXML or MXL score in the browser, compute two-hand piano fingering, practice step by step, and write the confirmed fingering back to the score without losing layout or markings. You can also start immediately with 48 built-in major scales and arpeggios.

[中文](README.md) · **English**

[![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-8-646CFF?logo=vite&logoColor=white)](https://vite.dev/)
[![Vitest](https://img.shields.io/badge/tested%20with-Vitest-6E9F18?logo=vitest&logoColor=white)](https://vitest.dev/)
[![CI](https://github.com/sunstrikes/auto-fingering/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/sunstrikes/auto-fingering/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

![Both hands practicing a C major scale with high-accuracy fingering, thumb-under preview, and 3D translucent hands](docs/screenshots/practice.png)

*Left-hand notes appear in purple and right-hand notes in teal. At E2 / E4, the practice strip previews the right-hand thumb passing under to F4 while the 88-key keyboard renders the 3D translucent hand overlay. See also the [iPad portrait view](docs/screenshots/practice-ipad.png).*

## How it works

The application separates fingering inference, interactive practice, and 3D physical hand simulation into three decoupled layers. The web frontend runs standalone in the browser, and you can optionally attach the local Python inference runner and MuJoCo physics server.

```mermaid
flowchart LR
  A[".musicxml / .mxl"] --> B["Score parser<br/>Preserves layout & existing fingerings"]
  B --> C["Neural prior<br/>Local ONNX V4.0 3D-physics ensemble or browser model"]
  C --> D["Constraint solver<br/>S/M/L hand span, held notes & wrist cost"]
  D --> E["Sheet music + 88-key studio<br/>Free Studio / Guided Session"]
  D -. "Read-only key contacts" .-> F["Optional: MuJoCo physics backend<br/>Three.js 3D translucent hand overlay"]
  F -.-> E
  E --> G["Pin note anchors / edit chunks"]
  G --> D
  E --> H["Lossless .musicxml / .mxl export"]
```

### Neural prior and constrained search

A neural network predicting one note at a time can assign the same finger to two notes in a chord or propose unreachable spans, whereas hand-written rules alone miss idiomatic phrasing. The solver combines both steps:

1. A neural prior reads surrounding notes and known fingerings to estimate per-note probabilities for fingers 1 through 5 along with intra-chord finger pairing preferences.
2. The TypeScript constraint solver ([`src/solver/solveFingering.ts`](src/solver/solveFingering.ts)) finds a valid path for the selected `S`, `M`, or `L` hand span using backward dynamic programming (or bounded beam A* when held notes span across beats). Pinned anchors, chord non-duplication, and tie continuations act as hard constraints, while movement costs score black-key depth, finger stretch, repeated runs, and wrist travel time.
3. Clicking any note while stopped pins a finger anchor and locally re-solves the affected phrase in a Web Worker while keeping neighboring hand positions consistent.

Switch models under Settings -> Fingering style. When the local high-accuracy service is unavailable, the app falls back to the bundled browser model:

| Mode | Runtime | Details |
| --- | --- | --- |
| High-accuracy service (default) | On-demand local Python subprocess (`/api/fingering`) | V5.1 7-model anatomy-conditioned 3D-physics + DPO-3D ensemble (4x HierarchicalSliceNoteNet + HybridConformerGraph + PolyGraphBiLSTM + 3-layer PhysicsSliceBiLSTM, 62.58M params, v2 28-DoF MuJoCo atlas, 3x3 ulnar tendon-coupling atlas, 264-D score semantics & `held_pairs` edges); prefers lightweight ONNX Runtime, exits after inference, and caches results on disk |
| Sequence model | Browser Web Worker (~164 KiB) | Quantized BiLSTM + CRF; works offline with no backend |
| Lightweight TCN | Browser Web Worker (~120 KiB) | Temporal convolutional network with a smaller footprint |
| Lumikey | Browser Web Worker (~790 KiB) | Pretrained Transformer with finger history |
| Classic | Browser Web Worker (0 bytes) | Ergonomic cost model, repeated-pattern folding, and constrained search |

#### V5.1 score semantics, DPO-3D & held-pair decoding

Building on V4.5, V5.1 upgrades to the v2 continuous key-manifold MuJoCo physics atlases (`mujoco_physics_atlas_v2.npz` / `mujoco_physics_atlas_ulnar_v2.npz`), 264-D score semantics (compatible with zero-semantics pure MIDI input), hand-frame gating, wrist feedback, DPO-3D preference tuning, and explicit held-overlap pair potentials (`held_pairs`, `heldPair=0.35`) in the TypeScript solver. The 7-model ensemble totals `62.58M` params (`239.5 MiB` FP32 PyTorch / `255 MiB` FP32 ONNX; [GitHub Release `weights-v5.1-onnx`](https://github.com/sunstrikes/auto-fingering/releases/tag/weights-v5.1-onnx) / [HuggingFace `strike333/auto-fingering-v2`](https://huggingface.co/strike333/auto-fingering-v2)):

| Benchmark (labels) | V4.5 (`V4.5-UlnarCond3`) | V5.1 (7 models) | Delta |
| --- | ---: | ---: | ---: |
| Untouched `test_v2` NLL / marg / Viterbi (7,994) | 0.7332 / 72.33% / 71.47% | **0.7209 / 72.73% / 72.49%** | **-0.0123 / +0.40 / +1.02 pp** |
| Untouched `test_v2` TS solver / held-steal | 72.42% / 0.10% | **72.94% / 0.07%** | **+0.52 pp / -0.03 pp** |
| Untouched `test_v2 --locks` TS solver (6,038) | 79.51% | **79.60%** | **+0.09 pp** |
| Untouched `mut` TS solver / k2 exact (2,047) | 77.82% / 59.43% | **78.60% / 62.86%** | **+0.78 / +3.43 pp** |
| Untouched `abc` TS solver / quick-reuse (8,757) | 85.66% / 13 | **85.97% / 2** | **+0.31 pp / -84.6%** |
| Untouched `chopin` TS solver (2,254) | **78.88%** | 78.44% | -0.44 pp |
| `gated31` holdout marg / Viterbi / TS (18,944) | n/a | **76.70% / 76.04% / 76.32%** | `heldSteal 1.91%` |
| Ulnar 3D benchmark std tendon E / held locks | 0.1120 / 1 | **0.1017 / 0** | **-9.2% / 0 locks** |
| MuJoCo pass rate: Wuchang / Kaze std / Zuiweida | 80.92% / 75.61% / 67.46% | **81.37% / 76.48% / 68.00%** | **+0.45 / +0.87 / +0.54 pp** |

Note: on the extreme-leap piece *La Campanella* (standard mode), MuJoCo pass rate is `55.00% -> 53.81%` (ordered contact coverage `94.36% -> 89.62%`), and *Kaze* beginner mode is `75.75% -> 75.56%`. Previous V4.5 and V4.0 weights remain archived on the `v4.5` / `v4.0` HuggingFace tags and matching GitHub Releases.

#### V4.5 (`V4.5-UlnarCond3`) anatomy-conditioned ulnar coupling & standard accuracy

Building on the V4.0 3D-physics CRF architecture, V4.5 adds zero-centered `HandAnatomyFiLM`, a 3x3 2D bilinear MuJoCo ulnar tendon-coupling delta atlas (`mujoco_physics_atlas_ulnar.npz`), and a trigram ulnar oscillation strain channel trained via dual-track risk-window counterfactual distillation ([GitHub Release `weights-v4.5-onnx`](https://github.com/sunstrikes/auto-fingering/releases/tag/weights-v4.5-onnx) / [HuggingFace `strike333/auto-fingering-v2`](https://huggingface.co/strike333/auto-fingering-v2)). The studio adds beginner/developing/standard ulnar presets, a 30-second anchored MIDI calibration wizard, one-click standard-vs-guarded comparison, and 3D knuckle strain highlights:

- **Zero standard-mode regression with a smaller bundle** (`anatomy=[1.0, 1.0, 1.0]`, 3 models / 76.5 MiB compressed ONNX vs V4.0's 4 models / 100 MiB): untouched `sequence-test.json` (54 pieces, 7,994 notes) reaches **`71.99%` marg / `71.25%` vit** (`+0.59 / +0.48 pp` over V4.0); untouched `test_v2.json` reaches **`72.32%` marg / `71.50%` vit** (`+0.58 / +0.40 pp`).
- **Ulnar-Beginner 3D MuJoCo benchmark** (`flex34=0.20, flex45=0.30`): mean tendon energy drops from `0.1276` to **`0.0370` (-71.0%)**, high-strain slices drop from `14.5%` to **`5.1%`**, fast 3-4/4-5 oscillations drop from `14` to **`3`**, held ulnar locks drop to **`0`**, and gentle Beyer/Czerny 4th-finger retention stays at **`100.0%`**.

#### V4.0 (`V4-PureReal4`) accuracy & physics improvements

Compared with the V2.9 4-model ensemble, V4.0 trains 100% on physics-cleaned real pianist labels (540,836 labels and 952K explicit active held-overlap edges; zero synthetic pseudo-labels, zero legacy teacher distillation), natively embeds an offline 28-DoF MuJoCo 3D hand atlas plus 2nd-order Minimum-Jerk wrist acceleration inside the 2nd-order CRF, and ships as a lossless FP32 ONNX bundle ([GitHub Release `weights-v4.0-onnx`](https://github.com/sunstrikes/auto-fingering/releases/tag/weights-v4.0-onnx) / [HuggingFace `strike333/auto-fingering-v2`](https://huggingface.co/strike333/auto-fingering-v2)). Under identical TypeScript solver weights and source-agnostic inference (`style_id=0`), untouched holdout and continuous MuJoCo closed-loop results are:

| Benchmark (labels) | V2.9 Prod | V4.0 (`V4-PureReal4`) | Delta |
| --- | ---: | ---: | ---: |
| `dev_v2` NLL / marg / Viterbi (8,697) | 0.7937 / 69.96% / 68.39% | **0.7656 / 70.33% / 69.68%** | **-0.0281 NLL / +1.29 pp vit** |
| `gated31` holdout acc / held-steal (18,944) | 74.86% / 5.11% | **76.06% / 3.82%** | **+1.20 pp / -25% steals** |
| Untouched `test_v2` NLL / solver (7,994) | 0.7534 / 71.80% | **0.7289 / 71.98%** | **-0.0245 NLL / +0.18 pp** |
| Untouched `test_v2` slices: `over held` / `LH` / `finger 5` | 63.87% / 74.69% / 78.49% | **65.83% / 75.63% / 80.42%** | **+1.96 / +0.94 / +1.93 pp** |
| Untouched `test_v2 --locks` solver / whole hands (6,038) | 78.68% / 7 | **79.10% / 9** | **+0.42 pp / +2 hands** |
| Untouched `chopin` solver (2,254) | 75.42% | **79.10%** | **+3.68 pp** |
| Untouched `mut` solver / whole hands (2,047) | 77.09% / 5 | **78.16% / 7** | **+1.07 pp / +2 hands** |
| Untouched `abc` solver / quick-reuse (8,757) | 84.14% / 62 | **86.66% / 31** | **+2.52 pp / -50% quick-reuse** |
| Real 28-DoF MuJoCo "Wuchang" `Overlap>5mm` (118,377 steps) | 8 steps | **0 steps** | **-100% 3D collisions** |

With single-pass inference (`use_tta=false`) and zero-PyTorch streaming ONNX Runtime, 4-thread CPU inference on the 1,224-note "Wuchang" piece takes **`1.61s`** (`3.13s` end-to-end including cold model loading, nearly 2x faster than CPU PyTorch `6.03s`).

Training corpora, holdout evaluations, and reproduction scripts live in [Fingering models, training, and evaluation](docs/practice-and-fingering.md).

### Optional 3D physical hand simulation

When the local MuJoCo service is running, the frontend converts solved fingerings into a read-only `Key Contact` stream and sends it to `/api/physics`. The Python physics backend simulates a 28-DOF standard `M` hand model over an 88-key keyboard with contact validation, streaming trajectories window by window to a Three.js top-down dual-color translucent overlay. The physics layer never modifies sheet-music fingerings; when offline, the keyboard falls back to target key highlights, finger badges, and next-step previews. Details and benchmarks live in [Hand simulation and regression data](docs/fingering/README.md).

## Core capabilities

### Automatic fingering and lossless export

Import `.musicxml`, `.xml`, or `.mxl` files to generate two-hand or single-hand fingerings with inline risk markers (thumb-under, cross-over, position shifts, wide stretches, and score repair suggestions) plus a left-margin measure risk gutter. Switch between `S`, `M`, and `L` hand spans, adjust model influence, optionally ignore printed fingerings, pin individual notes with undo/redo, and export standard W3C MusicXML `<notations><technical><fingering>` tags while keeping original layout, lyrics, and directions intact.

### Free Studio practice

Built-in technique studies provide 48 two-hand scores (12 major keys x scale or major triad arpeggio x 1 or 2 octaves), and any uploaded score can be practiced in the same studio. Controls include `0.25x-1.5x` tempo scaling, metronome with a 1-measure count-in, hands-separate accompaniment, whole-measure A-B looping, and Waiting Mode (accepts rolled chords, flags wrong pitches, and tracks first-try accuracy with one-click retry on trouble measures). Connect a digital piano over Web MIDI with hot-plug support, or play via the on-screen 88-key keyboard or computer keyboard.

### Guided Session

Open Guided Session from the top bar for time-boxed practice (`15`, `25`, or `40 min`). A background worker splits the piece into symbolic chunks and detects repeated passages, then interleaves chunks with spaced repetition, step-by-step waiting, tempo ladders, fading fingering scaffolding, configurable eye-hand span overlays, and hands-on-keys command routing (`A0`, `A#0`, `B0`, `C8`). After continuous play, the app computes a 5-dimension acoustic profile (timing evenness, voicing, articulation, pedal clarity, and hand sync) with local template coaching and optional BYOK external LLM feedback (sending structured summaries only, never raw MIDI timestamps).

![Guided Session planner and 3D hand simulation on a full piece](docs/screenshots/guided.png)

*Guided Session view on "Wuchang": duration, scope, and repeated-passage plan on the left; high-accuracy fingerings, risk gutter, and repair suggestions in the center; 88-key 3D physical hand overlay with `A0` / `C8` command-key badges at the bottom.*

### Local storage and CLI tools

Practice history, anchor drafts, and chunk edits persist in browser IndexedDB with cross-device JSON backup and union merge. Uploaded or dropped scores are also sent to the same-origin `/api/scores` library (`uploaded-scores/` on the included dev/preview servers), while built-in studies and examples stay local. The repository also includes `npm run musescore:import` (`bin/musescore-import.mjs`) to convert MuseScore 4 SVG pages and MIDI into `.musicxml` or `.mxl`.

## Quick start

Prerequisites: Node.js `>=22.12.0` and npm. Local high-accuracy fingering requires Python 3 (`onnxruntime` and `numpy`); optional MuJoCo 3D hand simulation requires Python 3.12 (`>=3.11,<3.13`).

### Frontend only (no Python required)

The browser bundle includes offline fingering models and runs the 88-key piano with target highlights, finger numbers, and next-step previews:

```bash
git clone git@github.com:sunstrikes/auto-fingering.git
cd auto-fingering
npm install
npm run dev
```

Open <https://localhost:5173> and trust the self-signed HTTPS certificate (required for Web MIDI). Start from Technique Studies or open a score from [test-corpus/](test-corpus/).

### Full local stack (frontend + ONNX fingering + 3D hand physics)

1. Install frontend dependencies:

```bash
npm install
```

2. Create Python virtual environments for the local backends you want (`scripts/start.sh` auto-detects `.venv-fingering` and `.venv-physics`):

```bash
# Recommended: lightweight ONNX fingering runtime (~30 MB, no PyTorch, CPU & macOS CoreML)
python3 -m venv .venv-fingering
.venv-fingering/bin/pip install -r server/requirements-service-lite.txt

# Optional: MuJoCo 3D physical hand server (requires Python 3.12)
python3.12 -m venv .venv-physics
.venv-physics/bin/pip install -r services/hand_physics/requirements.txt
```

To enable PyTorch fallback or local ONNX export, install `server/requirements-service.txt` instead of `requirements-service-lite.txt`.

3. Start everything with one command. On first launch, missing weights download automatically from GitHub Releases into `models/local-service/onnx/`. Press `Ctrl+C` to stop all processes cleanly:

```bash
# Production preview mode (default https://localhost:4173; builds dist/ if missing)
./scripts/start.sh
# or npm start / npm run start:preview

# Development mode (https://localhost:5173, hot reload)
./scripts/start.sh --mode dev
```

Common flags (run `./scripts/start.sh --help` for the full list):

```bash
./scripts/start.sh --no-physics      # Frontend + on-demand ONNX fingering only
./scripts/start.sh --frontend-only   # Frontend only (skip local Python)
./scripts/start.sh --auto-port       # Pick free ports automatically on conflict
./scripts/start.sh --check           # Verify runtimes, weights, and ports without starting
```

Service layout and proxy routes:

| Component | Default address / lifecycle | Vite same-origin route | Notes |
| --- | --- | --- | --- |
| Frontend & score library | `https://0.0.0.0:4173` (`5173` in dev mode) | `/api/scores` | Required; generates a self-signed certificate in `.certs/` on first run |
| High-accuracy fingering | On-demand one-shot subprocess (zero idle RAM) | `/api/fingering` | Writes disk cache to `uploaded-scores/.fingering-cache` for instant reloads |
| MuJoCo hand physics | `http://127.0.0.1:8766` | `/api/physics` (HTTP + WebSocket) | Optional; renders continuous 3D translucent hands over the 88-key keyboard |

To render offline high-resolution video from a MuJoCo trajectory JSON (requires local Blender and FFmpeg; see [Blender asset notes](assets/hands/README.md)):

```bash
.venv-physics/bin/python -m services.hand_physics.cli.export_video --trajectory trajectory.json --output hand_sim.mp4
```

## Basic usage

1. Open Technique Studies from the welcome screen or score library (a two-octave C major scale is a quick starting point), or upload a `.musicxml`, `.xml`, or `.mxl` file.
2. Open Settings to pick hand span (`S`, `M`, or `L`) and fingering style; drag the model influence slider and release to recompute if needed.
3. Switch between horizontal scroll and paginated layout, jump between risk markers with `<` and `>`, and click any note while stopped to pin a finger and locally re-solve.
4. Step through with `←` and `→`, audition a step, loop the current measure, or enable Waiting Mode to advance as you play. Without a MIDI piano, desktop users can play white keys on `Z-M` and `Q-I` (`[` and `]` shift octaves), and iPad users can zoom the keyboard for multi-touch chords. Use Focus view and Hide fingerings to test recall (`Esc` exits).
5. Export confirmed fingerings to `.musicxml` or `.mxl` via Download, and use Practice Backup to export or merge progress across devices.

## Development, testing, and deployment

The frontend uses React 19, TypeScript (strict), Tailwind CSS 4, Vite 8, Zustand, OpenSheetMusicDisplay, Three.js, JSZip, and smplr. Optional local backends use ONNX Runtime (or PyTorch fallback) and FastAPI + MuJoCo + OSQP.

### Commands

| Command | Purpose |
| --- | --- |
| `npm start` / `npm run start:preview` | Launch the production-preview stack via `scripts/start.sh` (use `--mode dev` for development) |
| `npm run dev` / `npm run build` / `npm run preview` | Run Vite dev server, production build (`dist/`), or preview server |
| `npm run typecheck` | Run `tsc --noEmit` |
| `npm test` | Run Vitest unit tests and [`test-corpus/`](test-corpus/) regression checks |
| `npx vitest run --coverage` | Generate test coverage under `coverage/` |
| `npm run benchmark:fingering` | Benchmark local inference and local edits on the included "Wuchang" score |
| `npm run dataset:fingering` | Rebuild the public training dataset (see [training data notes](docs/fingering/training-data.md)) |
| `npm run musescore:import` | Run the MuseScore 4 to MusicXML CLI (`bin/musescore-import.mjs`) |
| `.venv-physics/bin/pytest services/hand_physics/tests -v` | Run the headless MuJoCo physics acceptance suite |

### Repository layout

```text
src/
├── domain/        # Core data contracts (NoteEvent, OnsetSlice, PracticeStep)
├── musicxml/      # MusicXML / MXL parsing, lossless write-back, and score repair
├── solver/        # Constrained search, movement costs, repeated runs, and local edits
├── prior/         # Local service client and bundled browser priors (sequence, temporal, lumikey)
├── chunking/      # Symbolic chunking, passage clustering, and manual split/merge overrides
├── guided/        # Guided Session scheduling, fading scaffolding, EHS overlay, and acoustic profile
├── coach/         # External-focus coach (offline templates and optional BYOK adapters)
├── handSim/       # Read-only Key Contact protocol, streaming client, and Three.js hand overlay
├── audio/ midi/   # Piano audio engine, metronome, Web MIDI, and virtual keyboard input
├── persistence/   # IndexedDB storage and cross-device JSON union merge
├── workers/       # fingering.worker and chunking.worker
├── components/    # Score viewer, 88-key keyboard, Guided Session, and settings UI
└── musescore/     # MuseScore 4 SVG/MIDI parsing, alignment, and MusicXML builder
server/            # Vite middleware (/api/scores, /api/fingering, /api/physics) and inference script
services/          # hand_physics (MuJoCo physics backend, IK planner, and Blender video exporter)
scripts/           # Launchers (start.sh, start-mac-mini.sh), browser checks, and training scripts
tests/             # Vitest suites and performance budget gates
test-corpus/       # Regression scores and fixtures
docs/              # ADRs, model evaluations, hand simulation data, and deployment notes
```

### Static deployment and CI

Host `dist/` on any static server to run the frontend with on-demand browser weights; build with `VITE_BUNDLE_PRIOR=0 npm run build` to exclude bundled model binaries. GitHub Actions (`.github/workflows/ci.yml`) runs typecheck, tests, and build verification on Node 22 and 24 in parallel with the Python 3.12 + MuJoCo acceptance suite. EdgeOne Pages deployment instructions are in [docs/deployment-edgeone.md](docs/deployment-edgeone.md).

## Documentation

| Document | Content |
| --- | --- |
| [SPEC.md](SPEC.md) | Product scope, data contracts, algorithms, and acceptance gates |
| [GLOSSARY.md](GLOSSARY.md) | Bilingual domain glossary (Chinese / English) |
| [Fingering models, training, and evaluation](docs/practice-and-fingering.md) | Step-practice design, bundled model architecture, holdout benchmarks, and reproduction steps |
| [Model structure experiments](docs/fingering/model-structure-experiments.md) | Same-onset context branch, gated corpora, and short-run results |
| [Decoder architecture evaluation](docs/fingering/decoder-architecture.md) | LLM-style decoders, autoregressive baseline, and candidate reranking plan |
| [Hand simulation and regression data](docs/fingering/README.md) | MuJoCo physics planning, Three.js top-down overlay, and full-score regression results |
| [Training data provenance](docs/fingering/training-data.md) | Public corpus licenses, source breakdown, deduplication, and dataset rebuild steps |
| [ADR-0001](docs/adr/0001-dual-hand-88key-timeline-studio.md) / [ADR-0002](docs/adr/0002-interactive-practice-midi-waiting-loop.md) / [ADR-0006](docs/adr/0006-mujoco-backend-and-blender-hand-assets.md) | Architecture decisions for the 88-key studio, interactive practice, and MuJoCo / Blender single-source hand assets |
| [MuseScore import notes](docs/musescore-import-phase0.md) | MuseScore 4 SVG and MIDI to MusicXML conversion details |
| [Blender asset notes](assets/hands/README.md) | Single-source standard `M` hand asset pipeline and offline video rendering |
| [EdgeOne deployment](docs/deployment-edgeone.md) | EdgeOne Pages setup, anonymous previews, and project claiming |
| [Test corpus](test-corpus/README.md) | Regression samples and expected behavior |

## Compatibility and limitations

- Layouts target desktop browsers and roughly 10.1-inch iPads in portrait and landscape orientations. Web MIDI requires browser support and permission; the on-screen keyboard and computer keyboard work without it.
- Supports single-hand and two-hand piano scores across A0-C8 (88 keys). Three-or-more-staff scores, four-hand piano, and non-piano instruments are out of scope.
- The 3D physical hand overlay simulates a single standard `M` hand geometry and shows a notice when `S` or `L` span is active. Computed fingerings and hand motion are practice references; adjust anchors to fit your own hands.
- Piano samples load lazily on first playback and fall back to built-in Web Audio synthesis when offline.

## License and third-party notices

Licensed under the [Apache License 2.0](LICENSE). Copyright 2026 sunstrikes; see [NOTICE](NOTICE) for full attributions and dataset terms.

The bundled browser sequence model trains on 34,911 deduplicated printed finger labels from Mutopia, RANOTE, and PDMX (see [training data provenance](docs/fingering/training-data.md)). Optional local V4.0 (`V4-PureReal4`) ensemble weights download on demand via `scripts/fingering/download_weights.py` and are excluded from the repository and static builds. See [NOTICE](NOTICE) for [Lumikey](https://github.com/lumikey/piano-fingering-model), PIG academic provenance notices, and the `VITE_BUNDLE_PRIOR=0` build flag.
