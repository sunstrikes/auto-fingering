// Export Key Contacts JSON for test-corpus/05-realworld-wuchang.musicxml from any V4/V2 potentials JSON,
// enabling direct closed-loop MuJoCo 28-DoF verification via `services/hand_physics/benchmarks/wuchang_benchmark.py`.
import { createJiti } from "jiti";
import { JSDOM } from "jsdom";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { parseArgs } from "node:util";

const { values } = parseArgs({
  options: {
    score: { type: "string", default: "test-corpus/05-realworld-wuchang.musicxml" },
    "dump-input": { type: "string" },
    "potentials-json": { type: "string" },
    out: { type: "string" },
    mode: { type: "string", default: "v4-physics" },
    unary: { type: "string", default: "1.0" },
    transition: { type: "string", default: "0.0" },
    "intra-chord": { type: "string", default: "0.25" },
    ergonomic: { type: "string", default: "0.008" },
  },
});

const repoRoot = process.cwd();
const load = createJiti(resolve(repoRoot, "package.json"), { fsCache: false, jsx: true });
const { parseMusicXml } = load("./src/musicxml/parser.ts");
const { DEFAULT_HAND_SPAN_PROFILE } = load("./src/domain/types.ts");
const { solveFingering } = load("./src/solver/solveFingering.ts");
const { buildHandPostureIndex } = load("./src/components/handPostureModel.ts");
const { extractKeyContacts, computeKeyContactsHash } = load("./src/handSim/protocol.ts");

const xmlPath = resolve(repoRoot, values.score);
const scoreDoc = parseMusicXml(readFileSync(xmlPath, "utf8"), { DOMParser: new JSDOM("").window.DOMParser });

// Build canonical per-hand row JSON matching `features.py` schema (tick=round(sec*200), sec=0.005)
const TICK_HZ = 200;
const notesByHand = { RH: [], LH: [] };
const uidsByHand = { RH: [], LH: [] };
for (const sl of scoreDoc.onsetSlices) {
  for (const n of sl.notes) {
    const t = Math.max(0, Math.round(n.onsetSec * TICK_HZ));
    const d = Math.max(1, Math.round(Math.max(0.05, n.durationSec) * TICK_HZ));
    notesByHand[sl.hand].push([t, d, n.midi]);
    uidsByHand[sl.hand].push(n.noteUid);
  }
}

if (values["dump-input"]) {
  const rows = [];
  for (const hand of ["RH", "LH"]) {
    const other = hand === "RH" ? "LH" : "RH";
    rows.push({
      name: `wuchang-${hand}`,
      piece_id: "wuchang",
      hand,
      sec: 1.0 / TICK_HZ,
      notes: notesByHand[hand],
      other_hand_notes: notesByHand[other],
      labels: [new Array(notesByHand[hand].length).fill(0)],
      source: "wuchang",
      domain: "score",
    });
  }
  const p = resolve(repoRoot, values["dump-input"]);
  mkdirSync(dirname(p), { recursive: true });
  writeFileSync(p, JSON.stringify(rows), "utf8");
  console.log(`Dumped Wuchang input rows -> ${p} (RH=${notesByHand.RH.length}, LH=${notesByHand.LH.length})`);
  process.exit(0);
}

if (!values["potentials-json"] || !values.out) {
  throw new Error("Provide either --dump-input <path> OR both --potentials-json <path> and --out <path>");
}

const pots = JSON.parse(readFileSync(resolve(repoRoot, values["potentials-json"]), "utf8"));
const unaryLogitsByUid = {};
const noteLogProbsByUid = {};
const transitionLogitsByPair = new Map();
const intraChordLogitsByPair = new Map();

for (const hand of ["RH", "LH"]) {
  const pred = pots[`wuchang-${hand}`];
  const uids = uidsByHand[hand];
  if (!pred || pred.marg_log_probs.length !== uids.length) {
    throw new Error(`Mismatch for wuchang-${hand}: pred=${pred?.marg_log_probs?.length} vs uids=${uids.length}`);
  }
  pred.marg_log_probs.forEach((vec, i) => {
    const uid = uids[i];
    unaryLogitsByUid[uid] = Float32Array.from(vec);
    noteLogProbsByUid[uid] = Float32Array.from(vec);
  });
  for (const [u, v, mat] of pred.voice_pairs || []) {
    transitionLogitsByPair.set(`${uids[u]}->${uids[v]}`, Float32Array.from(mat));
  }
  for (const [u, v, mat] of pred.intra_pairs || []) {
    intraChordLogitsByPair.set(`${uids[u]}->${uids[v]}`, Float32Array.from(mat));
  }
}

const prior = {
  noteLogProbsByUid,
  lambda: 1.0,
  perNoteCap: 6.0,
  unaryLogitsByUid,
  transitionLogitsByPair,
  intraChordLogitsByPair,
  structuredWeights: {
    unary: Number(values.unary),
    transition: Number(values.transition),
    intraChord: Number(values["intra-chord"]),
    chordTuple: 0.0,
    ergonomic: Number(values.ergonomic),
  },
};

const solveResult = solveFingering(scoreDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE, { prior });
const postureIndex = buildHandPostureIndex(scoreDoc, solveResult, DEFAULT_HAND_SPAN_PROFILE);
const contacts = extractKeyContacts(postureIndex);
const contactsHash = computeKeyContactsHash(contacts);
const onsetTimesSec = [...new Set(scoreDoc.onsetSlices.map((s) => s.onsetSec))].sort((a, b) => a - b);

const payload = {
  scorePath: values.score,
  mode: values.mode,
  handModel: "M",
  contactsHash,
  measureCount: scoreDoc.measureCount,
  lastOnsetSec: onsetTimesSec.at(-1) ?? 0,
  warningCount: solveResult.warnings.length,
  highRiskCount: solveResult.warnings.filter((w) => w.severity === "danger").length,
  earlyReleaseCount: Object.keys(solveResult.earlyReleasesByNoteUid ?? {}).length,
  fingerByNoteUid: solveResult.fingerByNoteUid,
  onsetTimesSec,
  contacts,
};

const outPath = resolve(repoRoot, values.out);
mkdirSync(dirname(outPath), { recursive: true });
writeFileSync(outPath, JSON.stringify(payload, null, 2), "utf8");
console.log(
  `Exported Wuchang contacts -> ${outPath} (contacts=${contacts.length}, warn=${payload.warningCount}, danger=${payload.highRiskCount}, earlyRel=${payload.earlyReleaseCount})`
);
