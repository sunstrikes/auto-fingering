import { expect, it } from "vitest";
import { comparableSpeed, forScoreRevision, mergeResumeEvidence, observedMeasures, recordResumePass, resumeTarget, type ResumePractice } from "../src/practice/resumePractice";

it("requires independent comparable passes, respects pins, and clears a recommendation after a clean pass", () => {
  let state: ResumePractice = { fingerprint: "a", suggest: true, last: 3 };
  const bpms = Array(32).fill(100);
  const add = (missed: boolean, speed: number, at: number) => {
    state = recordResumePass(state, { covered: new Map([[16, missed], [20, missed]]), mode: "both", tempoMultiplier: speed, at }, bpms);
  };
  add(true, 0.8, 1);
  add(true, 0.6, 2);
  expect(resumeTarget(state, "both", 0.8, 32, bpms)?.reason).toBe("last");
  add(true, 0.88, 3);
  expect(comparableSpeed(0.8, 0.88)).toBe(true);
  expect(resumeTarget(state, "both", 0.8, 32, bpms)).toMatchObject({measure: 15, trouble: 16});
  expect(resumeTarget(state, "lh-only", 0.8, 32, bpms)?.reason).toBe("last");
  expect(resumeTarget({...state, next: 24}, "both", 0.8, 32, bpms)?.measure).toBe(24);
  add(false, 0.8, 4);
  expect(resumeTarget(state, "both", 0.8, 32, bpms)?.reason).toBe("last");
});

it("does not infer completed measures from a planned ending or partial segment", () => {
  const steps = [0, 0, 1, 1, 2, 2].map((measureIndex, stepIndex) => ({ measureIndex, stepIndex }));
  const played = steps.slice(1);
  const attribution = {
    matchedNotes: [0, 1, 2, 3].map(stepIndex => ({stepIndex})),
    measureFaultCounts: { 0: {missed: 2, extra: 0, hesitations: 0}, 1: {missed: 1, extra: 0, hesitations: 0}, 2: {missed: 1, extra: 0, hesitations: 0} }
  };
  expect([...observedMeasures(steps, played, attribution)]).toEqual([[1, true]]);
});

it("keeps comparable misses cleared when the tempo changes without a new performance", () => {
  const baseBpms = [120, 125];
  let state: ResumePractice = { fingerprint: "a", suggest: true };
  for (const [index, bpm] of [100, 100, 92].entries()) {
    state = recordResumePass(state, { covered: new Map([[1, index < 2]]), mode: "both",
      tempoMultiplier: bpm / 125, at: index + 1 }, baseBpms);
  }
  expect(state.observations?.[1].map(o => o.speed)).toEqual([100, 100, 92]);
  expect(resumeTarget(state, "both", 108 / 125, 2, baseBpms)).toBeNull();
  const addMiss = (at: number) => recordResumePass(state, { covered: new Map([[1, true]]),
    mode: "both", tempoMultiplier: 100 / 125, at }, baseBpms);
  state = addMiss(4);
  expect(resumeTarget(state, "both", 108 / 125, 2, baseBpms)).toBeNull();
  state = addMiss(5);
  expect(resumeTarget(state, "both", 108 / 125, 2, baseBpms)?.reason).toBe("missed");
});

it("keeps a pin across revisions, activates it only when its coordinate is verified", () => {
  const hashes = { a: ["c", "d"], b: ["c", "d", "e"], c: ["c", "f"] };
  const pinned = { fingerprint: "a", next: 1 };
  const appended = forScoreRevision(pinned, "b", hashes, hashes.b);
  expect(resumeTarget(appended, "both", 1, 3, [])?.measure).toBe(1);
  const changed = forScoreRevision(appended, "c", hashes, hashes.c);
  expect(resumeTarget(changed, "both", 1, 2, [])).toBeNull();
  expect(resumeTarget(forScoreRevision(changed, "a", hashes, hashes.a), "both", 1, 2, [])?.measure).toBe(1);
});

it("merges independent free passes and preserves the dismissal cutoff across preference conflicts", () => {
  const first = { fingerprint: "a", suggest: true, observations: {
    0: [{ passId: "one", at: 1, speed: 100, mode: "both" as const, missed: true }],
  } };
  const second = { ...first, observations: { 0: [{ ...first.observations[0][0], passId: "two" }] } };
  const merged = mergeResumeEvidence(first, second);
  expect(resumeTarget(merged, "both", 1, 1, [100])?.reason).toBe("missed");
  const dismissed = mergeResumeEvidence(merged, { ...second, dismissedThrough: { 0: 1 } });
  expect(resumeTarget(dismissed, "both", 1, 1, [100])).toBeNull();
  expect(mergeResumeEvidence(dismissed, second)).toBe(dismissed);
});
