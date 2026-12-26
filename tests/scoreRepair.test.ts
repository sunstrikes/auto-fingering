// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import { createElement, act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { JSDOM } from "jsdom";
import { DEFAULT_HAND_SPAN_PROFILE } from "../src/domain/types";
import { parseMusicXml } from "../src/musicxml/parser";
import {
  applyAllScoreRepairsStepped,
  applyAllScoreRepairsToXml,
  applyScoreRepairToXml,
  getScoreRepairSuggestionKey,
  verifyScoreRepairOption,
} from "../src/musicxml/repairWriter";
import { analyzeScoreRepairSuggestions } from "../src/solver/scoreRepair";
import { solveFingering } from "../src/solver/solveFingering";
import { createStudioStore, useStudioStore } from "../src/store/useStudioStore";
import { ScoreRepairPanel } from "../src/components/ScoreRepairPanel";
import App from "../src/App";
import { createSolverClient, type WorkerLike } from "../src/workers/solverClient";
import { handleWorkerRequest } from "../src/workers/fingering.worker";
import type { WorkerRequest, WorkerResponse } from "../src/workers/protocol";
import type { ScoreRendererHandle } from "../src/components/ScoreViewer";

(globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = true;

let mountedRoot: Root | null = null;
let mountedContainer: HTMLElement | null = null;

afterEach(() => {
  if (mountedRoot) {
    act(() => {
      mountedRoot!.unmount();
    });
    mountedRoot = null;
  }
  if (mountedContainer) {
    mountedContainer.remove();
    mountedContainer = null;
  }
  useStudioStore.getState().reset();
});

function createJsdomDom() {
  const dom = new JSDOM("");
  return {
    DOMParser: dom.window.DOMParser,
    XMLSerializer: dom.window.XMLSerializer,
  };
}

describe("Score playability diagnosis & lossless MusicXML repair", () => {
  it("diagnoses chord-over-octave (Measure 69 E2+E3+Ab3), chord-exceeds-5, and held-over-octave with fidelity-ranked options", () => {
    const { DOMParser } = createJsdomDom();

    // 1. Measure 69 scenario: LH E2+E3+Ab3 (16 semitones) while RH already spans Ab4+Db5+Ab5 (full octave)
    const m69Xml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="69">
      <attributes>
        <divisions>4</divisions>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>A</step><alter>-1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <note><chord/><pitch><step>D</step><alter>-1</alter><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <note><chord/><pitch><step>A</step><alter>-1</alter><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>E</step><octave>2</octave></pitch><duration>4</duration><voice>2</voice><staff>2</staff></note>
      <note><chord/><pitch><step>E</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><staff>2</staff></note>
      <note><chord/><pitch><step>A</step><alter>-1</alter><octave>3</octave></pitch><duration>4</duration><voice>2</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>`;

    const doc69 = parseMusicXml(m69Xml, { DOMParser });
    const suggestions69 = analyzeScoreRepairSuggestions(doc69.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(suggestions69).toHaveLength(1);
    expect(suggestions69[0].issueKind).toBe("chord-over-octave");
    expect(suggestions69[0].maxSemitones).toBe(16);

    const strategies69 = suggestions69[0].options.map((o) => o.strategy);
    expect(strategies69).toContain("octave-fold-thin");
    expect(strategies69).toContain("arpeggiate");
    expect(strategies69).not.toContain("hand-redistribution"); // RH already spans an octave
    // Top recommendation folds Ab3 -> Ab2 yielding E2+Ab2+E3
    expect(suggestions69[0].options[0].strategy).toBe("octave-fold-thin");
    expect(suggestions69[0].options[0].previewSummary).toBe("E2+Ab2+E3");
    // Alternative duplicate thinning drops redundant E2 yielding E3+Ab3
    expect(suggestions69[0].options.some((o) => o.previewSummary === "E3+Ab3")).toBe(true);

    // 2. Dual-staff hand-redistribution priority when opposite hand can absorb note within 1 octave
    const redistXml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>1</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
      <note><chord/><pitch><step>G</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
      <note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>`;

    const docRedist = parseMusicXml(redistXml, { DOMParser });
    const sugRedist = analyzeScoreRepairSuggestions(docRedist.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(sugRedist).toHaveLength(1);
    expect(sugRedist[0].options[0].strategy).toBe("hand-redistribution");
    expect(sugRedist[0].options[0].previewSummary).toBe("LH C3+G3 | RH E4+C5");

    // 3. chord-exceeds-5 (6 notes within 1 octave without adjacent 2nd on outer ends)
    const sixNoteXml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><clef><sign>G</sign><line>2</line></clef></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note>
      <note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note>
      <note><chord/><pitch><step>F</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note>
      <note><chord/><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note>
      <note><chord/><pitch><step>A</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note>
      <note><chord/><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>`;

    const doc6 = parseMusicXml(sixNoteXml, { DOMParser });
    const sug6 = analyzeScoreRepairSuggestions(doc6.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(sug6).toHaveLength(1);
    expect(sug6[0].issueKind).toBe("chord-exceeds-5");
    expect(sug6[0].options.some((o) => o.strategy === "octave-fold-thin")).toBe(true);
    expect(sug6[0].options.some((o) => o.strategy === "arpeggiate")).toBe(true);

    // 4. held-over-octave (non-pedal held note collides over octave with later beat)
    const heldConflictXml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><clef><sign>F</sign><line>4</line></clef></attributes>
      <note><pitch><step>E</step><octave>2</octave></pitch><duration>4</duration><voice>2</voice></note>
      <backup><duration>4</duration></backup>
      <note><rest/><duration>2</duration><voice>1</voice></note>
      <note><pitch><step>A</step><alter>-1</alter><octave>3</octave></pitch><duration>2</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>`;

    const docHeld = parseMusicXml(heldConflictXml, { DOMParser });
    const sugHeld = analyzeScoreRepairSuggestions(docHeld.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(sugHeld).toHaveLength(1);
    expect(sugHeld[0].issueKind).toBe("held-over-octave");
    expect(sugHeld[0].options[0].strategy).toBe("clip-duration");
    expect(sugHeld[0].options[0].edits[0]).toEqual({
      kind: "clip-duration",
      noteUid: docHeld.noteEvents[0].noteUid,
      newDurationTick: 2,
    });
  });

  it("applies all 5 DOM edits losslessly in repairWriter (conserving ticks, zero xmlns='', resolving warnings)", () => {
    const { DOMParser, XMLSerializer } = createJsdomDom();

    // A. add-arpeggiate + change-pitch + chord-head remove-note on E2+E3+Ab3
    const chordXml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><clef><sign>F</sign><line>4</line></clef></attributes>
      <note><pitch><step>E</step><octave>2</octave></pitch><duration>2</duration><voice>1</voice><lyric><text>bass</text></lyric></note>
      <note><chord/><pitch><step>E</step><octave>3</octave></pitch><duration>2</duration><voice>1</voice></note>
      <note><chord/><pitch><step>A</step><alter>-1</alter><octave>3</octave></pitch><duration>2</duration><voice>1</voice></note>
      <note><pitch><step>B</step><octave>2</octave></pitch><duration>2</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>`;

    const chordDoc = parseMusicXml(chordXml, { DOMParser });
    const chordSug = analyzeScoreRepairSuggestions(chordDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE)[0];

    // A1: Fold Ab3 -> Ab2 (change-pitch)
    const foldOpt = chordSug.options.find((o) => o.previewSummary === "E2+Ab2+E3")!;
    const foldedXml = applyScoreRepairToXml(chordXml, chordDoc, foldOpt, {
      DOMParser,
      XMLSerializer,
    });
    expect(foldedXml).not.toContain('xmlns=""');
    const foldedDoc = parseMusicXml(foldedXml, { DOMParser });
    expect(foldedDoc.onsetSlices[0].notes.map((n) => n.midi)).toEqual([40, 44, 52]);
    expect(foldedDoc.onsetSlices[1].onsetTick).toBe(2); // Cursor conserved
    const foldedSolve = solveFingering(foldedDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(foldedSolve.warnings.filter((w) => w.type === "unreachable-span")).toHaveLength(0);
    expect(foldedSolve.repairSuggestions).toEqual([]);

    // A2: Thin chord head E2 (remove-note promotes <chord/> sibling E3!)
    const thinOpt = chordSug.options.find((o) => o.previewSummary === "E3+Ab3")!;
    const thinnedXml = applyScoreRepairToXml(chordXml, chordDoc, thinOpt, {
      DOMParser,
      XMLSerializer,
    });
    const thinnedDoc = parseMusicXml(thinnedXml, { DOMParser });
    expect(thinnedDoc.onsetSlices[0].notes.map((n) => n.midi)).toEqual([52, 56]);
    expect(thinnedDoc.onsetSlices[1].onsetTick).toBe(2); // Next note B2 still at tick 2!
    const thinnedSolve = solveFingering(thinnedDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(thinnedSolve.warnings.filter((w) => w.type === "unreachable-span")).toHaveLength(0);

    // A3: add-arpeggiate keeps XSD order before <lyric>
    const arpOpt = chordSug.options.find((o) => o.strategy === "arpeggiate")!;
    const arpXml = applyScoreRepairToXml(chordXml, chordDoc, arpOpt, {
      DOMParser,
      XMLSerializer,
    });
    const arpDoc = parseMusicXml(arpXml, { DOMParser });
    expect(arpDoc.onsetSlices[0].notes.every((n) => n.isArpeggiated)).toBe(true);
    const firstNoteChildren = Array.from(
      arpDoc.noteElementsByUid.get(arpDoc.noteEvents[0].noteUid)!.children
    ).map((c) => c.localName);
    expect(firstNoteChildren.indexOf("notations")).toBeLessThan(firstNoteChildren.indexOf("lyric"));
    const arpSolve = solveFingering(arpDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(arpSolve.warnings.filter((w) => w.type === "unreachable-span")).toHaveLength(0);
    expect(arpSolve.repairSuggestions).toEqual([]);

    // B. reassign-hand Path A (same-beat note on target hand) & Path B (<backup> when target hand rests)
    const dualXml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <!-- Beat 1: RH has C5 (Path A) -->
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>
      <!-- Beat 2: RH rests (Path B) -->
      <note><rest/><duration>1</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>2</duration></backup>
      <!-- Beat 1: LH C3+G3+E4 -->
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
      <note><chord/><pitch><step>G</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
      <note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
      <!-- Beat 2: LH D3+A3+F4 -->
      <note><pitch><step>D</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
      <note><chord/><pitch><step>A</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
      <note><chord/><pitch><step>F</step><octave>4</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>2</duration></backup>
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>2</duration><voice>2</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>`;

    const dualDoc = parseMusicXml(dualXml, { DOMParser });
    const dualSugs = analyzeScoreRepairSuggestions(dualDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(dualSugs).toHaveLength(2);
    const beat1Redist = dualSugs[0].options[0];
    expect(beat1Redist.strategy).toBe("hand-redistribution");
    const afterBeat1Xml = applyScoreRepairToXml(dualXml, dualDoc, beat1Redist, {
      DOMParser,
      XMLSerializer,
    });
    const afterBeat1Doc = parseMusicXml(afterBeat1Xml, { DOMParser });
    // Beat 1 now has LH [C3, G3] and RH [E4, C5]
    const rhBeat1 = afterBeat1Doc.onsetSlices.find(
      (s) => s.hand === "RH" && s.onsetTick === 0
    )!;
    const lhBeat1 = afterBeat1Doc.onsetSlices.find(
      (s) => s.hand === "LH" && s.onsetTick === 0
    )!;
    expect(rhBeat1.notes.map((n) => n.midi)).toEqual([64, 72]); // RH
    expect(lhBeat1.notes.map((n) => n.midi)).toEqual([48, 55]); // LH

    // Apply Path B on Beat 2 (RH was resting!)
    const beat2Sugs = analyzeScoreRepairSuggestions(
      afterBeat1Doc.onsetSlices,
      DEFAULT_HAND_SPAN_PROFILE
    );
    expect(beat2Sugs).toHaveLength(1);
    const beat2Redist = beat2Sugs[0].options[0];
    expect(beat2Redist.strategy).toBe("hand-redistribution");
    const afterBeat2Xml = applyScoreRepairToXml(afterBeat1Xml, afterBeat1Doc, beat2Redist, {
      DOMParser,
      XMLSerializer,
    });
    expect(afterBeat2Xml).not.toContain('xmlns=""');
    const afterBeat2Doc = parseMusicXml(afterBeat2Xml, { DOMParser });
    // Beat 2 moved F4 (65) to RH cleanly without >=70% reversal; Measure 2 still starts at tick 2!
    const rhBeat2 = afterBeat2Doc.onsetSlices.find(
      (s) => s.hand === "RH" && s.onsetTick === 1
    )!;
    const lhBeat2 = afterBeat2Doc.onsetSlices.find(
      (s) => s.hand === "LH" && s.onsetTick === 1
    )!;
    expect(rhBeat2.notes.map((n) => n.midi)).toEqual([65]);
    expect(lhBeat2.notes.map((n) => n.midi)).toEqual([50, 57]);
    expect(afterBeat2Doc.measureTimelines[1].startTick).toBe(2);
    const finalDualSolve = solveFingering(afterBeat2Doc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(finalDualSolve.repairSuggestions).toEqual([]);

    // C. clip-duration across a multi-measure tie chain
    const tieClipXml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><clef><sign>F</sign><line>4</line></clef></attributes>
      <note>
        <pitch><step>E</step><octave>2</octave></pitch><duration>4</duration><tie type="start"/><voice>2</voice>
        <notations><tied type="start"/></notations>
      </note>
      <backup><duration>4</duration></backup>
      <note><rest/><duration>2</duration><voice>1</voice></note>
      <note><pitch><step>A</step><alter>-1</alter><octave>3</octave></pitch><duration>2</duration><voice>1</voice></note>
    </measure>
    <measure number="2">
      <note>
        <pitch><step>E</step><octave>2</octave></pitch><duration>4</duration><tie type="stop"/><voice>2</voice>
        <notations><tied type="stop"/></notations>
      </note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>B</step><octave>2</octave></pitch><duration>4</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>`;

    const tieDoc = parseMusicXml(tieClipXml, { DOMParser });
    const tieSug = analyzeScoreRepairSuggestions(tieDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(tieSug).toHaveLength(1);
    expect(tieSug[0].issueKind).toBe("held-over-octave");

    const clippedXml = applyScoreRepairToXml(tieClipXml, tieDoc, tieSug[0].options[0], {
      DOMParser,
      XMLSerializer,
    });
    expect(clippedXml).not.toContain('xmlns=""');
    const clippedDoc = parseMusicXml(clippedXml, { DOMParser });
    // E2 clipped to durationTick=2, measure 1 & 2 timelines stay exact, orphan TieContinuation in m2 removed/rested
    expect(clippedDoc.measureTimelines[0].endTick).toBe(4);
    expect(clippedDoc.measureTimelines[1].startTick).toBe(4);
    expect(clippedDoc.measureTimelines[1].endTick).toBe(8);
    expect(clippedDoc.noteEvents.some((n) => n.isTieStop)).toBe(false);
    const clippedSolve = solveFingering(clippedDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(clippedSolve.warnings.filter((w) => w.type === "unreachable-span")).toHaveLength(0);
    expect(clippedSolve.repairSuggestions).toEqual([]);
  });

  it("supports store applyScoreRepair + undo / redo and UI ScoreRepairPanel workflow", async () => {
    const { DOMParser, XMLSerializer } = createJsdomDom();
    const m69Xml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>4</divisions><clef><sign>F</sign><line>4</line></clef></attributes>
      <note><pitch><step>E</step><octave>2</octave></pitch><duration>4</duration><voice>1</voice></note>
      <note><chord/><pitch><step>E</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice></note>
      <note><chord/><pitch><step>A</step><alter>-1</alter><octave>3</octave></pitch><duration>4</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>`;

    // 1. Store applyScoreRepair + Undo / Redo roundtrip
    const doc0 = parseMusicXml(m69Xml, { DOMParser });
    const solve0 = solveFingering(doc0.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(solve0.repairSuggestions).toHaveLength(1);

    const store = createStudioStore();
    store.getState().setSolvedScore({
      scoreDoc: doc0,
      rawXmlText: m69Xml,
      fileName: "m69.musicxml",
      exportFormat: "musicxml",
      solveResult: solve0,
      resetHistory: true,
      xmlDeps: { XMLSerializer },
    });

    const opt = solve0.repairSuggestions![0].options[0];
    const xml1 = applyScoreRepairToXml(m69Xml, doc0, opt, { DOMParser, XMLSerializer });
    const doc1 = parseMusicXml(xml1, { DOMParser });
    const solve1 = solveFingering(doc1.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);

    store.getState().applyScoreRepair({
      rawXmlText: xml1,
      scoreDoc: doc1,
      solveResult: solve1,
      repairSummary: solve0.repairSuggestions![0].summary,
      xmlDeps: { XMLSerializer },
    });

    expect(store.getState().solveResult?.repairSuggestions).toEqual([]);
    expect(store.getState().scoreDoc?.noteEvents.map((n) => n.midi)).toEqual([40, 44, 52]);
    expect(store.getState().history.past).toHaveLength(1);

    store.getState().undo({ XMLSerializer });
    expect(store.getState().solveResult?.repairSuggestions).toHaveLength(1);
    expect(store.getState().scoreDoc?.noteEvents.map((n) => n.midi)).toEqual([40, 52, 56]);

    store.getState().redo({ XMLSerializer });
    expect(store.getState().solveResult?.repairSuggestions).toEqual([]);
    expect(store.getState().scoreDoc?.noteEvents.map((n) => n.midi)).toEqual([40, 44, 52]);

    // 2. ScoreRepairPanel component interactions
    const onLocate = vi.fn();
    const onApply = vi.fn();
    const onDismiss = vi.fn();
    const onClose = vi.fn();

    mountedContainer = document.createElement("div");
    document.body.appendChild(mountedContainer);
    mountedRoot = createRoot(mountedContainer);

    const suggestion = solve0.repairSuggestions![0];
    act(() => {
      mountedRoot!.render(
        createElement(ScoreRepairPanel, {
          suggestions: [suggestion],
          onLocateSuggestion: onLocate,
          onApplyOption: onApply,
          onDismissSuggestion: onDismiss,
          onClose,
        })
      );
    });

    const locateBtn = mountedContainer.querySelector(
      `[data-testid="repair-locate-${suggestion.repairId}"]`
    ) as HTMLButtonElement;
    act(() => locateBtn.click());
    expect(onLocate).toHaveBeenCalledWith(suggestion);

    const secondOpt = suggestion.options[1];
    const optBtn = mountedContainer.querySelector(
      `[data-testid="repair-opt-${secondOpt.optionId}"]`
    ) as HTMLButtonElement;
    act(() => optBtn.click());

    const applyBtn = mountedContainer.querySelector(
      `[data-testid="repair-apply-${suggestion.repairId}"]`
    ) as HTMLButtonElement;
    act(() => applyBtn.click());
    expect(onApply).toHaveBeenCalledWith(suggestion, secondOpt);

    const dismissBtn = mountedContainer.querySelector(
      `[data-testid="repair-dismiss-${suggestion.repairId}"]`
    ) as HTMLButtonElement;
    act(() => dismissBtn.click());
    expect(onDismiss).toHaveBeenCalledWith(suggestion.repairId);

    // 3. Full App integration (upload -> badge -> apply repair -> re-solve clears repair -> undo restores)
    const inProcessWorkerFactory = (): WorkerLike => {
      const worker: WorkerLike = {
        onmessage: null,
        onerror: null,
        postMessage(msg: unknown) {
          const req = msg as WorkerRequest;
          queueMicrotask(() => {
            const resp = handleWorkerRequest(req);
            worker.onmessage?.({ data: resp } as MessageEvent<WorkerResponse>);
          });
        },
        terminate() {},
      };
      return worker;
    };

    const fakeRenderer: ScoreRendererHandle = {
      render: vi.fn(async () => ({
        measureCount: 1,
        measureGeometry: [{ measureIndex: 0, top: 0, height: 100 }],
      })),
      highlightMeasure: vi.fn(),
      markAnchoredNotes: vi.fn(),
      markDiffNotes: vi.fn(),
      scrollToMeasure: vi.fn(),
      dispose: vi.fn(),
    };

    await act(async () => {
      mountedRoot!.render(
        createElement(App, {
          solverClientFactory: () => createSolverClient(inProcessWorkerFactory),
          scoreRendererFactory: () => fakeRenderer,
        })
      );
    });

    const fileInput = mountedContainer.querySelector('input[type="file"]') as HTMLInputElement;
    const fakeFile = {
      name: "m69.musicxml",
      text: async () => m69Xml,
      arrayBuffer: async () => new TextEncoder().encode(m69Xml).buffer,
    };
    Object.defineProperty(fileInput, "files", { value: [fakeFile], configurable: true });

    await act(async () => {
      fileInput.dispatchEvent(new Event("change", { bubbles: true }));
      await new Promise((r) => setTimeout(r, 20));
    });

    const toggleBtn = mountedContainer.querySelector(
      '[data-testid="score-repair-toggle-btn"]'
    ) as HTMLButtonElement;
    expect(toggleBtn).not.toBeNull();
    expect(toggleBtn.textContent).toContain("乐谱修复建议 1");

    act(() => toggleBtn.click());
    const appApplyBtn = mountedContainer.querySelector(
      `[data-testid="repair-apply-${suggestion.repairId}"]`
    ) as HTMLButtonElement;
    expect(appApplyBtn).not.toBeNull();

    await act(async () => {
      appApplyBtn.click();
      await new Promise((r) => setTimeout(r, 20));
    });

    // Repair panel & badge disappear after repair resolves all issues
    expect(mountedContainer.querySelector('[data-testid="score-repair-toggle-btn"]')).toBeNull();
    expect(useStudioStore.getState().scoreDoc?.noteEvents.map((n) => n.midi)).toEqual([40, 44, 52]);

    // Undo button restores original over-octave score and brings back the repair badge
    const undoBtn = mountedContainer.querySelector('[data-testid="undo-btn"]') as HTMLButtonElement;
    expect(undoBtn.disabled).toBe(false);
    act(() => undoBtn.click());
    expect(useStudioStore.getState().scoreDoc?.noteEvents.map((n) => n.midi)).toEqual([40, 52, 56]);
    expect(mountedContainer.querySelector('[data-testid="score-repair-toggle-btn"]')).not.toBeNull();
  });

  it("supports one-click batch repair (applyAllScoreRepairsToXml, ScoreRepairPanel button, and single-step Undo in App)", async () => {
    const { DOMParser, XMLSerializer } = createJsdomDom();

    // Score with 2 over-octave chords in the same measure (Beat 1: Path A, Beat 2: Path B)
    const multiXml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>
      <note><rest/><duration>1</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>2</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
      <note><chord/><pitch><step>G</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
      <note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
      <note><pitch><step>D</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
      <note><chord/><pitch><step>A</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
      <note><chord/><pitch><step>F</step><octave>4</octave></pitch><duration>1</duration><voice>2</voice><staff>2</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>2</duration></backup>
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>2</duration><voice>2</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>`;

    // 1. Unit test applyAllScoreRepairsToXml with custom option selection + dismissed item
    const doc0 = parseMusicXml(multiXml, { DOMParser });
    const sugs0 = analyzeScoreRepairSuggestions(doc0.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(sugs0).toHaveLength(2);

    // Select arpeggiate on the 2nd suggestion, keep default on 1st
    const arpOpt1 = sugs0[1].options.find((o) => o.strategy === "arpeggiate")!;
    const batchRes = applyAllScoreRepairsToXml(
      multiXml,
      doc0,
      [
        { suggestion: sugs0[0], option: sugs0[0].options[0] },
        { suggestion: sugs0[1], option: arpOpt1 },
      ],
      DEFAULT_HAND_SPAN_PROFILE,
      undefined,
      sugs0,
      { DOMParser, XMLSerializer }
    );
    expect(batchRes.appliedCount).toBe(2);
    expect(batchRes.scoreDoc.measureTimelines[1].startTick).toBe(2);
    const remainingAfterAll = analyzeScoreRepairSuggestions(
      batchRes.scoreDoc.onsetSlices,
      DEFAULT_HAND_SPAN_PROFILE
    );
    expect(remainingAfterAll).toEqual([]);
    const lhBeat2 = batchRes.scoreDoc.onsetSlices.find(
      (s) => s.hand === "LH" && s.onsetTick === 1
    )!;
    expect(lhBeat2.notes.every((n) => n.isArpeggiated)).toBe(true);

    // Dismissing 1st suggestion skips it during batch repair
    const dismissedSet = new Set([sugs0[0].repairId]);
    const partialRes = applyAllScoreRepairsToXml(
      multiXml,
      doc0,
      [{ suggestion: sugs0[1], option: sugs0[1].options[0] }],
      DEFAULT_HAND_SPAN_PROFILE,
      dismissedSet,
      sugs0,
      { DOMParser, XMLSerializer }
    );
    expect(partialRes.appliedCount).toBe(1);
    const remainingAfterPartial = analyzeScoreRepairSuggestions(
      partialRes.scoreDoc.onsetSlices,
      DEFAULT_HAND_SPAN_PROFILE
    );
    expect(remainingAfterPartial).toHaveLength(1);
    expect(remainingAfterPartial[0].onsetTick).toBe(0);

    // 2. ScoreRepairPanel "一键修复" button calls onApplyAll with active options
    const onApplyAll = vi.fn();
    mountedContainer = document.createElement("div");
    document.body.appendChild(mountedContainer);
    mountedRoot = createRoot(mountedContainer);
    act(() => {
      mountedRoot!.render(
        createElement(ScoreRepairPanel, {
          suggestions: sugs0,
          onLocateSuggestion: vi.fn(),
          onApplyOption: vi.fn(),
          onApplyAll,
          onDismissSuggestion: vi.fn(),
          onClose: vi.fn(),
        })
      );
    });

    const optBtn = mountedContainer.querySelector(
      `[data-testid="repair-opt-${arpOpt1.optionId}"]`
    ) as HTMLButtonElement;
    act(() => optBtn.click());

    const applyAllBtn = mountedContainer.querySelector(
      '[data-testid="score-repair-apply-all-btn"]'
    ) as HTMLButtonElement;
    expect(applyAllBtn).not.toBeNull();
    expect(applyAllBtn.textContent).toBe("一键修复");
    act(() => applyAllBtn.click());
    expect(onApplyAll).toHaveBeenCalledWith([
      { suggestion: sugs0[0], option: sugs0[0].options[0] },
      { suggestion: sugs0[1], option: arpOpt1 },
    ]);

    // 3. Full App integration: upload multiXml -> open panel -> click 一键修复 -> all resolved -> single Undo restores both
    const inProcessWorkerFactory = (): WorkerLike => {
      const worker: WorkerLike = {
        onmessage: null,
        onerror: null,
        postMessage(msg: unknown) {
          const req = msg as WorkerRequest;
          queueMicrotask(() => {
            const resp = handleWorkerRequest(req);
            worker.onmessage?.({ data: resp } as MessageEvent<WorkerResponse>);
          });
        },
        terminate() {},
      };
      return worker;
    };

    const fakeRenderer: ScoreRendererHandle = {
      render: vi.fn(async () => ({
        measureCount: 2,
        measureGeometry: [
          { measureIndex: 0, top: 0, height: 100 },
          { measureIndex: 1, top: 100, height: 100 },
        ],
      })),
      highlightMeasure: vi.fn(),
      markAnchoredNotes: vi.fn(),
      markDiffNotes: vi.fn(),
      scrollToMeasure: vi.fn(),
      dispose: vi.fn(),
    };

    await act(async () => {
      mountedRoot!.render(
        createElement(App, {
          solverClientFactory: () => createSolverClient(inProcessWorkerFactory),
          scoreRendererFactory: () => fakeRenderer,
        })
      );
    });

    const fileInput = mountedContainer.querySelector('input[type="file"]') as HTMLInputElement;
    const fakeFile = {
      name: "multi.musicxml",
      text: async () => multiXml,
      arrayBuffer: async () => new TextEncoder().encode(multiXml).buffer,
    };
    Object.defineProperty(fileInput, "files", { value: [fakeFile], configurable: true });

    await act(async () => {
      fileInput.dispatchEvent(new Event("change", { bubbles: true }));
      await new Promise((r) => setTimeout(r, 20));
    });

    const toggleBtn = mountedContainer.querySelector(
      '[data-testid="score-repair-toggle-btn"]'
    ) as HTMLButtonElement;
    expect(toggleBtn.textContent).toContain("乐谱修复建议 2");

    act(() => toggleBtn.click());
    const appApplyAllBtn = mountedContainer.querySelector(
      '[data-testid="score-repair-apply-all-btn"]'
    ) as HTMLButtonElement;
    expect(appApplyAllBtn).not.toBeNull();

    await act(async () => {
      appApplyAllBtn.click();
      await new Promise((r) => setTimeout(r, 20));
    });

    expect(mountedContainer.querySelector('[data-testid="score-repair-toggle-btn"]')).toBeNull();
    expect(useStudioStore.getState().solveResult?.repairSuggestions).toEqual([]);
    expect(useStudioStore.getState().status).toContain("一键修复 2 处");

    const undoBtn = mountedContainer.querySelector('[data-testid="undo-btn"]') as HTMLButtonElement;
    act(() => undoBtn.click());
    expect(useStudioStore.getState().solveResult?.repairSuggestions).toHaveLength(2);
    expect(mountedContainer.querySelector('[data-testid="score-repair-toggle-btn"]')?.textContent).toContain(
      "乐谱修复建议 2"
    );
  });

  it("clears multiple held-over-octave notes on the same beat/hand (M3 LH D4, A3, D3) and isolates dismissed items", () => {
    const { DOMParser, XMLSerializer } = createJsdomDom();

    const m3MultiHeldXml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1"><attributes><divisions>2</divisions><clef><sign>F</sign><line>4</line></clef></attributes><note><rest/><duration>4</duration><voice>1</voice></note></measure>
    <measure number="2"><note><rest/><duration>4</duration><voice>1</voice></note></measure>
    <measure number="3">
      <note><pitch><step>D</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice></note>
      <note><chord/><pitch><step>A</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice></note>
      <note><chord/><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice></note>
      <backup><duration>4</duration></backup>
      <note><rest/><duration>2</duration><voice>1</voice></note>
      <note><pitch><step>C</step><octave>2</octave></pitch><duration>2</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>`;

    const doc0 = parseMusicXml(m3MultiHeldXml, { DOMParser });
    const sugs0 = analyzeScoreRepairSuggestions(doc0.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(sugs0).toHaveLength(3);
    expect(sugs0.every((s) => s.issueKind === "held-over-octave" && s.heldTarget !== undefined)).toBe(true);

    // Keys must distinguish D4, A3, D3 by pitch + start/end ticks
    const keys = sugs0.map(getScoreRepairSuggestionKey);
    expect(new Set(keys).size).toBe(3);

    // Clipping the first held note must verify as resolved=true with zero regressions
    const v0 = verifyScoreRepairOption(
      m3MultiHeldXml,
      doc0,
      sugs0[0],
      sugs0[0].options[0],
      DEFAULT_HAND_SPAN_PROFILE,
      { DOMParser, XMLSerializer }
    );
    expect(v0).not.toBeNull();
    expect(v0!.resolved).toBe(true);
    expect(v0!.introduced).toEqual([]);

    // One-click safe batch repair must clear all 3 held-over-octave items cleanly
    const batch = applyAllScoreRepairsToXml(
      m3MultiHeldXml,
      doc0,
      sugs0.map((s) => ({ suggestion: s, option: s.options[0] })),
      DEFAULT_HAND_SPAN_PROFILE,
      undefined,
      sugs0,
      { DOMParser, XMLSerializer }
    );
    expect(batch.appliedCount).toBe(3);
    expect(batch.remainingCount).toBe(0);
    expect(batch.scoreDoc.measureTimelines[2].startTick).toBe(8);
    expect(batch.scoreDoc.measureTimelines[2].endTick).toBe(12);
    expect(
      analyzeScoreRepairSuggestions(batch.scoreDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE)
    ).toEqual([]);

    // Dismissing only D4 leaves D4 untouched while still repairing A3 and D3
    const d4Sug = sugs0.find((s) => s.heldTarget?.midi === 62)!;
    const partial = applyAllScoreRepairsToXml(
      m3MultiHeldXml,
      doc0,
      sugs0.filter((s) => s.repairId !== d4Sug.repairId).map((s) => ({ suggestion: s, option: s.options[0] })),
      DEFAULT_HAND_SPAN_PROFILE,
      new Set([d4Sug.repairId]),
      sugs0,
      { DOMParser, XMLSerializer }
    );
    expect(partial.appliedCount).toBe(2);
    const remPartial = analyzeScoreRepairSuggestions(
      partial.scoreDoc.onsetSlices,
      DEFAULT_HAND_SPAN_PROFILE
    );
    expect(remPartial).toHaveLength(1);
    expect(remPartial[0].heldTarget?.midi).toBe(62);
  });

  it("handles unison duplicate held-over-octave notes via multiset counting and guards 2-part reassign-hand no-ops", () => {
    const { DOMParser, XMLSerializer } = createJsdomDom();

    // Two voices on LH both hold identical D4 [0, 4) colliding with C2 at tick 2
    const unisonHeldXml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><clef><sign>F</sign><line>4</line></clef></attributes>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice></note>
      <backup><duration>4</duration></backup>
      <note><rest/><duration>2</duration><voice>3</voice></note>
      <note><pitch><step>C</step><octave>2</octave></pitch><duration>2</duration><voice>3</voice></note>
    </measure>
  </part>
</score-partwise>`;

    const unisonDoc = parseMusicXml(unisonHeldXml, { DOMParser });
    const unisonSugs = analyzeScoreRepairSuggestions(unisonDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(unisonSugs).toHaveLength(2);
    expect(getScoreRepairSuggestionKey(unisonSugs[0])).toBe(getScoreRepairSuggestionKey(unisonSugs[1]));

    const unisonBatch = applyAllScoreRepairsToXml(
      unisonHeldXml,
      unisonDoc,
      unisonSugs.map((s) => ({ suggestion: s, option: s.options[0] })),
      DEFAULT_HAND_SPAN_PROFILE,
      undefined,
      unisonSugs,
      { DOMParser, XMLSerializer }
    );
    expect(unisonBatch.appliedCount).toBe(2);
    expect(unisonBatch.remainingCount).toBe(0);

    // 2-part score where RH has a shorter duration than LH at the same beat -> reassign-hand is a no-op
    const twoPartXml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1"><part-name>RH</part-name></score-part>
    <score-part id="P2"><part-name>LH</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><clef><sign>G</sign><line>2</line></clef></attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice></note>
      <note><rest/><duration>3</duration><voice>1</voice></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes><divisions>2</divisions><clef><sign>F</sign><line>4</line></clef></attributes>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice></note>
      <note><chord/><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice></note>
      <note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice></note>
    </measure>
  </part>
</score-partwise>`;

    const twoPartDoc = parseMusicXml(twoPartXml, { DOMParser });
    const twoPartSugs = analyzeScoreRepairSuggestions(twoPartDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(twoPartSugs).toHaveLength(1);
    const redistOpt = twoPartSugs[0].options.find((o) => o.strategy === "hand-redistribution")!;
    expect(redistOpt).toBeDefined();
    // Must return the exact input string verbatim without mutating or re-serializing
    const afterNoOp = applyScoreRepairToXml(twoPartXml, twoPartDoc, redistOpt, {
      DOMParser,
      XMLSerializer,
    });
    expect(afterNoOp).toBe(twoPartXml);
    expect(
      verifyScoreRepairOption(
        twoPartXml,
        twoPartDoc,
        twoPartSugs[0],
        redistOpt,
        DEFAULT_HAND_SPAN_PROFILE,
        { DOMParser, XMLSerializer }
      )
    ).toBeNull();
  });

  it("supports force-cascade stepped repair when safe repair introduces a new risk, with confirmation dialog, progress, cancel, and single Undo", async () => {
    const { DOMParser, XMLSerializer } = createJsdomDom();

    // Voice 1 spans both staves: clipping RH C6 (dur 4 -> 2) shifts Voice 1's LH share from 5/9 (<70%)
    // to 5/7 (>=70%), flipping C6 to LH and creating a new LH chord-over-octave (C2+C6) at beat 1.
    // Safe mode skips the clip because it introduces 1 new suggestion; force-cascade accepts it and
    // automatically resolves the chained LH chord-over-octave down to 0 remaining issues.
    const cascadeXml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>6</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><rest/><duration>2</duration><voice>2</voice><staff>1</staff></note>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>2</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>2</octave></pitch><duration>4</duration><voice>3</voice><staff>2</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>5</duration><voice>1</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>`;

    const doc0 = parseMusicXml(cascadeXml, { DOMParser });
    const sugs0 = analyzeScoreRepairSuggestions(doc0.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(sugs0).toHaveLength(1);
    expect(sugs0[0].issueKind).toBe("held-over-octave");

    // Safe mode refuses because clipping introduces a chained issue
    const safeRes = applyAllScoreRepairsToXml(
      cascadeXml,
      doc0,
      [{ suggestion: sugs0[0], option: sugs0[0].options[0] }],
      DEFAULT_HAND_SPAN_PROFILE,
      undefined,
      sugs0,
      { DOMParser, XMLSerializer },
      "safe"
    );
    expect(safeRes.appliedCount).toBe(0);
    expect(safeRes.remainingCount).toBe(1);

    // Force-cascade stepped mode resolves the initial issue AND its chained suggestion to 0
    const progressEvents: Array<{ appliedCount: number; remainingCount: number; mode: string }> = [];
    let yields = 0;
    const cascadeRes = await applyAllScoreRepairsStepped({
      rawXmlText: cascadeXml,
      scoreDoc: doc0,
      selections: [{ suggestion: sugs0[0], option: sugs0[0].options[0] }],
      profile: DEFAULT_HAND_SPAN_PROFILE,
      mode: "force-cascade",
      allInitialSuggestions: sugs0,
      deps: { DOMParser, XMLSerializer },
      timeSliceMs: 0,
      yieldToMain: async () => {
        yields++;
      },
      onProgress: (p) => progressEvents.push({ ...p }),
    });
    expect(cascadeRes.cancelled).toBeUndefined();
    expect(cascadeRes.appliedCount).toBe(2);
    expect(cascadeRes.remainingCount).toBe(0);
    expect(yields).toBeGreaterThan(0);
    expect(progressEvents.length).toBeGreaterThanOrEqual(3);
    expect(progressEvents[progressEvents.length - 1]).toEqual({
      mode: "force-cascade",
      appliedCount: 2,
      remainingCount: 0,
    });
    expect(
      analyzeScoreRepairSuggestions(cascadeRes.scoreDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE)
    ).toEqual([]);

    // AbortSignal cancels cleanly without applying edits
    const ac = new AbortController();
    const cancelledRes = await applyAllScoreRepairsStepped({
      rawXmlText: cascadeXml,
      scoreDoc: doc0,
      selections: [{ suggestion: sugs0[0], option: sugs0[0].options[0] }],
      profile: DEFAULT_HAND_SPAN_PROFILE,
      mode: "force-cascade",
      allInitialSuggestions: sugs0,
      deps: { DOMParser, XMLSerializer },
      signal: ac.signal,
      timeSliceMs: 0,
      yieldToMain: async () => {
        ac.abort();
      },
    });
    expect(cancelledRes.cancelled).toBe(true);
    expect(cancelledRes.rawXmlText).toBe(cascadeXml);

    // Panel UI: confirmation dialog + progress string + cancel button
    const onForceCascade = vi.fn();
    const onCancelRepair = vi.fn();
    mountedContainer = document.createElement("div");
    document.body.appendChild(mountedContainer);
    mountedRoot = createRoot(mountedContainer);

    act(() => {
      mountedRoot!.render(
        createElement(ScoreRepairPanel, {
          suggestions: sugs0,
          onLocateSuggestion: vi.fn(),
          onApplyOption: vi.fn(),
          onApplyAll: vi.fn(),
          onForceCascade,
          onCancelRepair,
          onDismissSuggestion: vi.fn(),
          onClose: vi.fn(),
        })
      );
    });

    const forceBtn = mountedContainer.querySelector(
      '[data-testid="score-repair-force-cascade-btn"]'
    ) as HTMLButtonElement;
    expect(forceBtn).not.toBeNull();
    expect(forceBtn.textContent).toBe("强制连锁修复");

    // Clicking opens confirmation dialog without firing callback yet
    act(() => forceBtn.click());
    expect(onForceCascade).not.toHaveBeenCalled();
    const confirmBox = mountedContainer.querySelector('[data-testid="score-repair-force-confirm"]');
    expect(confirmBox).not.toBeNull();
    expect(confirmBox!.textContent).toContain("延音");
    expect(confirmBox!.textContent).toContain("指法");

    // Confirming invokes onForceCascade with active items
    const confirmBtn = mountedContainer.querySelector(
      '[data-testid="score-repair-force-confirm-btn"]'
    ) as HTMLButtonElement;
    act(() => confirmBtn.click());
    expect(onForceCascade).toHaveBeenCalledTimes(1);

    // Rendering applying progress displays "已应用 X 项，剩余约 Y 项" and cancel button
    act(() => {
      mountedRoot!.render(
        createElement(ScoreRepairPanel, {
          suggestions: sugs0,
          isApplying: true,
          repairProgress: { mode: "force-cascade", appliedCount: 1, remainingCount: 2 },
          onLocateSuggestion: vi.fn(),
          onApplyOption: vi.fn(),
          onApplyAll: vi.fn(),
          onForceCascade,
          onCancelRepair,
          onDismissSuggestion: vi.fn(),
          onClose: vi.fn(),
        })
      );
    });
    const progressEl = mountedContainer.querySelector('[data-testid="score-repair-progress"]');
    expect(progressEl?.textContent).toContain("已应用 1 项，剩余约 2 项");
    const cancelBtn = mountedContainer.querySelector(
      '[data-testid="score-repair-cancel-btn"]'
    ) as HTMLButtonElement;
    act(() => cancelBtn.click());
    expect(onCancelRepair).toHaveBeenCalledTimes(1);

    // Full App integration: force-cascade resolves cascadeXml and supports single-step Undo
    const inProcessWorkerFactory = (): WorkerLike => {
      const worker: WorkerLike = {
        onmessage: null,
        onerror: null,
        postMessage(msg: unknown) {
          const req = msg as WorkerRequest;
          queueMicrotask(() => {
            const resp = handleWorkerRequest(req);
            worker.onmessage?.({ data: resp } as MessageEvent<WorkerResponse>);
          });
        },
        terminate() {},
      };
      return worker;
    };

    const fakeRenderer: ScoreRendererHandle = {
      render: vi.fn(async () => ({
        measureCount: 2,
        measureGeometry: [
          { measureIndex: 0, top: 0, height: 100 },
          { measureIndex: 1, top: 100, height: 100 },
        ],
      })),
      highlightMeasure: vi.fn(),
      markAnchoredNotes: vi.fn(),
      markDiffNotes: vi.fn(),
      scrollToMeasure: vi.fn(),
      dispose: vi.fn(),
    };

    await act(async () => {
      mountedRoot!.render(
        createElement(App, {
          solverClientFactory: () => createSolverClient(inProcessWorkerFactory),
          scoreRendererFactory: () => fakeRenderer,
        })
      );
    });

    const fileInput = mountedContainer.querySelector('input[type="file"]') as HTMLInputElement;
    const fakeFile = {
      name: "cascade.musicxml",
      text: async () => cascadeXml,
      arrayBuffer: async () => new TextEncoder().encode(cascadeXml).buffer,
    };
    Object.defineProperty(fileInput, "files", { value: [fakeFile], configurable: true });

    await act(async () => {
      fileInput.dispatchEvent(new Event("change", { bubbles: true }));
      await new Promise((r) => setTimeout(r, 30));
    });

    const toggleBtn = mountedContainer.querySelector(
      '[data-testid="score-repair-toggle-btn"]'
    ) as HTMLButtonElement;
    expect(toggleBtn.textContent).toContain("乐谱修复建议 1");

    act(() => toggleBtn.click());
    const appForceBtn = mountedContainer.querySelector(
      '[data-testid="score-repair-force-cascade-btn"]'
    ) as HTMLButtonElement;
    act(() => appForceBtn.click());
    const appConfirmBtn = mountedContainer.querySelector(
      '[data-testid="score-repair-force-confirm-btn"]'
    ) as HTMLButtonElement;

    await act(async () => {
      appConfirmBtn.click();
      await new Promise((r) => setTimeout(r, 80));
    });

    expect(mountedContainer.querySelector('[data-testid="score-repair-toggle-btn"]')).toBeNull();
    expect(useStudioStore.getState().solveResult?.repairSuggestions).toEqual([]);
    expect(useStudioStore.getState().status).toContain("强制连锁修复 2 处");
    expect(useStudioStore.getState().history.past).toHaveLength(1);

    // Single Undo restores original score and repair suggestion
    const appUndoBtn = mountedContainer.querySelector('[data-testid="undo-btn"]') as HTMLButtonElement;
    act(() => appUndoBtn.click());
    expect(useStudioStore.getState().solveResult?.repairSuggestions).toHaveLength(1);
    expect(mountedContainer.querySelector('[data-testid="score-repair-toggle-btn"]')?.textContent).toContain(
      "乐谱修复建议 1"
    );
  });

  it("isolates grace vs main chord keys at the same onsetTick and reuses per-staff safe voices across measures", () => {
    const { DOMParser, XMLSerializer } = createJsdomDom();

    // 1. Grace chord + main chord at the exact same onsetTick (0) on LH
    const graceAndMainXml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><clef><sign>F</sign><line>4</line></clef></attributes>
      <note><grace/><pitch><step>C</step><octave>3</octave></pitch><voice>1</voice></note>
      <note><grace/><chord/><pitch><step>E</step><octave>4</octave></pitch><voice>1</voice></note>
      <note><pitch><step>D</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice></note>
      <note><chord/><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>`;

    const graceDoc = parseMusicXml(graceAndMainXml, { DOMParser });
    const graceSugs = analyzeScoreRepairSuggestions(graceDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(graceSugs).toHaveLength(2);
    expect(new Set(graceSugs.map(getScoreRepairSuggestionKey)).size).toBe(2);

    const graceBatch = applyAllScoreRepairsToXml(
      graceAndMainXml,
      graceDoc,
      graceSugs.map((s) => ({ suggestion: s, option: s.options[0] })),
      DEFAULT_HAND_SPAN_PROFILE,
      undefined,
      graceSugs,
      { DOMParser, XMLSerializer }
    );
    expect(graceBatch.appliedCount).toBe(2);
    expect(graceBatch.remainingCount).toBe(0);

    // 2. Single-part grand staff clipping chord-held notes on both RH & LH across 2 measures
    const crossStaffReuseXml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <note><chord/><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><rest/><duration>2</duration><voice>11</voice><staff>1</staff></note>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>11</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><staff>2</staff></note>
      <note><chord/><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><staff>2</staff></note>
      <backup><duration>4</duration></backup>
      <note><rest/><duration>2</duration><voice>12</voice><staff>2</staff></note>
      <note><pitch><step>C</step><octave>2</octave></pitch><duration>2</duration><voice>12</voice><staff>2</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <note><chord/><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><rest/><duration>2</duration><voice>11</voice><staff>1</staff></note>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>11</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><staff>2</staff></note>
      <note><chord/><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><staff>2</staff></note>
      <backup><duration>4</duration></backup>
      <note><rest/><duration>2</duration><voice>12</voice><staff>2</staff></note>
      <note><pitch><step>C</step><octave>2</octave></pitch><duration>2</duration><voice>12</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>`;

    const csDoc = parseMusicXml(crossStaffReuseXml, { DOMParser });
    const csSugs = analyzeScoreRepairSuggestions(csDoc.onsetSlices, DEFAULT_HAND_SPAN_PROFILE);
    expect(csSugs).toHaveLength(4);
    const csBatch = applyAllScoreRepairsToXml(
      crossStaffReuseXml,
      csDoc,
      csSugs.map((s) => ({ suggestion: s, option: s.options[0] })),
      DEFAULT_HAND_SPAN_PROFILE,
      undefined,
      csSugs,
      { DOMParser, XMLSerializer }
    );
    expect(csBatch.appliedCount).toBe(4);
    expect(csBatch.remainingCount).toBe(0);

    // Every voice in the repaired grand-staff score must stay strictly on a single staff (zero cross-staff leakage)
    const stavesByVoice = new Map<string, Set<number>>();
    for (const ev of csBatch.scoreDoc.noteEvents) {
      if (!stavesByVoice.has(ev.voice)) stavesByVoice.set(ev.voice, new Set());
      stavesByVoice.get(ev.voice)!.add(ev.staff);
    }
    for (const staves of stavesByVoice.values()) {
      expect(staves.size).toBe(1);
    }
  });
});
