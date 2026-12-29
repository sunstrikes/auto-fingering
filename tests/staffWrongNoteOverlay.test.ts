// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import type { NoteEvent } from "../src/domain/types";
import {
  chooseGhostStaffIndex,
  computeStaffLinePosition,
  layoutGhostWrongNotes,
  renderGhostWrongNotesIntoGroup,
  spellMidiInKey,
  type StaffRenderMetrics,
} from "../src/components/staffWrongNoteOverlay";

function makeNote(
  overrides: Partial<NoteEvent> & { noteUid: string; midi: number; hand: "RH" | "LH" },
): NoteEvent {
  return {
    measureIndex: 0,
    onsetTick: 0,
    durationTick: 4,
    onsetSec: 0,
    durationSec: 0.5,
    voice: "1",
    staff: overrides.hand === "RH" ? 1 : 2,
    isGrace: false,
    isTieStop: false,
    isTieStart: false,
    ...overrides,
  };
}

const GRAND_STAVES: StaffRenderMetrics[] = [
  {
    staffIndex: 0,
    yTopLine: 100,
    lineSpacing: 10,
    clefType: "G",
    clefLine: 2,
    clefOctaveOffset: 0,
    keyFifths: 0,
  },
  {
    staffIndex: 1,
    yTopLine: 220,
    lineSpacing: 10,
    clefType: "F",
    clefLine: 4,
    clefOctaveOffset: 0,
    keyFifths: 0,
  },
];

describe("staffWrongNoteOverlay music theory & layout", () => {
  it("spells pitches according to active key signature fifths and displays ♯ / ♭ / ♮ only when needed", () => {
    // C major (0)
    expect(spellMidiInKey(65, 0)).toMatchObject({ stepName: "F", octave: 4, accidental: null, pitchLabel: "F4" });
    expect(spellMidiInKey(66, 0)).toMatchObject({ stepName: "F", octave: 4, accidental: "♯", pitchLabel: "F♯4" });

    // G major (+1: F# is in key)
    expect(spellMidiInKey(66, 1)).toMatchObject({ stepName: "F", octave: 4, accidental: null, pitchLabel: "F♯4" });
    expect(spellMidiInKey(65, 1)).toMatchObject({ stepName: "F", octave: 4, accidental: "♮", pitchLabel: "F4" });
    expect(spellMidiInKey(61, 1)).toMatchObject({ stepName: "C", octave: 4, accidental: "♯", pitchLabel: "C♯4" });

    // Bb major (-2: Bb and Eb in key)
    expect(spellMidiInKey(58, -2)).toMatchObject({ stepName: "B", octave: 3, accidental: null, pitchLabel: "B♭3" });
    expect(spellMidiInKey(59, -2)).toMatchObject({ stepName: "B", octave: 3, accidental: "♮", pitchLabel: "B3" });
    expect(spellMidiInKey(56, -2)).toMatchObject({ stepName: "A", octave: 3, accidental: "♭", pitchLabel: "A♭3" });

    // Gb major (-6: Cb4 is MIDI 59 with octave wrap)
    expect(spellMidiInKey(59, -6)).toMatchObject({ stepName: "C", octave: 4, alter: -1, accidental: null, pitchLabel: "C♭4" });
  });

  it("computes accurate VexFlow staff line positions for treble, bass, C clef, and octave shifts", () => {
    // Treble clef: F5 = top line (0), E4 = bottom line (4), C4 = 1st ledger below (5), A5 = 1st ledger above (-1)
    expect(computeStaffLinePosition(spellMidiInKey(77, 0).diatonicIndex, "G")).toBe(0);
    expect(computeStaffLinePosition(spellMidiInKey(64, 0).diatonicIndex, "G")).toBe(4);
    expect(computeStaffLinePosition(spellMidiInKey(60, 0).diatonicIndex, "G")).toBe(5);
    expect(computeStaffLinePosition(spellMidiInKey(81, 0).diatonicIndex, "G")).toBe(-1);

    // Bass clef: A3 = top line (0), G2 = bottom line (4), C4 = 1st ledger above (-1), E2 = 1st ledger below (5)
    expect(computeStaffLinePosition(spellMidiInKey(57, 0).diatonicIndex, "F")).toBe(0);
    expect(computeStaffLinePosition(spellMidiInKey(43, 0).diatonicIndex, "F")).toBe(4);
    expect(computeStaffLinePosition(spellMidiInKey(60, 0).diatonicIndex, "F")).toBe(-1);
    expect(computeStaffLinePosition(spellMidiInKey(40, 0).diatonicIndex, "F")).toBe(5);

    // Alto C clef (C4 on middle line 2)
    expect(computeStaffLinePosition(spellMidiInKey(60, 0).diatonicIndex, "C", 3)).toBe(2);

    // Treble 8va shifts pitch display down one octave on the staff (F6 sits on top line 0)
    expect(computeStaffLinePosition(spellMidiInKey(89, 0).diatonicIndex, "G", 2, 1)).toBe(0);
  });

  it("assigns wrong notes to single-hand staff, nearest expected note within ±7 semitones, or C4 split", () => {
    const expected = [
      makeNote({ noteUid: "rh", midi: 60, hand: "RH", staff: 1 }), // C4 on RH
      makeNote({ noteUid: "lh", midi: 48, hand: "LH", staff: 2 }), // C3 on LH
    ];

    expect(chooseGhostStaffIndex(58, "rh-only", expected, 2)).toBe(0);
    expect(chooseGhostStaffIndex(72, "lh-only", expected, 2)).toBe(1);
    expect(chooseGhostStaffIndex(48, "both", expected, 1)).toBe(0);

    // B3 (59) is 1 semitone from RH C4 (60) -> stays on RH staff (0) even though < C4
    expect(chooseGhostStaffIndex(59, "both", expected, 2)).toBe(0);
    // D3 (50) is 2 semitones from LH C3 (48) -> stays on LH staff (1)
    expect(chooseGhostStaffIndex(50, "both", expected, 2)).toBe(1);
    // C2 (36) is > 7 semitones from any expected note -> splits at C4 -> LH staff (1)
    expect(chooseGhostStaffIndex(36, "both", expected, 2)).toBe(1);
    // C6 (84) is > 7 semitones from any expected note -> splits at C4 -> RH staff (0)
    expect(chooseGhostStaffIndex(84, "both", expected, 2)).toBe(0);
  });

  it("generates ledger lines, clamps extreme pitches beyond 4 ledger lines with labels, and offsets 2nd collisions", () => {
    const expected = [makeNote({ noteUid: "rh", midi: 64, hand: "RH", staff: 1 })];
    const layouts = layoutGhostWrongNotes(
      [
        { midi: 60, fading: false }, // C4: 1 ledger line below treble (line 5)
        { midi: 62, fading: false }, // D4: space below bottom line (line 4.5) -> 2nd above C4 -> offset dx > 0
        { midi: 108, fading: true }, // C8: way above 4 ledger lines -> clamped at -4.5 with 4 ledger lines & label
      ],
      "rh-only",
      expected,
      GRAND_STAVES,
    );

    const c4 = layouts.find((l) => l.midi === 60)!;
    const d4 = layouts.find((l) => l.midi === 62)!;
    const c8 = layouts.find((l) => l.midi === 108)!;

    expect(c4.clamped).toBe(false);
    expect(c4.ledgerLineYs).toEqual([150]); // 100 + 5*10
    expect(d4.clamped).toBe(false);
    expect(d4.ledgerLineYs).toEqual([]);
    // Adjacent 2nd interval gets horizontal separation so noteheads do not overlap
    expect(Math.abs(c4.dx - d4.dx)).toBeGreaterThan(5);

    expect(c8.clamped).toBe(true);
    expect(c8.fading).toBe(true);
    expect(c8.renderLinePos).toBe(-4.5);
    expect(c8.ledgerLineYs).toEqual([90, 80, 70, 60]);
    expect(c8.pitchLabel).toBe("C8");
  });

  it("renders SVG ghost noteheads, ledger lines, accidentals, and clamped pitch labels into a measure group", () => {
    const svgNs = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNs, "svg");
    const measureGroup = document.createElementNS(svgNs, "g");
    svg.appendChild(measureGroup);

    const layouts = layoutGhostWrongNotes(
      [
        { midi: 61, fading: false }, // C#4: ledger line + ♯ accidental
        { midi: 108, fading: true }, // C8: clamped + fading + label
      ],
      "rh-only",
      [],
      GRAND_STAVES,
    );

    const layer = renderGhostWrongNotesIntoGroup(document, measureGroup, 120, 10, layouts);
    expect(layer).not.toBeNull();
    expect(layer?.getAttribute("data-studio-wrong-notes")).toBe("true");

    const cSharp = measureGroup.querySelector('[data-wrong-midi="61"]');
    expect(cSharp).not.toBeNull();
    expect(cSharp?.querySelector("ellipse.studio-wrong-notehead")).not.toBeNull();
    expect(cSharp?.querySelectorAll("line.studio-wrong-ledger")).toHaveLength(1);
    expect(cSharp?.querySelector("text.studio-wrong-accidental")?.textContent).toBe("♯");
    expect(cSharp?.querySelector("text.studio-wrong-label")).toBeNull();

    const cHigh = measureGroup.querySelector('[data-wrong-midi="108"]');
    expect(cHigh?.getAttribute("data-wrong-fading")).toBe("true");
    expect(cHigh?.getAttribute("data-wrong-clamped")).toBe("true");
    expect(cHigh?.querySelectorAll("line.studio-wrong-ledger")).toHaveLength(4);
    expect(cHigh?.querySelector("text.studio-wrong-label")?.textContent).toBe("C8");
  });
});
