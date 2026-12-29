import type { NoteEvent, PracticeMode } from "../domain/types";

export type StaffClefType = "G" | "F" | "C";
export type GhostAccidental = "♯" | "♭" | "♮" | null;

export interface StaffRenderMetrics {
  staffIndex: number;
  yTopLine: number;
  lineSpacing: number;
  clefType: StaffClefType;
  /** 1-indexed from the bottom staff line (G=2, F=4, C=3). */
  clefLine: number;
  /** Clef octave shift (+1 for 8va, -1 for 8vb, 0 normal). */
  clefOctaveOffset: number;
  /** Signed circle-of-fifths key signature (-7..+7). */
  keyFifths: number;
  /** Line positions (0 = top line .. 4 = bottom line) of existing expected notes on this staff at this step. */
  expectedLinePositions?: number[];
}

export interface SpelledPitch {
  step: number; // 0=C .. 6=B
  stepName: string;
  octave: number;
  alter: -1 | 0 | 1;
  diatonicIndex: number;
  accidental: GhostAccidental;
  pitchLabel: string;
}

export interface GhostWrongNoteInput {
  midi: number;
  fading: boolean;
}

export interface GhostWrongNoteLayout {
  midi: number;
  staffIndex: number;
  fading: boolean;
  pitchLabel: string;
  accidental: GhostAccidental;
  linePosition: number;
  renderLinePos: number;
  clamped: boolean;
  y: number;
  dx: number;
  accidentalOffsetX: number;
  ledgerLineYs: number[];
}

const STEP_NAMES = ["C", "D", "E", "F", "G", "A", "B"] as const;
const STEP_NATURAL_PC = [0, 2, 4, 5, 7, 9, 11] as const;
const SHARP_ORDER = [3, 0, 4, 1, 5, 2, 6] as const; // F C G D A E B
const FLAT_ORDER = [6, 2, 5, 1, 4, 0, 3] as const; // B E A D G C F

// Chromatic fallback for black-key pitch classes (1, 3, 6, 8, 10)
const SHARP_STEP_FOR_PC: Record<number, number> = { 1: 0, 3: 1, 6: 3, 8: 4, 10: 5 };
const FLAT_STEP_FOR_PC: Record<number, number> = { 1: 1, 3: 2, 6: 4, 8: 5, 10: 6 };

const MAX_LEDGER_LINES = 4;
const MIN_CLAMPED_LINE_POS = -(MAX_LEDGER_LINES + 0.5); // -4.5 (space above 4th ledger line)
const MAX_CLAMPED_LINE_POS = 4 + MAX_LEDGER_LINES + 0.5; // 8.5 (space below 4th ledger line)

function clampFifths(fifths: number): number {
  if (!Number.isFinite(fifths)) return 0;
  return Math.max(-7, Math.min(7, Math.round(fifths)));
}

function keyAlterMap(fifths: number): Array<-1 | 0 | 1> {
  const clamped = clampFifths(fifths);
  const alters: Array<-1 | 0 | 1> = [0, 0, 0, 0, 0, 0, 0];
  if (clamped > 0) {
    for (let i = 0; i < clamped; i++) alters[SHARP_ORDER[i]] = 1;
  } else if (clamped < 0) {
    for (let i = 0; i < -clamped; i++) alters[FLAT_ORDER[i]] = -1;
  }
  return alters;
}

function formatPitchLabel(stepName: string, alter: -1 | 0 | 1, octave: number): string {
  const acc = alter === 1 ? "♯" : alter === -1 ? "♭" : "";
  return `${stepName}${acc}${octave}`;
}

/**
 * Spells a MIDI pitch in the given key signature (`fifths` in -7..+7) and determines
 * whether a cautionary/chromatic accidental symbol (`♯`, `♭`, `♮`) must be displayed.
 */
export function spellMidiInKey(midi: number, fifths = 0): SpelledPitch {
  const pc = ((midi % 12) + 12) % 12;
  const alters = keyAlterMap(fifths);

  // 1. Prefer a diatonic tone belonging to the active key signature (needs no accidental).
  for (let step = 0; step < 7; step++) {
    const alter = alters[step];
    const stepPc = (STEP_NATURAL_PC[step] + alter + 12) % 12;
    if (stepPc === pc) {
      const octave = Math.round((midi - STEP_NATURAL_PC[step] - alter) / 12) - 1;
      const stepName = STEP_NAMES[step];
      return {
        step,
        stepName,
        octave,
        alter,
        diatonicIndex: octave * 7 + step,
        accidental: null,
        pitchLabel: formatPitchLabel(stepName, alter, octave),
      };
    }
  }

  // 2. White-key chromatic tone (a natural pitch whose letter is altered by the key signature).
  const naturalStep = STEP_NATURAL_PC.indexOf(pc as (typeof STEP_NATURAL_PC)[number]);
  if (naturalStep !== -1) {
    const octave = Math.floor(midi / 12) - 1;
    const stepName = STEP_NAMES[naturalStep];
    return {
      step: naturalStep,
      stepName,
      octave,
      alter: 0,
      diatonicIndex: octave * 7 + naturalStep,
      accidental: alters[naturalStep] !== 0 ? "♮" : null,
      pitchLabel: formatPitchLabel(stepName, 0, octave),
    };
  }

  // 3. Black-key chromatic tone: follow flat-key vs sharp-key spelling preference.
  const useFlats = clampFifths(fifths) < 0;
  const step = useFlats ? FLAT_STEP_FOR_PC[pc] : SHARP_STEP_FOR_PC[pc];
  const alter: -1 | 1 = useFlats ? -1 : 1;
  const octave = Math.round((midi - STEP_NATURAL_PC[step] - alter) / 12) - 1;
  const stepName = STEP_NAMES[step];
  return {
    step,
    stepName,
    octave,
    alter,
    diatonicIndex: octave * 7 + step,
    accidental: useFlats ? "♭" : "♯",
    pitchLabel: formatPitchLabel(stepName, alter, octave),
  };
}

/**
 * Returns the diatonic index (`octave * 7 + step`, where C4 = 28) sitting on the top staff line (line 0).
 */
export function topLineDiatonicForClef(
  clefType: StaffClefType,
  clefLine?: number,
  clefOctaveOffset = 0,
): number {
  let anchorDiatonic: number;
  let defaultLineFromBottom: number;
  if (clefType === "F") {
    // F3 = 3*7 + 3 = 24, normally on line 4 from bottom -> top line (line 5) = A3 (26)
    anchorDiatonic = 24;
    defaultLineFromBottom = 4;
  } else if (clefType === "C") {
    // C4 = 4*7 + 0 = 28, normally on line 3 from bottom -> top line (line 5) = G4 (32)
    anchorDiatonic = 28;
    defaultLineFromBottom = 3;
  } else {
    // G4 = 4*7 + 4 = 32, normally on line 2 from bottom -> top line (line 5) = F5 (38)
    anchorDiatonic = 32;
    defaultLineFromBottom = 2;
  }
  const lineFromBottom =
    typeof clefLine === "number" && Number.isFinite(clefLine) && clefLine >= 1 && clefLine <= 5
      ? clefLine
      : defaultLineFromBottom;
  // Each staff line above the clef anchor adds 2 diatonic steps.
  const linesAboveAnchor = 5 - lineFromBottom;
  return anchorDiatonic + linesAboveAnchor * 2 + clefOctaveOffset * 7;
}

/**
 * Computes the VexFlow-style staff line position (`0` = top line, `4` = bottom line,
 * `0.5` = 1 diatonic step downward) for a diatonic pitch index.
 */
export function computeStaffLinePosition(
  diatonicIndex: number,
  clefType: StaffClefType,
  clefLine?: number,
  clefOctaveOffset = 0,
): number {
  const topLineDiatonic = topLineDiatonicForClef(clefType, clefLine, clefOctaveOffset);
  return (topLineDiatonic - diatonicIndex) / 2;
}

/**
 * Chooses which staff (`0` = upper, `1` = lower) a wrong pitch belongs to:
 * - Single-staff score -> `0`.
 * - Single-hand practice mode -> active hand's staff (`rh-only` -> 0, `lh-only` -> 1).
 * - Both-hands mode -> nearest expected note's staff if within ±7 semitones; otherwise split at Middle C (60).
 */
export function chooseGhostStaffIndex(
  midi: number,
  practiceMode: PracticeMode,
  expectedNotes: readonly NoteEvent[],
  availableStaffCount: number,
): number {
  if (availableStaffCount <= 1) return 0;
  if (practiceMode === "rh-only") return 0;
  if (practiceMode === "lh-only") return 1;

  let nearest: NoteEvent | null = null;
  let minDistance = Number.POSITIVE_INFINITY;
  for (const note of expectedNotes) {
    const dist = Math.abs(note.midi - midi);
    if (dist < minDistance) {
      minDistance = dist;
      nearest = note;
    }
  }
  if (nearest && minDistance <= 7) {
    if (nearest.staff === 2) return Math.min(1, availableStaffCount - 1);
    if (nearest.staff === 1) return 0;
    return nearest.hand === "LH" ? Math.min(1, availableStaffCount - 1) : 0;
  }

  return midi >= 60 ? 0 : 1;
}

/**
 * Computes full visual layout (staff assignment, spelling, accidental, clamped Y, ledger lines,
 * and 2nd-interval / target-note horizontal offsets) for all active/fading wrong pitches.
 */
export function layoutGhostWrongNotes(
  inputs: readonly GhostWrongNoteInput[],
  practiceMode: PracticeMode,
  expectedNotes: readonly NoteEvent[],
  staves: readonly StaffRenderMetrics[],
): GhostWrongNoteLayout[] {
  if (inputs.length === 0 || staves.length === 0) return [];

  const staffByIndex = new Map<number, StaffRenderMetrics>();
  for (const staff of staves) staffByIndex.set(staff.staffIndex, staff);

  // Deduplicate by MIDI (held overrides fading).
  const byMidi = new Map<number, GhostWrongNoteInput>();
  for (const item of inputs) {
    const existing = byMidi.get(item.midi);
    if (!existing || (existing.fading && !item.fading)) {
      byMidi.set(item.midi, item);
    }
  }

  const rawByStaff = new Map<number, GhostWrongNoteLayout[]>();

  for (const item of byMidi.values()) {
    const chosenIdx = chooseGhostStaffIndex(item.midi, practiceMode, expectedNotes, staves.length);
    const staff = staffByIndex.get(chosenIdx) ?? staves[0];
    const spelled = spellMidiInKey(item.midi, staff.keyFifths);
    const linePosition = computeStaffLinePosition(
      spelled.diatonicIndex,
      staff.clefType,
      staff.clefLine,
      staff.clefOctaveOffset,
    );

    const clampedAbove = linePosition < MIN_CLAMPED_LINE_POS;
    const clampedBelow = linePosition > MAX_CLAMPED_LINE_POS;
    const clamped = clampedAbove || clampedBelow;
    const renderLinePos = clampedAbove
      ? MIN_CLAMPED_LINE_POS
      : clampedBelow
        ? MAX_CLAMPED_LINE_POS
        : linePosition;

    const ledgerLineYs: number[] = [];
    if (renderLinePos <= -1) {
      const highestLine = Math.max(-MAX_LEDGER_LINES, Math.ceil(renderLinePos));
      for (let line = -1; line >= highestLine; line--) {
        ledgerLineYs.push(staff.yTopLine + line * staff.lineSpacing);
      }
    } else if (renderLinePos >= 5) {
      const lowestLine = Math.min(4 + MAX_LEDGER_LINES, Math.floor(renderLinePos));
      for (let line = 5; line <= lowestLine; line++) {
        ledgerLineYs.push(staff.yTopLine + line * staff.lineSpacing);
      }
    }

    const layout: GhostWrongNoteLayout = {
      midi: item.midi,
      staffIndex: staff.staffIndex,
      fading: item.fading,
      pitchLabel: spelled.pitchLabel,
      accidental: spelled.accidental,
      linePosition,
      renderLinePos,
      clamped,
      y: staff.yTopLine + renderLinePos * staff.lineSpacing,
      dx: 0,
      accidentalOffsetX: 0,
      ledgerLineYs,
    };

    const list = rawByStaff.get(staff.staffIndex) ?? [];
    list.push(layout);
    rawByStaff.set(staff.staffIndex, list);
  }

  const allLayouts: GhostWrongNoteLayout[] = [];
  for (const [staffIndex, list] of rawByStaff) {
    const staff = staffByIndex.get(staffIndex) ?? staves[0];
    const headShift = staff.lineSpacing * 1.15;
    const accShift = staff.lineSpacing * 0.95;

    // Sort bottom-to-top (highest linePosition first) for deterministic 2nd-interval displacement.
    list.sort((a, b) => b.renderLinePos - a.renderLinePos || a.midi - b.midi);

    const expectedLines = staff.expectedLinePositions ?? [];

    // First, nudge notes that collide directly with an expected notehead at the same step (e.g. F#4 vs F4).
    for (const item of list) {
      if (expectedLines.some((pos) => Math.abs(pos - item.renderLinePos) <= 0.5)) {
        item.dx = headShift;
      }
    }

    // Resolve adjacent 2nd/unison collisions among ghost notes themselves.
    for (let i = 1; i < list.length; i++) {
      const prev = list[i - 1];
      const curr = list[i];
      if (Math.abs(prev.renderLinePos - curr.renderLinePos) <= 0.5 && Math.abs(prev.dx - curr.dx) < 0.1) {
        curr.dx = prev.dx === 0 ? headShift : 0;
      }
    }

    // Prevent accidental overlap when two accidental-bearing ghost notes are close vertically.
    const placedAccidentals: Array<{ linePos: number; offsetX: number }> = [];
    for (const item of list) {
      if (!item.accidental) continue;
      let offset = 0;
      while (
        placedAccidentals.some(
          (placed) =>
            Math.abs(placed.linePos - item.renderLinePos) <= 2.0 &&
            Math.abs(placed.offsetX - offset) < accShift * 0.5,
        )
      ) {
        offset += accShift;
      }
      item.accidentalOffsetX = offset;
      placedAccidentals.push({ linePos: item.renderLinePos, offsetX: offset });
    }

    allLayouts.push(...list);
  }

  return allLayouts;
}

/**
 * Renders computed ghost wrong notes into the target staff's SVG measure group.
 */
export function renderGhostWrongNotesIntoGroup(
  doc: Document,
  measureGroup: SVGGElement,
  anchorX: number,
  lineSpacing: number,
  layouts: readonly GhostWrongNoteLayout[],
): SVGGElement | null {
  if (layouts.length === 0) return null;
  const svgNs = "http://www.w3.org/2000/svg";
  const layer = doc.createElementNS(svgNs, "g");
  layer.setAttribute("data-studio-wrong-notes", "true");
  layer.setAttribute("class", "studio-wrong-note-layer");
  layer.setAttribute("pointer-events", "none");

  const rx = Math.max(4.5, lineSpacing * 0.56);
  const ry = Math.max(3.4, lineSpacing * 0.41);
  const ledgerHalfWidth = rx * 1.65;

  for (const item of layouts) {
    const cx = anchorX + item.dx;
    const cy = item.y;

    const noteGroup = doc.createElementNS(svgNs, "g");
    noteGroup.setAttribute(
      "class",
      item.fading ? "studio-wrong-note studio-wrong-note-fading" : "studio-wrong-note",
    );
    noteGroup.setAttribute("data-wrong-midi", String(item.midi));
    noteGroup.setAttribute("data-wrong-staff", String(item.staffIndex));
    if (item.fading) noteGroup.setAttribute("data-wrong-fading", "true");
    if (item.clamped) noteGroup.setAttribute("data-wrong-clamped", "true");

    for (const ly of item.ledgerLineYs) {
      const ledger = doc.createElementNS(svgNs, "line");
      ledger.setAttribute("class", "studio-wrong-ledger");
      ledger.setAttribute("x1", (cx - ledgerHalfWidth).toFixed(2));
      ledger.setAttribute("x2", (cx + ledgerHalfWidth).toFixed(2));
      ledger.setAttribute("y1", ly.toFixed(2));
      ledger.setAttribute("y2", ly.toFixed(2));
      noteGroup.appendChild(ledger);
    }

    const head = doc.createElementNS(svgNs, "ellipse");
    head.setAttribute("class", "studio-wrong-notehead");
    head.setAttribute("cx", cx.toFixed(2));
    head.setAttribute("cy", cy.toFixed(2));
    head.setAttribute("rx", rx.toFixed(2));
    head.setAttribute("ry", ry.toFixed(2));
    head.setAttribute("transform", `rotate(-22 ${cx.toFixed(2)} ${cy.toFixed(2)})`);
    noteGroup.appendChild(head);

    if (item.accidental) {
      const acc = doc.createElementNS(svgNs, "text");
      acc.setAttribute("class", "studio-wrong-accidental");
      acc.setAttribute("x", (cx - rx * 1.45 - item.accidentalOffsetX).toFixed(2));
      acc.setAttribute("y", (cy + lineSpacing * 0.38).toFixed(2));
      acc.setAttribute("text-anchor", "end");
      acc.setAttribute("font-size", (lineSpacing * 1.45).toFixed(1));
      acc.textContent = item.accidental;
      noteGroup.appendChild(acc);
    }

    if (item.clamped) {
      const label = doc.createElementNS(svgNs, "text");
      label.setAttribute("class", "studio-wrong-label");
      label.setAttribute("x", cx.toFixed(2));
      const labelY =
        item.renderLinePos < 0 ? cy - ry - lineSpacing * 0.35 : cy + ry + lineSpacing * 1.05;
      label.setAttribute("y", labelY.toFixed(2));
      label.setAttribute("text-anchor", "middle");
      label.setAttribute("font-size", Math.max(9.5, lineSpacing * 0.95).toFixed(1));
      label.textContent = item.pitchLabel;
      noteGroup.appendChild(label);
    }

    layer.appendChild(noteGroup);
  }

  measureGroup.appendChild(layer);
  return layer;
}
