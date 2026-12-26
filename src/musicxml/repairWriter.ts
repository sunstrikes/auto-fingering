import type {
  HandSpanProfile,
  NoteEvent,
  ScoreDocument,
  ScoreRepairOption,
  ScoreRepairSuggestion,
} from "../domain/types";
import { analyzeScoreRepairSuggestions } from "../solver/scoreRepair";
import {
  disposeXmlDocument,
  parseMusicXml,
  parseMusicXmlFromDoc,
  releaseScoreXmlDom,
  type XmlDomDeps,
} from "./parser";
import { serializeScoreDocument, serializeXmlDom } from "./writer";
import {
  createNsElement,
  findDirectChild,
  findDirectChildren,
  findXmlParserError,
  textOfDirectChild,
} from "./xmlHelpers";

const NOTE_TAG_ORDER = [
  "grace",
  "cue",
  "chord",
  "pitch",
  "unpitched",
  "rest",
  "duration",
  "tie",
  "instrument",
  "footnote",
  "level",
  "voice",
  "type",
  "dot",
  "accidental",
  "time-modification",
  "stem",
  "notehead",
  "notehead-text",
  "staff",
  "beam",
  "notations",
  "lyric",
  "play",
  "listen",
];

const NOTATIONS_TAG_ORDER = [
  "footnote",
  "level",
  "tied",
  "slur",
  "tuplet",
  "glissando",
  "slide",
  "ornaments",
  "technical",
  "articulations",
  "dynamics",
  "fermata",
  "arpeggiate",
  "non-arpeggiate",
  "accidental-mark",
  "other-notation",
];

const NOTE_ORDER_MAP = new Map(NOTE_TAG_ORDER.map((tag, idx) => [tag, idx]));
const NOTATIONS_ORDER_MAP = new Map(NOTATIONS_TAG_ORDER.map((tag, idx) => [tag, idx]));

const SHARP_SPELLING: Array<{ step: string; alter: number }> = [
  { step: "C", alter: 0 },
  { step: "C", alter: 1 },
  { step: "D", alter: 0 },
  { step: "D", alter: 1 },
  { step: "E", alter: 0 },
  { step: "F", alter: 0 },
  { step: "F", alter: 1 },
  { step: "G", alter: 0 },
  { step: "G", alter: 1 },
  { step: "A", alter: 0 },
  { step: "A", alter: 1 },
  { step: "B", alter: 0 },
];

const FLAT_SPELLING: Array<{ step: string; alter: number }> = [
  { step: "C", alter: 0 },
  { step: "D", alter: -1 },
  { step: "D", alter: 0 },
  { step: "E", alter: -1 },
  { step: "E", alter: 0 },
  { step: "F", alter: 0 },
  { step: "G", alter: -1 },
  { step: "G", alter: 0 },
  { step: "A", alter: -1 },
  { step: "A", alter: 0 },
  { step: "B", alter: -1 },
  { step: "B", alter: 0 },
];

const NOTE_TYPE_QUARTERS: Array<{ type: string; quarters: number }> = [
  { type: "whole", quarters: 4 },
  { type: "half", quarters: 2 },
  { type: "quarter", quarters: 1 },
  { type: "eighth", quarters: 0.5 },
  { type: "16th", quarters: 0.25 },
  { type: "32nd", quarters: 0.125 },
  { type: "64th", quarters: 0.0625 },
  { type: "128th", quarters: 0.03125 },
];

function gcd(a: number, b: number): number {
  let x = Math.abs(a);
  let y = Math.abs(b);
  while (y !== 0) {
    const t = y;
    y = x % y;
    x = t;
  }
  return x || 1;
}

function lcm(a: number, b: number): number {
  return (a / gcd(a, b)) * b;
}

function insertChildInOrder(
  parent: Element,
  child: Element,
  orderMap: Map<string, number>
): void {
  const targetRank = orderMap.get(child.localName) ?? 999;
  for (let existing = parent.firstElementChild; existing; existing = existing.nextElementSibling) {
    const rank = orderMap.get(existing.localName) ?? 999;
    if (rank > targetRank) {
      parent.insertBefore(child, existing);
      return;
    }
  }
  parent.appendChild(child);
}

function insertAfter(parent: Element, newNode: Element, refNode: Element | null): void {
  if (refNode && refNode.parentElement === parent) {
    parent.insertBefore(newNode, refNode.nextSibling);
  } else if (parent.firstChild) {
    parent.insertBefore(newNode, parent.firstChild);
  } else {
    parent.appendChild(newNode);
  }
}

function ensureDirectTextChild(
  xmlDoc: Document,
  parent: Element,
  tagName: string,
  text: string,
  orderMap: Map<string, number>
): Element {
  let el = findDirectChild(parent, tagName);
  if (!el) {
    el = createNsElement(xmlDoc, tagName);
    insertChildInOrder(parent, el, orderMap);
  }
  el.textContent = text;
  return el;
}

function ensureNotationsEl(xmlDoc: Document, noteEl: Element): Element {
  const existing = findDirectChild(noteEl, "notations");
  if (existing) return existing;
  const notationsEl = createNsElement(xmlDoc, "notations");
  insertChildInOrder(noteEl, notationsEl, NOTE_ORDER_MAP);
  return notationsEl;
}

function durationToTypeAndDots(
  xmlDur: number,
  divisions: number
): { type: string; dots: number } | null {
  if (xmlDur <= 0 || divisions <= 0) return null;
  const targetQuarters = xmlDur / divisions;
  for (const entry of NOTE_TYPE_QUARTERS) {
    for (const dots of [0, 1, 2]) {
      const factor = dots === 0 ? 1 : dots === 1 ? 1.5 : 1.75;
      if (Math.abs(entry.quarters * factor - targetQuarters) < 1e-7) {
        return { type: entry.type, dots };
      }
    }
  }
  return null;
}

function setNoteDurationAndType(
  xmlDoc: Document,
  noteEl: Element,
  xmlDur: number,
  divisions: number
): void {
  ensureDirectTextChild(xmlDoc, noteEl, "duration", String(xmlDur), NOTE_ORDER_MAP);
  for (const dotEl of findDirectChildren(noteEl, "dot")) {
    dotEl.parentNode?.removeChild(dotEl);
  }
  const typeAndDots = durationToTypeAndDots(xmlDur, divisions);
  if (typeAndDots) {
    ensureDirectTextChild(xmlDoc, noteEl, "type", typeAndDots.type, NOTE_ORDER_MAP);
    for (let d = 0; d < typeAndDots.dots; d++) {
      insertChildInOrder(noteEl, createNsElement(xmlDoc, "dot"), NOTE_ORDER_MAP);
    }
  } else {
    const oldType = findDirectChild(noteEl, "type");
    oldType?.parentNode?.removeChild(oldType);
  }
}

function stripTieMarks(noteEl: Element, mode: "all" | "start" | "stop"): boolean {
  let changed = false;
  for (const tieEl of findDirectChildren(noteEl, "tie")) {
    const type = tieEl.getAttribute("type");
    if (mode === "all" || type === mode) {
      tieEl.parentNode?.removeChild(tieEl);
      changed = true;
    }
  }
  for (const notations of findDirectChildren(noteEl, "notations")) {
    for (const tiedEl of findDirectChildren(notations, "tied")) {
      const type = tiedEl.getAttribute("type");
      if (mode === "all" || type === mode) {
        tiedEl.parentNode?.removeChild(tiedEl);
        changed = true;
      } else if (type === "continue") {
        // A notation-only continuation encodes both halves of the tie.
        tiedEl.setAttribute("type", mode === "start" ? "stop" : "start");
        changed = true;
      }
    }
    if (!notations.firstElementChild) {
      notations.parentNode?.removeChild(notations);
    }
  }
  return changed;
}

function removePrimaryFingering(noteEl: Element): void {
  const notations = findDirectChild(noteEl, "notations");
  if (!notations) return;
  const technical = findDirectChild(notations, "technical");
  if (!technical) return;
  for (const f of findDirectChildren(technical, "fingering")) {
    if (f.getAttribute("alternate") !== "yes" && f.getAttribute("substitution") !== "yes") {
      technical.removeChild(f);
    }
  }
  if (!technical.firstElementChild) {
    notations.removeChild(technical);
  }
  if (!notations.firstElementChild) {
    noteEl.removeChild(notations);
  }
}

function nextNoteSibling(noteEl: Element): Element | null {
  let cursor = noteEl.nextElementSibling;
  while (cursor) {
    if (cursor.localName === "note") return cursor;
    if (cursor.localName === "backup" || cursor.localName === "forward") return null;
    cursor = cursor.nextElementSibling;
  }
  return null;
}

function findChordTail(noteEl: Element): Element {
  let tail = noteEl;
  let next = nextNoteSibling(tail);
  while (next && findDirectChild(next, "chord") !== null) {
    tail = next;
    next = nextNoteSibling(tail);
  }
  return tail;
}

function findChordLead(noteEl: Element): Element {
  let lead = noteEl;
  for (let cursor = noteEl.previousElementSibling;
    findDirectChild(lead, "chord") && cursor;
    cursor = cursor.previousElementSibling
  ) {
    if (cursor.localName === "backup" || cursor.localName === "forward") break;
    if (cursor.localName === "note") lead = cursor;
  }
  return lead;
}

function noteDuration(noteEl: Element): number {
  return Number(textOfDirectChild(noteEl, "duration") ?? "0");
}

function insertTimeShiftAfter(
  xmlDoc: Document,
  measure: Element,
  after: Element | null,
  kind: "forward" | "backup",
  duration: number,
): Element {
  const shift = createNsElement(xmlDoc, kind);
  const durationEl = createNsElement(xmlDoc, "duration");
  durationEl.textContent = String(duration);
  shift.appendChild(durationEl);
  insertAfter(measure, shift, after);
  return shift;
}

/** Leave the outer voice's cursor unchanged when the removed lead was longer. */
function promoteChordMember(xmlDoc: Document, lead: Element): Element | null {
  const first = nextNoteSibling(lead);
  const measure = lead.parentElement;
  if (!measure || !first || !findDirectChild(first, "chord")) return null;

  // MusicXML requires chord members to be no longer than the lead.
  let promoted = first;
  for (let note = nextNoteSibling(first); note && findDirectChild(note, "chord"); note = nextNoteSibling(note)) {
    if (noteDuration(note) > noteDuration(promoted)) promoted = note;
  }
  if (promoted !== first) measure.insertBefore(promoted, first);
  promoted.removeChild(findDirectChild(promoted, "chord")!);
  const tail = findChordTail(promoted);
  const gap = noteDuration(lead) - noteDuration(promoted);
  return gap > 0 ? insertTimeShiftAfter(xmlDoc, measure, tail, "forward", gap) : tail;
}

function convertNoteElToRest(xmlDoc: Document, noteEl: Element): void {
  const tagsToRemove = [
    "grace",
    "chord",
    "pitch",
    "unpitched",
    "tie",
    "accidental",
    "stem",
    "notehead",
    "notehead-text",
    "beam",
    "notations",
    "lyric",
  ];
  for (const tag of tagsToRemove) {
    for (const child of findDirectChildren(noteEl, tag)) {
      noteEl.removeChild(child);
    }
  }
  if (!findDirectChild(noteEl, "rest")) {
    insertChildInOrder(noteEl, createNsElement(xmlDoc, "rest"), NOTE_ORDER_MAP);
  }
}

function buildRestNoteEl(
  xmlDoc: Document,
  xmlDur: number,
  divisions: number,
  voice: string,
  staff: number | null
): Element {
  const restNote = createNsElement(xmlDoc, "note");
  restNote.appendChild(createNsElement(xmlDoc, "rest"));
  setNoteDurationAndType(xmlDoc, restNote, xmlDur, divisions);
  ensureDirectTextChild(xmlDoc, restNote, "voice", voice, NOTE_ORDER_MAP);
  if (staff !== null) {
    ensureDirectTextChild(xmlDoc, restNote, "staff", String(staff), NOTE_ORDER_MAP);
  }
  return restNote;
}

function removeNoteSafely(
  xmlDoc: Document,
  noteEl: Element,
  event: NoteEvent | undefined,
  freshDoc: ScoreDocument,
  cascadeTieChain: boolean
): Element | null {
  if (!noteEl.parentNode) return null;
  let cursorAfter: Element | null;
  const hasChord = findDirectChild(noteEl, "chord") !== null;
  if (hasChord) {
    const tail = findChordTail(noteEl);
    cursorAfter = tail === noteEl ? noteEl.previousElementSibling : tail;
    noteEl.parentNode.removeChild(noteEl);
  } else {
    const promotedTail = promoteChordMember(xmlDoc, noteEl);
    if (promotedTail) {
      cursorAfter = promotedTail;
      noteEl.parentNode.removeChild(noteEl);
    } else {
      convertNoteElToRest(xmlDoc, noteEl);
      cursorAfter = noteEl;
    }
  }

  if (cascadeTieChain && event?.isTieStart) {
    for (const cont of freshDoc.noteEvents) {
      if (cont.tieChainRootUid === event.noteUid) {
        const contEl = freshDoc.noteElementsByUid.get(cont.noteUid);
        if (contEl) {
          stripTieMarks(contEl, "all");
          removeNoteSafely(xmlDoc, contEl, cont, freshDoc, false);
        }
      }
    }
  }
  return cursorAfter;
}

function applyPitchToNoteEl(
  xmlDoc: Document,
  noteEl: Element,
  newMidi: number,
  oldMidi: number,
  fifths: number
): void {
  const pitchEl = findDirectChild(noteEl, "pitch");
  if (!pitchEl) return;

  const newOctave = Math.floor(newMidi / 12) - 1;
  const oldPc = ((oldMidi % 12) + 12) % 12;
  const newPc = ((newMidi % 12) + 12) % 12;

  if (oldPc === newPc) {
    let octEl = findDirectChild(pitchEl, "octave");
    if (!octEl) {
      octEl = createNsElement(xmlDoc, "octave");
      pitchEl.appendChild(octEl);
    }
    octEl.textContent = String(newOctave);
  } else {
    const spelling = (fifths < 0 ? FLAT_SPELLING : SHARP_SPELLING)[newPc];
    let stepEl = findDirectChild(pitchEl, "step");
    if (!stepEl) {
      stepEl = createNsElement(xmlDoc, "step");
      pitchEl.insertBefore(stepEl, pitchEl.firstChild);
    }
    stepEl.textContent = spelling.step;

    let alterEl = findDirectChild(pitchEl, "alter");
    if (spelling.alter !== 0) {
      if (!alterEl) {
        alterEl = createNsElement(xmlDoc, "alter");
        pitchEl.insertBefore(alterEl, findDirectChild(pitchEl, "octave"));
      }
      alterEl.textContent = String(spelling.alter);
    } else if (alterEl) {
      pitchEl.removeChild(alterEl);
    }

    let octEl = findDirectChild(pitchEl, "octave");
    if (!octEl) {
      octEl = createNsElement(xmlDoc, "octave");
      pitchEl.appendChild(octEl);
    }
    octEl.textContent = String(newOctave);
  }

  for (const acc of findDirectChildren(noteEl, "accidental")) {
    noteEl.removeChild(acc);
  }
}

/**
 * Picks a voice number (>= 3) unused in the current measure and never used on
 * a different staff of the same part, avoiding both measure collisions and the
 * parser's 70% cross-staff dominant-hand voice heuristic (with no 99 ceiling).
 */
function pickSafeVoice(
  partEl: Element,
  measureEl: Element,
  targetStaff: number | null
): string {
  const measureUsedVoices = new Set<string>();
  for (const noteEl of findDirectChildren(measureEl, "note")) {
    const v = textOfDirectChild(noteEl, "voice");
    if (v) measureUsedVoices.add(v);
  }

  const forbiddenPartVoices = new Set<string>();
  for (const measure of findDirectChildren(partEl, "measure")) {
    for (const noteEl of findDirectChildren(measure, "note")) {
      const v = textOfDirectChild(noteEl, "voice");
      if (!v) continue;
      if (targetStaff === null) {
        forbiddenPartVoices.add(v);
      } else {
        const staffText = textOfDirectChild(noteEl, "staff");
        const noteStaff = staffText ? Number.parseInt(staffText, 10) : null;
        if (noteStaff !== null && noteStaff !== targetStaff) {
          forbiddenPartVoices.add(v);
        }
      }
    }
  }

  for (let candidate = 3; ; candidate++) {
    const v = String(candidate);
    if (!measureUsedVoices.has(v) && !forbiddenPartVoices.has(v)) return v;
  }
}

function multiplyMeasureDivisions(
  xmlDoc: Document,
  measureEl: Element,
  currentDivisions: number,
  factor: number
): number {
  if (factor <= 1) return currentDivisions;
  const nextDivisions = currentDivisions * factor;

  let attrsEl = findDirectChild(measureEl, "attributes");
  if (!attrsEl) {
    attrsEl = createNsElement(xmlDoc, "attributes");
    measureEl.insertBefore(attrsEl, measureEl.firstChild);
  }
  let divEl = findDirectChild(attrsEl, "divisions");
  if (!divEl) {
    divEl = createNsElement(xmlDoc, "divisions");
    attrsEl.insertBefore(divEl, attrsEl.firstChild);
  }
  divEl.textContent = String(nextDivisions);

  for (let child = measureEl.firstElementChild; child; child = child.nextElementSibling) {
    if (child.localName === "note" || child.localName === "backup" || child.localName === "forward") {
      const durEl = findDirectChild(child, "duration");
      if (durEl) {
        const val = Number.parseInt((durEl.textContent ?? "").trim(), 10);
        if (Number.isFinite(val)) {
          durEl.textContent = String(val * factor);
        }
      }
    }
  }

  // If the next measure didn't redefine <divisions>, preserve currentDivisions in it
  const nextMeasure = measureEl.nextElementSibling;
  if (nextMeasure && nextMeasure.localName === "measure") {
    const nextHasDiv = findDirectChildren(nextMeasure, "attributes").some(
      (a) => findDirectChild(a, "divisions") !== null
    );
    if (!nextHasDiv) {
      let nextAttrs = findDirectChild(nextMeasure, "attributes");
      if (!nextAttrs) {
        nextAttrs = createNsElement(xmlDoc, "attributes");
        nextMeasure.insertBefore(nextAttrs, nextMeasure.firstChild);
      }
      const nextDivEl = createNsElement(xmlDoc, "divisions");
      nextDivEl.textContent = String(currentDivisions);
      nextAttrs.insertBefore(nextDivEl, nextAttrs.firstChild);
    }
  }

  return nextDivisions;
}

interface MeasureContext {
  partEl: Element;
  measureEl: Element;
  divisions: number;
  fifths: number;
}

function buildMeasureContexts(xmlDoc: Document): Map<Element, MeasureContext> {
  const contexts = new Map<Element, MeasureContext>();
  const root = xmlDoc.documentElement;
  for (const partEl of findDirectChildren(root, "part")) {
    let divisions = 1;
    let fifths = 0;
    for (const measureEl of findDirectChildren(partEl, "measure")) {
      for (const attrsEl of findDirectChildren(measureEl, "attributes")) {
        const divText = textOfDirectChild(attrsEl, "divisions");
        if (divText) {
          const parsed = Number.parseInt(divText, 10);
          if (Number.isFinite(parsed) && parsed > 0) divisions = parsed;
        }
        const keyEl = findDirectChild(attrsEl, "key");
        if (keyEl) {
          const fifthsText = textOfDirectChild(keyEl, "fifths");
          if (fifthsText) {
            const parsed = Number.parseInt(fifthsText, 10);
            if (Number.isFinite(parsed)) fifths = parsed;
          }
        }
      }
      contexts.set(measureEl, { partEl, measureEl, divisions, fifths });
    }
  }
  return contexts;
}

function buildNoteByUid(noteEvents: readonly NoteEvent[]): Map<string, NoteEvent> {
  const map = new Map<string, NoteEvent>();
  for (const ev of noteEvents) {
    map.set(ev.noteUid, ev);
  }
  return map;
}

function buildUidByElement(
  noteElementsByUid: ReadonlyMap<string, Element>
): WeakMap<Element, string> {
  const map = new WeakMap<Element, string>();
  for (const [uid, el] of noteElementsByUid.entries()) {
    map.set(el, uid);
  }
  return map;
}

function computeMaxSinglePartStaff(xmlDoc: Document): number {
  const parts = findDirectChildren(xmlDoc.documentElement, "part");
  let maxSinglePartStaff = 2;
  if (parts.length === 1) {
    for (const measureEl of findDirectChildren(parts[0], "measure")) {
      for (const attrsEl of findDirectChildren(measureEl, "attributes")) {
        const parsed = Number.parseInt(textOfDirectChild(attrsEl, "staves") ?? "", 10);
        if (Number.isFinite(parsed) && parsed > maxSinglePartStaff) {
          maxSinglePartStaff = parsed;
        }
      }
      for (const nEl of findDirectChildren(measureEl, "note")) {
        const parsed = Number.parseInt(textOfDirectChild(nEl, "staff") ?? "", 10);
        if (Number.isFinite(parsed) && parsed > maxSinglePartStaff) {
          maxSinglePartStaff = parsed;
        }
      }
    }
  }
  return maxSinglePartStaff;
}

function applyRepairEditsToDom(
  freshDoc: ScoreDocument,
  noteByUid: ReadonlyMap<string, NoteEvent>,
  option: ScoreRepairOption,
  precomputedMaxSinglePartStaff?: number
): boolean {
  const { xmlDoc } = freshDoc;
  const measureCtxMap = buildMeasureContexts(xmlDoc);
  const parts = findDirectChildren(xmlDoc.documentElement, "part");
  const partCount = parts.length;
  const maxSinglePartStaff =
    precomputedMaxSinglePartStaff ?? computeMaxSinglePartStaff(xmlDoc);
  const pathBInsertedByBeat = new Map<
    string,
    { lastNoteEl: Element; voice: string; staff: number }
  >();
  let mutated = false;

  for (const edit of option.edits) {
    const noteEl = freshDoc.noteElementsByUid.get(edit.noteUid);
    const event = noteByUid.get(edit.noteUid);
    if (!noteEl || !event) continue;

    if (edit.kind === "add-arpeggiate") {
      const existingNotations = findDirectChild(noteEl, "notations");
      if (!existingNotations || !findDirectChild(existingNotations, "arpeggiate")) {
        const notationsEl = ensureNotationsEl(xmlDoc, noteEl);
        insertChildInOrder(
          notationsEl,
          createNsElement(xmlDoc, "arpeggiate"),
          NOTATIONS_ORDER_MAP
        );
        mutated = true;
      }
    } else if (edit.kind === "change-pitch") {
      if (!findDirectChild(noteEl, "pitch")) continue;
      const measureEl = noteEl.parentElement;
      const fifths = measureEl ? measureCtxMap.get(measureEl)?.fifths ?? 0 : 0;
      applyPitchToNoteEl(xmlDoc, noteEl, edit.newMidi, edit.oldMidi, fifths);
      mutated = true;
      if (event.isTieStart) {
        for (const cont of freshDoc.noteEvents) {
          if (cont.tieChainRootUid === event.noteUid) {
            const contEl = freshDoc.noteElementsByUid.get(cont.noteUid);
            const contMeasure = contEl?.parentElement;
            const contFifths = contMeasure
              ? measureCtxMap.get(contMeasure)?.fifths ?? fifths
              : fifths;
            if (contEl) {
              applyPitchToNoteEl(xmlDoc, contEl, edit.newMidi, edit.oldMidi, contFifths);
            }
          }
        }
      }
    } else if (edit.kind === "remove-note") {
      if (noteEl.parentNode) {
        removeNoteSafely(xmlDoc, noteEl, event, freshDoc, true);
        mutated = true;
      }
    } else if (edit.kind === "reassign-hand") {
      if (freshDoc.isSingleStaff) continue;
      const targetStaff = edit.targetHand === "LH" ? maxSinglePartStaff : 1;
      const targetAnchorEvent = freshDoc.noteEvents.find(
        (n) =>
          n.measureIndex === event.measureIndex &&
          n.onsetTick === event.onsetTick &&
          n.hand === edit.targetHand &&
          !n.isGrace &&
          !n.isTieStop &&
          n.durationTick === event.durationTick
      );

      if (targetAnchorEvent) {
        const targetAnchorEl = freshDoc.noteElementsByUid.get(targetAnchorEvent.noteUid);
        if (!targetAnchorEl || !targetAnchorEl.parentElement) continue;

        const cloned = noteEl.cloneNode(true) as Element;
        for (const tag of ["stem", "beam", "accidental"]) {
          for (const ch of findDirectChildren(cloned, tag)) cloned.removeChild(ch);
        }
        removePrimaryFingering(cloned);
        if (!findDirectChild(cloned, "chord")) {
          insertChildInOrder(cloned, createNsElement(xmlDoc, "chord"), NOTE_ORDER_MAP);
        }
        const targetVoice = textOfDirectChild(targetAnchorEl, "voice") ?? targetAnchorEvent.voice;
        ensureDirectTextChild(xmlDoc, cloned, "voice", targetVoice, NOTE_ORDER_MAP);
        const targetDur = textOfDirectChild(targetAnchorEl, "duration");
        if (targetDur) {
          ensureDirectTextChild(xmlDoc, cloned, "duration", targetDur, NOTE_ORDER_MAP);
        }
        const targetStaffText = textOfDirectChild(targetAnchorEl, "staff");
        if (targetStaffText) {
          ensureDirectTextChild(xmlDoc, cloned, "staff", targetStaffText, NOTE_ORDER_MAP);
        } else if (partCount === 1) {
          ensureDirectTextChild(xmlDoc, cloned, "staff", String(targetStaff), NOTE_ORDER_MAP);
        } else {
          const oldStaffEl = findDirectChild(cloned, "staff");
          if (oldStaffEl) cloned.removeChild(oldStaffEl);
        }

        removeNoteSafely(xmlDoc, noteEl, event, freshDoc, false);
        const chordTail = findChordTail(targetAnchorEl);
        const targetParent = chordTail.parentElement!;
        insertAfter(targetParent, cloned, chordTail);
        mutated = true;
      } else if (partCount === 1 && noteEl.parentElement) {
        const measureEl = noteEl.parentElement;
        const partEl = measureEl.parentElement;
        if (!partEl) continue;

        const advance = noteDuration(findChordLead(noteEl));
        const ownDuration = noteDuration(noteEl);

        const cloned = noteEl.cloneNode(true) as Element;
        for (const tag of ["chord", "stem", "beam", "accidental"]) {
          for (const ch of findDirectChildren(cloned, tag)) cloned.removeChild(ch);
        }
        removePrimaryFingering(cloned);

        const anchorAfter = removeNoteSafely(xmlDoc, noteEl, event, freshDoc, false);

        const beatKey = `${event.measureIndex}:${event.onsetTick}:${edit.targetHand}`;
        const existingGroup = pathBInsertedByBeat.get(beatKey);
        if (existingGroup) {
          insertChildInOrder(cloned, createNsElement(xmlDoc, "chord"), NOTE_ORDER_MAP);
          ensureDirectTextChild(xmlDoc, cloned, "voice", existingGroup.voice, NOTE_ORDER_MAP);
          ensureDirectTextChild(
            xmlDoc,
            cloned,
            "staff",
            String(existingGroup.staff),
            NOTE_ORDER_MAP
          );
          insertAfter(measureEl, cloned, existingGroup.lastNoteEl);
          existingGroup.lastNoteEl = cloned;
        } else {
          const safeVoice = pickSafeVoice(partEl, measureEl, targetStaff);
          ensureDirectTextChild(xmlDoc, cloned, "voice", safeVoice, NOTE_ORDER_MAP);
          ensureDirectTextChild(xmlDoc, cloned, "staff", String(targetStaff), NOTE_ORDER_MAP);
          const insertion = advance > 0
            ? insertTimeShiftAfter(xmlDoc, measureEl, anchorAfter, "backup", advance)
            : anchorAfter;
          insertAfter(measureEl, cloned, insertion);
          if (advance > ownDuration) {
            insertTimeShiftAfter(xmlDoc, measureEl, cloned, "forward", advance - ownDuration);
          }
          pathBInsertedByBeat.set(beatKey, {
            lastNoteEl: cloned,
            voice: safeVoice,
            staff: targetStaff,
          });
        }
        mutated = true;
      }
    } else if (edit.kind === "clip-duration") {
      const chain: NoteEvent[] = [
        event,
        ...freshDoc.noteEvents
          .filter((n) => n.tieChainRootUid === event.noteUid)
          .sort((a, b) => a.onsetTick - b.onsetTick),
      ];
      const clipEndTick = event.onsetTick + edit.newDurationTick;
      const globalLcm = freshDoc.ticksPerQuarter;

      for (const seg of chain) {
        const segEl = freshDoc.noteElementsByUid.get(seg.noteUid);
        if (!segEl || !segEl.parentElement) continue;
        const measureEl = segEl.parentElement;
        const ctx = measureCtxMap.get(measureEl);
        if (!ctx) continue;

        const segStart = seg.onsetTick;
        const segEnd = seg.onsetTick + seg.durationTick;

        if (segEnd <= clipEndTick) {
          if (segEnd === clipEndTick && seg.isTieStart) {
            if (stripTieMarks(segEl, "start")) {
              mutated = true;
            }
          }
          continue;
        }

        if (segStart >= clipEndTick) {
          stripTieMarks(segEl, "all");
          removeNoteSafely(xmlDoc, segEl, seg, freshDoc, false);
          mutated = true;
          continue;
        }

        // Clip boundary falls strictly inside this segment
        const keepTicks = clipEndTick - segStart;
        const restTicks = segEnd - clipEndTick;

        const f1 = globalLcm / gcd(globalLcm, keepTicks * ctx.divisions);
        const f2 = globalLcm / gcd(globalLcm, restTicks * ctx.divisions);
        const neededFactor = lcm(f1, f2);
        if (neededFactor > 1) {
          ctx.divisions = multiplyMeasureDivisions(xmlDoc, measureEl, ctx.divisions, neededFactor);
        }

        const keepXmlDur = Math.round((keepTicks * ctx.divisions) / globalLcm);
        const restXmlDur = Math.round((restTicks * ctx.divisions) / globalLcm);
        stripTieMarks(segEl, "start");
        const hasChord = findDirectChild(segEl, "chord") !== null;
        const nextNote = nextNoteSibling(segEl);
        const nextHasChord = nextNote !== null && findDirectChild(nextNote, "chord") !== null;
        const inChord = hasChord || nextHasChord;

        const staffVal = findDirectChild(segEl, "staff") ? seg.staff : null;

        if (!inChord) {
          setNoteDurationAndType(xmlDoc, segEl, keepXmlDur, ctx.divisions);
          const restEl = buildRestNoteEl(xmlDoc, restXmlDur, ctx.divisions, seg.voice, staffVal);
          insertAfter(measureEl, restEl, segEl);
        } else {
          // A shorter member still shares the lead's onset. Travel back by
          // the lead's advance, then restore the cursor before the next note.
          const advance = noteDuration(findChordLead(segEl));
          const chordTail = findChordTail(segEl);
          let insertion = chordTail === segEl ? segEl.previousElementSibling : chordTail;
          if (!hasChord && nextHasChord && nextNote) {
            insertion = promoteChordMember(xmlDoc, segEl);
          } else if (hasChord) {
            const oldChord = findDirectChild(segEl, "chord");
            if (oldChord) segEl.removeChild(oldChord);
          }

          const safeVoice = pickSafeVoice(ctx.partEl, measureEl, staffVal);
          ensureDirectTextChild(xmlDoc, segEl, "voice", safeVoice, NOTE_ORDER_MAP);
          setNoteDurationAndType(xmlDoc, segEl, keepXmlDur, ctx.divisions);

          const backupEl = insertTimeShiftAfter(xmlDoc, measureEl, insertion, "backup", advance);
          insertAfter(measureEl, segEl, backupEl);
          const chordRestDur = advance - keepXmlDur;
          if (chordRestDur > 0) {
            const restEl = buildRestNoteEl(xmlDoc, chordRestDur, ctx.divisions, safeVoice, staffVal);
            insertAfter(measureEl, restEl, segEl);
          }
        }
        mutated = true;
      }
    }
  }

  return mutated;
}

/**
 * Losslessly applies a user-confirmed `ScoreRepairOption` to a fresh copy of `rawXmlText`
 * following MusicXML 4.0 XSD child ordering, namespace integrity, and strict tick conservation.
 */
export function applyScoreRepairToXml(
  rawXmlText: string,
  scoreDoc: ScoreDocument,
  option: ScoreRepairOption,
  deps?: XmlDomDeps
): string {
  const freshDoc = parseMusicXml(rawXmlText, {
    ...deps,
    retainXmlDom: true,
    ...(scoreDoc.isSingleStaff
      ? { singleStaffHandOverride: scoreDoc.singleStaffHand ?? scoreDoc.defaultSingleStaffHand }
      : {}),
  });
  try {
    const mutated = applyRepairEditsToDom(freshDoc, buildNoteByUid(freshDoc.noteEvents), option);
    if (!mutated) return rawXmlText;
    return serializeScoreDocument(freshDoc, deps);
  } finally {
    releaseScoreXmlDom(freshDoc);
  }
}

export type ScoreRepairBatchMode = "safe" | "force-cascade";

export interface BatchScoreRepairSelection {
  suggestion: ScoreRepairSuggestion;
  option: ScoreRepairOption;
}

export interface BatchScoreRepairProgress {
  mode: ScoreRepairBatchMode;
  appliedCount: number;
  remainingCount: number;
}

export interface BatchScoreRepairResult {
  rawXmlText: string;
  scoreDoc: ScoreDocument;
  appliedCount: number;
  remainingCount: number;
  cancelled?: boolean;
}

export interface SteppedScoreRepairOptions {
  rawXmlText: string;
  scoreDoc: ScoreDocument;
  selections: BatchScoreRepairSelection[];
  profile: HandSpanProfile;
  mode?: ScoreRepairBatchMode;
  dismissedRepairIds?: ReadonlySet<string>;
  dismissedSuggestionKeys?: ReadonlySet<string>;
  allInitialSuggestions?: ScoreRepairSuggestion[];
  deps?: XmlDomDeps;
  signal?: AbortSignal;
  yieldToMain?: () => Promise<void>;
  timeSliceMs?: number;
  onProgress?: (progress: BatchScoreRepairProgress) => void;
}

export function getScoreRepairSuggestionKey(s: ScoreRepairSuggestion): string {
  let key = `${s.measureIndex}:${s.onsetTick}:${s.hand}:${s.issueKind}`;
  if (s.isGrace) {
    key += `:g${s.graceOrder ?? 0}`;
  }
  if (s.issueKind === "held-over-octave" && s.heldTarget) {
    key += `:h${s.heldTarget.midi}:${s.heldTarget.onsetTick}:${s.heldTarget.endTick}`;
  }
  return key;
}

function countSuggestionKeys(
  suggestions: readonly ScoreRepairSuggestion[]
): Map<string, number> {
  const counts = new Map<string, number>();
  for (const s of suggestions) {
    const key = getScoreRepairSuggestionKey(s);
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  return counts;
}

function buildSuggestionSignature(suggestions: readonly ScoreRepairSuggestion[]): string {
  const counts = countSuggestionKeys(suggestions);
  return Array.from(counts.entries())
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    .map(([k, c]) => `${k}=${c}`)
    .join("|");
}

function filterActiveSuggestions(
  suggestions: readonly ScoreRepairSuggestion[],
  dismissedKeys: ReadonlySet<string>
): ScoreRepairSuggestion[] {
  if (dismissedKeys.size === 0) return [...suggestions];
  return suggestions.filter((s) => !dismissedKeys.has(getScoreRepairSuggestionKey(s)));
}

function orderOptionsForSuggestion(
  sug: ScoreRepairSuggestion,
  selectedOptionByKey: ReadonlyMap<string, ScoreRepairOption>
): ScoreRepairOption[] {
  const ordered = [...sug.options];
  const preferred = selectedOptionByKey.get(getScoreRepairSuggestionKey(sug));
  if (preferred) {
    const idx = ordered.findIndex(
      (o) => o.strategy === preferred.strategy && o.label === preferred.label
    );
    const alt = idx >= 0 ? idx : ordered.findIndex((o) => o.strategy === preferred.strategy);
    if (alt > 0) ordered.unshift(...ordered.splice(alt, 1));
  }
  return ordered;
}

export interface RepairVerification {
  /** Original issue is gone (or its multiplicity strictly decreased) after applying the option. */
  resolved: boolean;
  /** Keys of suggestions whose count increased after applying the option (regressions). */
  introduced: string[];
  /** Resulting score text/doc when the option applies cleanly. */
  rawXmlText: string;
  scoreDoc: ScoreDocument;
  /** Post-repair suggestions (avoids duplicate analysis in batch loops). */
  afterSuggestions: ScoreRepairSuggestion[];
  /** Post-repair key multiplicity map. */
  afterCounts: Map<string, number>;
}

function parseRawXmlDoc(rawXmlText: string, deps?: XmlDomDeps): Document {
  const ParserCtor = deps?.DOMParser ?? globalThis.DOMParser;
  if (!ParserCtor) {
    throw new Error("DOMParser is not available in this environment.");
  }
  const xmlDoc = new ParserCtor().parseFromString(rawXmlText, "application/xml");
  const parserError = findXmlParserError(xmlDoc);
  if (parserError) {
    const msg = parserError.textContent?.trim() ?? "XML parse error";
    disposeXmlDocument(xmlDoc);
    throw new Error(`Invalid MusicXML: ${msg}`);
  }
  return xmlDoc;
}

interface MeasureSnapshot {
  parent: Element;
  original: Element;
  backup: Element;
  uidPairs: Array<[string, Element]>;
}

function collectTouchedMeasures(
  workingDoc: ScoreDocument,
  noteByUid: ReadonlyMap<string, NoteEvent>,
  option: ScoreRepairOption
): Element[] {
  const touched = new Set<Element>();
  const addMeasure = (el: Element | null | undefined, includeNext = false) => {
    if (!el || el.localName !== "measure" || !el.parentElement) return;
    touched.add(el);
    if (includeNext) {
      const next = el.nextElementSibling;
      if (next && next.localName === "measure" && next.parentElement) {
        touched.add(next);
      }
    }
  };

  for (const edit of option.edits) {
    const noteEl = workingDoc.noteElementsByUid.get(edit.noteUid);
    const event = noteByUid.get(edit.noteUid);
    if (!noteEl || !event) continue;

    if (edit.kind === "clip-duration") {
      addMeasure(noteEl.parentElement, true);
      for (const cont of workingDoc.noteEvents) {
        if (cont.tieChainRootUid === event.noteUid) {
          addMeasure(workingDoc.noteElementsByUid.get(cont.noteUid)?.parentElement, true);
        }
      }
    } else if (edit.kind === "change-pitch" || edit.kind === "remove-note") {
      addMeasure(noteEl.parentElement);
      if (event.isTieStart) {
        for (const cont of workingDoc.noteEvents) {
          if (cont.tieChainRootUid === event.noteUid) {
            addMeasure(workingDoc.noteElementsByUid.get(cont.noteUid)?.parentElement);
          }
        }
      }
    } else if (edit.kind === "reassign-hand") {
      addMeasure(noteEl.parentElement);
      const targetAnchorEvent = workingDoc.noteEvents.find(
        (n) =>
          n.measureIndex === event.measureIndex &&
          n.onsetTick === event.onsetTick &&
          n.hand === edit.targetHand &&
          !n.isGrace &&
          !n.isTieStop &&
          n.durationTick === event.durationTick
      );
      if (targetAnchorEvent) {
        addMeasure(workingDoc.noteElementsByUid.get(targetAnchorEvent.noteUid)?.parentElement);
      }
    } else {
      addMeasure(noteEl.parentElement);
    }
  }
  return Array.from(touched);
}

function snapshotMeasures(
  measures: readonly Element[],
  uidByElement: WeakMap<Element, string>
): MeasureSnapshot[] {
  const snaps: MeasureSnapshot[] = [];
  for (const original of measures) {
    const parent = original.parentElement;
    if (!parent) continue;
    const backup = original.cloneNode(true) as Element;
    const uidPairs: Array<[string, Element]> = [];
    let origChild = original.firstElementChild;
    let backupChild = backup.firstElementChild;
    while (origChild && backupChild) {
      if (origChild.localName === "note") {
        const uid = uidByElement.get(origChild);
        if (uid) {
          uidPairs.push([uid, backupChild]);
        }
      }
      origChild = origChild.nextElementSibling;
      backupChild = backupChild.nextElementSibling;
    }
    snaps.push({ parent, original, backup, uidPairs });
  }
  return snaps;
}

function rollbackMeasures(
  snaps: readonly MeasureSnapshot[],
  noteElementsByUid: Map<string, Element>,
  uidByElement: WeakMap<Element, string>
): void {
  for (const snap of snaps) {
    if (snap.original.parentElement === snap.parent) {
      snap.parent.replaceChild(snap.backup, snap.original);
    }
    for (const [uid, backupEl] of snap.uidPairs) {
      noteElementsByUid.set(uid, backupEl);
      uidByElement.set(backupEl, uid);
    }
  }
}

function evaluateCountDelta(
  beforeCounts: ReadonlyMap<string, number>,
  afterCounts: ReadonlyMap<string, number>,
  targetKey: string
): { resolved: boolean; introduced: string[] } {
  const beforeTarget = beforeCounts.get(targetKey) ?? 0;
  const afterTarget = afterCounts.get(targetKey) ?? 0;
  const introduced: string[] = [];
  for (const [key, count] of afterCounts.entries()) {
    const delta = count - (beforeCounts.get(key) ?? 0);
    for (let i = 0; i < delta; i++) {
      introduced.push(key);
    }
  }
  return {
    resolved: beforeTarget > 0 ? afterTarget < beforeTarget : afterTarget === 0,
    introduced,
  };
}

/**
 * Closed-loop check: applies the option to a single parsed DOM copy, extracts
 * updated slices directly from that DOM (avoiding a second DOMParser pass), and
 * compares multiset key counts. Disposes its temporary XML DOM immediately.
 */
export function verifyScoreRepairOption(
  rawXmlText: string,
  scoreDoc: ScoreDocument,
  suggestion: ScoreRepairSuggestion,
  option: ScoreRepairOption,
  profile: HandSpanProfile,
  deps?: XmlDomDeps,
  precomputedBeforeCounts?: ReadonlyMap<string, number>
): RepairVerification | null {
  const singleStaffOpts = scoreDoc.isSingleStaff
    ? { singleStaffHandOverride: scoreDoc.singleStaffHand ?? scoreDoc.defaultSingleStaffHand }
    : undefined;

  let freshDoc: ScoreDocument | null = null;
  try {
    freshDoc = parseMusicXml(rawXmlText, {
      ...deps,
      ...singleStaffOpts,
      retainXmlDom: true,
    });
    const mutated = applyRepairEditsToDom(freshDoc, buildNoteByUid(freshDoc.noteEvents), option);
    if (!mutated) return null;

    const nextXml = serializeScoreDocument(freshDoc, deps);
    if (nextXml === rawXmlText) return null;

    const nextDoc = parseMusicXmlFromDoc(freshDoc.xmlDoc, nextXml, {
      ...deps,
      ...singleStaffOpts,
      retainXmlDom: false,
      ownsXmlDoc: false,
    });
    const beforeCounts =
      precomputedBeforeCounts ??
      countSuggestionKeys(analyzeScoreRepairSuggestions(scoreDoc.onsetSlices, profile));
    const afterSuggestions = analyzeScoreRepairSuggestions(nextDoc.onsetSlices, profile);
    const afterCounts = countSuggestionKeys(afterSuggestions);
    const { resolved, introduced } = evaluateCountDelta(
      beforeCounts,
      afterCounts,
      getScoreRepairSuggestionKey(suggestion)
    );
    return {
      resolved,
      introduced,
      rawXmlText: nextXml,
      scoreDoc: nextDoc,
      afterSuggestions,
      afterCounts,
    };
  } catch {
    return null;
  } finally {
    if (freshDoc) {
      releaseScoreXmlDom(freshDoc);
    }
  }
}

interface ForcedCandidate {
  key: string;
  option: ScoreRepairOption;
  optionIndex: number;
  nextActiveCount: number;
  introducedCount: number;
  nextSig: string;
}

function isBetterForcedCandidate(a: ForcedCandidate, b: ForcedCandidate): boolean {
  if (a.nextActiveCount !== b.nextActiveCount) {
    return a.nextActiveCount < b.nextActiveCount;
  }
  if (a.introducedCount !== b.introducedCount) {
    return a.introducedCount < b.introducedCount;
  }
  if (a.option.fidelityScore !== b.option.fidelityScore) {
    return a.option.fidelityScore > b.option.fidelityScore;
  }
  return a.optionIndex < b.optionIndex;
}

interface BatchScoreRepairRunner {
  step: () => boolean;
  finish: () => BatchScoreRepairResult;
  dispose: () => void;
}

function createBatchScoreRepairRunner(
  options: Omit<SteppedScoreRepairOptions, "signal" | "yieldToMain" | "timeSliceMs">
): BatchScoreRepairRunner {
  const {
    rawXmlText,
    scoreDoc,
    selections,
    profile,
    mode = "safe",
    dismissedRepairIds,
    dismissedSuggestionKeys,
    allInitialSuggestions,
    deps,
    onProgress,
  } = options;

  const singleStaffOpts = scoreDoc.isSingleStaff
    ? { singleStaffHandOverride: scoreDoc.singleStaffHand ?? scoreDoc.defaultSingleStaffHand }
    : undefined;
  const xmlDeclaration = scoreDoc.xmlDeclaration || '<?xml version="1.0" encoding="UTF-8"?>';

  let currentSuggestions = analyzeScoreRepairSuggestions(scoreDoc.onsetSlices, profile);
  let currentCounts = countSuggestionKeys(currentSuggestions);

  const dismissedKeys = new Set<string>(dismissedSuggestionKeys ?? []);
  if (dismissedRepairIds && dismissedRepairIds.size > 0) {
    const sourceForDismissal = allInitialSuggestions ?? currentSuggestions;
    for (const s of sourceForDismissal) {
      if (dismissedRepairIds.has(s.repairId)) {
        dismissedKeys.add(getScoreRepairSuggestionKey(s));
      }
    }
  }

  let activeSuggestions = filterActiveSuggestions(currentSuggestions, dismissedKeys);

  const selectedOptionByKey = new Map<string, ScoreRepairOption>();
  for (const { suggestion, option } of selections) {
    selectedOptionByKey.set(getScoreRepairSuggestionKey(suggestion), option);
  }

  let appliedCount = 0;
  let bestAppliedCount = 0;
  let bestRemainingCount = activeSuggestions.length;
  let bestXmlSnapshot: string | null = rawXmlText;
  let bestScoreDocSnapshot: ScoreDocument | null = scoreDoc;
  let workingMatchesBest = true;

  onProgress?.({ mode, appliedCount: 0, remainingCount: activeSuggestions.length });

  let done = selections.length === 0 || activeSuggestions.length === 0;
  const visitedSigs = new Set<string>([buildSuggestionSignature(activeSuggestions)]);
  const tempSkippedKeys = new Set<string>();
  const attemptsByKey = new Map<string, number>();

  const maxAppliedSteps =
    mode === "force-cascade"
      ? Math.max(activeSuggestions.length * 4 + 20, 60)
      : Math.max(activeSuggestions.length * 2 + 10, 30);
  const maxAttemptsPerKey = mode === "force-cascade" ? 6 : 3;
  const maxNonImprovingSteps = 6;
  let stepsSinceImprovement = 0;
  let appliedInSweep = 0;

  // Single working XML DOM reused across all trial verifications and commits.
  let workingXmlDoc: Document | null = null;
  let workingDoc: ScoreDocument | null = null;
  let workingNoteByUid = new Map<string, NoteEvent>();
  let workingUidByElement = new WeakMap<Element, string>();
  let maxSinglePartStaff = 2;

  const ensureWorkingDom = (): boolean => {
    if (workingXmlDoc && workingDoc) return true;
    try {
      workingXmlDoc = parseRawXmlDoc(rawXmlText, deps);
      workingDoc = parseMusicXmlFromDoc(workingXmlDoc, rawXmlText, {
        ...deps,
        ...singleStaffOpts,
        retainXmlDom: true,
        ownsXmlDoc: false,
      });
      workingNoteByUid = buildNoteByUid(workingDoc.noteEvents);
      workingUidByElement = buildUidByElement(workingDoc.noteElementsByUid);
      maxSinglePartStaff = computeMaxSinglePartStaff(workingXmlDoc);
      return true;
    } catch {
      dispose();
      done = true;
      return false;
    }
  };

  const dispose = (): void => {
    if (workingDoc) {
      releaseScoreXmlDom(workingDoc);
      workingDoc = null;
    }
    if (workingXmlDoc) {
      disposeXmlDocument(workingXmlDoc);
      workingXmlDoc = null;
    }
    workingNoteByUid.clear();
  };

  let scanIdx = 0;
  let optIdx = 0;
  let currentOrderedOptions: ScoreRepairOption[] | null = null;
  let bestForced: ForcedCandidate | null = null;

  const captureBestCheckpointIfNeeded = () => {
    if (!workingMatchesBest || !workingXmlDoc || !workingDoc) return;
    if (bestAppliedCount === 0) {
      bestXmlSnapshot = rawXmlText;
      bestScoreDocSnapshot = scoreDoc;
      return;
    }
    const serialized = serializeXmlDom(workingXmlDoc, xmlDeclaration, deps);
    bestXmlSnapshot = serialized;
    bestScoreDocSnapshot = parseMusicXmlFromDoc(workingXmlDoc, serialized, {
      ...deps,
      ...singleStaffOpts,
      retainXmlDom: false,
      ownsXmlDoc: false,
    });
  };

  const acceptWorkingMutation = (
    key: string,
    nextDoc: ScoreDocument,
    afterSuggestions: ScoreRepairSuggestion[],
    afterCounts: Map<string, number>,
    nextActive: ScoreRepairSuggestion[],
    nextSig: string,
    clearTempSkips: boolean,
    incrementAttempt: boolean
  ) => {
    if (workingDoc) {
      releaseScoreXmlDom(workingDoc);
    }
    workingDoc = nextDoc;
    workingNoteByUid = buildNoteByUid(nextDoc.noteEvents);
    workingUidByElement = buildUidByElement(nextDoc.noteElementsByUid);
    currentSuggestions = afterSuggestions;
    currentCounts = afterCounts;
    activeSuggestions = nextActive;
    appliedCount++;
    if (incrementAttempt) {
      attemptsByKey.set(key, (attemptsByKey.get(key) ?? 0) + 1);
    }
    visitedSigs.add(nextSig);
    if (clearTempSkips) {
      tempSkippedKeys.clear();
    }
    scanIdx = 0;
    optIdx = 0;
    currentOrderedOptions = null;
    bestForced = null;

    if (nextActive.length < bestRemainingCount) {
      bestAppliedCount = appliedCount;
      bestRemainingCount = nextActive.length;
      bestXmlSnapshot = null;
      bestScoreDocSnapshot = null;
      workingMatchesBest = true;
      stepsSinceImprovement = 0;
    } else {
      workingMatchesBest = false;
      stepsSinceImprovement++;
    }

    onProgress?.({ mode, appliedCount, remainingCount: nextActive.length });
    if (activeSuggestions.length === 0 || appliedCount >= maxAppliedSteps) {
      done = true;
    }
  };

  const evaluateCandidateOnWorkingDom = (
    sug: ScoreRepairSuggestion,
    candidate: ScoreRepairOption,
    commitIfZeroRegression: boolean
  ): {
    resolved: boolean;
    introduced: string[];
    nextDoc: ScoreDocument;
    afterSuggestions: ScoreRepairSuggestion[];
    afterCounts: Map<string, number>;
    committed: boolean;
  } | null => {
    if (!workingXmlDoc || !workingDoc) return null;
    const touched = collectTouchedMeasures(workingDoc, workingNoteByUid, candidate);
    const snapshots = snapshotMeasures(touched, workingUidByElement);

    let mutated = false;
    try {
      mutated = applyRepairEditsToDom(
        workingDoc,
        workingNoteByUid,
        candidate,
        maxSinglePartStaff
      );
    } catch {
      rollbackMeasures(snapshots, workingDoc.noteElementsByUid, workingUidByElement);
      return null;
    }
    if (!mutated) return null;

    let nextDoc: ScoreDocument;
    try {
      nextDoc = parseMusicXmlFromDoc(workingXmlDoc, xmlDeclaration, {
        ...deps,
        ...singleStaffOpts,
        retainXmlDom: true,
        ownsXmlDoc: false,
      });
    } catch {
      rollbackMeasures(snapshots, workingDoc.noteElementsByUid, workingUidByElement);
      return null;
    }

    const afterSuggestions = analyzeScoreRepairSuggestions(nextDoc.onsetSlices, profile);
    const afterCounts = countSuggestionKeys(afterSuggestions);
    const { resolved, introduced } = evaluateCountDelta(
      currentCounts,
      afterCounts,
      getScoreRepairSuggestionKey(sug)
    );

    if (commitIfZeroRegression && resolved && introduced.length === 0) {
      const nextActive = filterActiveSuggestions(afterSuggestions, dismissedKeys);
      const nextSig = buildSuggestionSignature(nextActive);
      if (!visitedSigs.has(nextSig)) {
        return {
          resolved,
          introduced,
          nextDoc,
          afterSuggestions,
          afterCounts,
          committed: true,
        };
      }
    }

    // Roll back the 1-3 mutated measures immediately in O(1) without touching the rest of the DOM.
    releaseScoreXmlDom(nextDoc);
    rollbackMeasures(snapshots, workingDoc.noteElementsByUid, workingUidByElement);
    return {
      resolved,
      introduced,
      nextDoc,
      afterSuggestions,
      afterCounts,
      committed: false,
    };
  };

  const step = (): boolean => {
    if (done) return false;
    if (activeSuggestions.length === 0 || appliedCount >= maxAppliedSteps) {
      done = true;
      return false;
    }
    if (!ensureWorkingDom()) return false;

    while (scanIdx < activeSuggestions.length) {
      const candidateKey = getScoreRepairSuggestionKey(activeSuggestions[scanIdx]);
      if (
        tempSkippedKeys.has(candidateKey) ||
        (attemptsByKey.get(candidateKey) ?? 0) >= maxAttemptsPerKey
      ) {
        scanIdx++;
        optIdx = 0;
        currentOrderedOptions = null;
        continue;
      }
      break;
    }

    if (scanIdx >= activeSuggestions.length) {
      // If we made zero-regression progress in this sweep, retry temporarily skipped items once.
      if (appliedInSweep > 0) {
        appliedInSweep = 0;
        tempSkippedKeys.clear();
        scanIdx = 0;
        optIdx = 0;
        currentOrderedOptions = null;
        bestForced = null;
        return true;
      }

      if (mode === "safe" || !bestForced || stepsSinceImprovement >= maxNonImprovingSteps) {
        done = true;
        return false;
      }

      const chosen = bestForced;
      if (chosen.nextActiveCount >= bestRemainingCount) {
        captureBestCheckpointIfNeeded();
      }
      if (!workingXmlDoc || !workingDoc) {
        done = true;
        return false;
      }
      const touched = collectTouchedMeasures(workingDoc, workingNoteByUid, chosen.option);
      const snapshots = snapshotMeasures(touched, workingUidByElement);
      let mutated = false;
      try {
        mutated = applyRepairEditsToDom(
          workingDoc,
          workingNoteByUid,
          chosen.option,
          maxSinglePartStaff
        );
      } catch {
        rollbackMeasures(snapshots, workingDoc.noteElementsByUid, workingUidByElement);
        done = true;
        return false;
      }
      if (!mutated) {
        done = true;
        return false;
      }
      let nextDoc: ScoreDocument;
      try {
        nextDoc = parseMusicXmlFromDoc(workingXmlDoc, xmlDeclaration, {
          ...deps,
          ...singleStaffOpts,
          retainXmlDom: true,
          ownsXmlDoc: false,
        });
      } catch {
        rollbackMeasures(snapshots, workingDoc.noteElementsByUid, workingUidByElement);
        done = true;
        return false;
      }
      const afterSuggestions = analyzeScoreRepairSuggestions(nextDoc.onsetSlices, profile);
      const afterCounts = countSuggestionKeys(afterSuggestions);
      const nextActive = filterActiveSuggestions(afterSuggestions, dismissedKeys);
      const nextSig = buildSuggestionSignature(nextActive);
      appliedInSweep = 0;
      acceptWorkingMutation(
        chosen.key,
        nextDoc,
        afterSuggestions,
        afterCounts,
        nextActive,
        nextSig,
        true,
        false
      );
      return !done;
    }

    const sug = activeSuggestions[scanIdx];
    const key = getScoreRepairSuggestionKey(sug);
    if (!currentOrderedOptions) {
      currentOrderedOptions = orderOptionsForSuggestion(sug, selectedOptionByKey);
      optIdx = 0;
    }

    if (optIdx >= currentOrderedOptions.length) {
      tempSkippedKeys.add(key);
      attemptsByKey.set(key, (attemptsByKey.get(key) ?? 0) + 1);
      scanIdx++;
      optIdx = 0;
      currentOrderedOptions = null;
      return true;
    }

    const currentOptIndex = optIdx++;
    const candidate = currentOrderedOptions[currentOptIndex];
    const trial = evaluateCandidateOnWorkingDom(sug, candidate, true);

    if (trial && trial.resolved) {
      const nextActive = filterActiveSuggestions(trial.afterSuggestions, dismissedKeys);
      const nextSig = buildSuggestionSignature(nextActive);
      if (trial.committed) {
        appliedInSweep++;
        acceptWorkingMutation(
          key,
          trial.nextDoc,
          trial.afterSuggestions,
          trial.afterCounts,
          nextActive,
          nextSig,
          false,
          true
        );
        return !done;
      }
      if (mode === "force-cascade" && !visitedSigs.has(nextSig)) {
        const forced: ForcedCandidate = {
          key,
          option: candidate,
          optionIndex: currentOptIndex,
          nextActiveCount: nextActive.length,
          introducedCount: trial.introduced.length,
          nextSig,
        };
        if (!bestForced || isBetterForcedCandidate(forced, bestForced)) {
          bestForced = forced;
        }
      }
    }

    return true;
  };

  const finish = (): BatchScoreRepairResult => {
    try {
      let result: BatchScoreRepairResult;
      if (bestAppliedCount === 0) {
        result = {
          rawXmlText,
          scoreDoc,
          appliedCount: 0,
          remainingCount: bestRemainingCount,
        };
      } else if (workingMatchesBest && workingXmlDoc && workingDoc) {
        const finalXml = serializeXmlDom(workingXmlDoc, xmlDeclaration, deps);
        workingDoc.rawXmlText = finalXml;
        const finalDoc = workingDoc;
        releaseScoreXmlDom(finalDoc);
        workingDoc = null;
        result = {
          rawXmlText: finalXml,
          scoreDoc: finalDoc,
          appliedCount: bestAppliedCount,
          remainingCount: bestRemainingCount,
        };
      } else {
        result = {
          rawXmlText: bestXmlSnapshot ?? rawXmlText,
          scoreDoc: bestScoreDocSnapshot ?? scoreDoc,
          appliedCount: bestAppliedCount,
          remainingCount: bestRemainingCount,
        };
      }
      onProgress?.({
        mode,
        appliedCount: result.appliedCount,
        remainingCount: result.remainingCount,
      });
      return result;
    } finally {
      dispose();
    }
  };

  return { step, finish, dispose };
}

function defaultYieldToMain(): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
}

/**
 * Applies repair suggestions asynchronously in non-blocking time slices, supporting
 * both zero-regression ("safe") and controlled minimal-risk cascading ("force-cascade")
 * modes with progress updates, cycle prevention, best-so-far rollback, and cancellation.
 */
export async function applyAllScoreRepairsStepped(
  options: SteppedScoreRepairOptions
): Promise<BatchScoreRepairResult> {
  const {
    signal,
    yieldToMain = defaultYieldToMain,
    timeSliceMs = 16,
    ...runnerOptions
  } = options;

  if (signal?.aborted) {
    return {
      rawXmlText: options.rawXmlText,
      scoreDoc: options.scoreDoc,
      appliedCount: 0,
      remainingCount: options.selections.length,
      cancelled: true,
    };
  }

  const runner = createBatchScoreRepairRunner(runnerOptions);
  const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());
  let sliceStart = now();

  try {
    while (runner.step()) {
      if (signal?.aborted) {
        runner.dispose();
        return {
          rawXmlText: options.rawXmlText,
          scoreDoc: options.scoreDoc,
          appliedCount: 0,
          remainingCount: options.selections.length,
          cancelled: true,
        };
      }
      if (now() - sliceStart >= timeSliceMs) {
        await yieldToMain();
        if (signal?.aborted) {
          runner.dispose();
          return {
            rawXmlText: options.rawXmlText,
            scoreDoc: options.scoreDoc,
            appliedCount: 0,
            remainingCount: options.selections.length,
            cancelled: true,
          };
        }
        sliceStart = now();
      }
    }

    return runner.finish();
  } catch (err) {
    runner.dispose();
    throw err;
  }
}

/**
 * Applies all selected (non-dismissed) repair suggestions sequentially, reusing a single
 * working XML DOM with measure-level transactional rollback and serializing once at the end.
 */
export function applyAllScoreRepairsToXml(
  rawXmlText: string,
  scoreDoc: ScoreDocument,
  selections: BatchScoreRepairSelection[],
  profile: HandSpanProfile,
  dismissedRepairIds?: ReadonlySet<string>,
  allInitialSuggestions?: ScoreRepairSuggestion[],
  deps?: XmlDomDeps,
  mode: ScoreRepairBatchMode = "safe"
): BatchScoreRepairResult {
  const runner = createBatchScoreRepairRunner({
    rawXmlText,
    scoreDoc,
    selections,
    profile,
    mode,
    dismissedRepairIds,
    allInitialSuggestions,
    deps,
  });
  try {
    while (runner.step()) {
      // Run synchronously to completion.
    }
    return runner.finish();
  } catch (err) {
    runner.dispose();
    throw err;
  }
}
