// Extract 24-dim D4-symmetric MusicXML score semantics (cols 240..263) + explicit voice IDs
// using src/musicxml/parser.ts and direct XML articulation/key-signature annotations.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { createJiti } from "jiti";
import { JSDOM } from "jsdom";

const { parseMusicXml } = createJiti(import.meta.url)("../../../src/musicxml/parser.ts");
const dom = new JSDOM("");
const { DOMParser, XMLSerializer } = dom.window;

const MAJOR_SCALE_OFFSETS = [0, 2, 4, 5, 7, 9, 11];
function keyScalePcs(fifths) {
  const tonic = (((fifths * 7) % 12) + 12) % 12;
  return new Set(MAJOR_SCALE_OFFSETS.map((d) => (tonic + d) % 12));
}

function serializeSinglePart(doc, scorePartEl, partEl) {
  const cloneDoc = doc.implementation.createDocument(null, "score-partwise", null);
  const root = cloneDoc.documentElement;
  root.setAttribute("version", doc.documentElement.getAttribute("version") ?? "4.0");
  const partList = cloneDoc.createElement("part-list");
  if (scorePartEl) {
    partList.appendChild(cloneDoc.importNode(scorePartEl, true));
  } else {
    const sp = cloneDoc.createElement("score-part");
    sp.setAttribute("id", partEl.getAttribute("id") ?? "P1");
    partList.appendChild(sp);
  }
  root.appendChild(partList);
  root.appendChild(cloneDoc.importNode(partEl, true));
  return new XMLSerializer().serializeToString(cloneDoc);
}

function extractXmlExtraMeta(xmlDoc, noteElementsByUid) {
  // 1. Per-measure key signature fifths (carry forward across measures)
  const fifthsByMeasure = new Map();
  let curFifths = 0;
  let hasKey = false;
  const measures = Array.from(xmlDoc.querySelectorAll("part > measure"));
  for (let mIdx = 0; mIdx < measures.length; mIdx++) {
    const fEl = measures[mIdx].querySelector("attributes > key > fifths");
    if (fEl) {
      const v = Number.parseInt(fEl.textContent?.trim() ?? "", 10);
      if (Number.isFinite(v)) {
        curFifths = Math.max(-7, Math.min(7, v));
        hasKey = true;
      }
    }
    fifthsByMeasure.set(mIdx, curFifths);
  }

  // 2. Per-note staccato / tenuto / accent / explicit accidental
  const articByUid = new Map();
  let anyArtic = false;
  for (const [uid, el] of noteElementsByUid.entries()) {
    const stacc = Boolean(el.querySelector("notations > articulations > staccato, notations > articulations > staccatissimo"));
    const tenAcc = Boolean(
      el.querySelector("notations > articulations > tenuto, notations > articulations > accent, notations > articulations > strong-accent")
    );
    const hasAcc = Boolean(el.querySelector("accidental"));
    if (stacc || tenAcc) anyArtic = true;
    articByUid.set(uid, { stacc, tenAcc, hasAcc });
  }
  return { fifthsByMeasure, hasKey, articByUid, anyArtic };
}

export function extractSemanticsFromXml(id, xmlText) {
  const doc = new DOMParser().parseFromString(xmlText, "application/xml");
  if (doc.querySelector("parsererror")) return [];

  const scoreParts = new Map();
  for (const sp of Array.from(doc.querySelectorAll("part-list > score-part"))) {
    const pid = sp.getAttribute("id");
    if (pid) scoreParts.set(pid, sp);
  }
  const parts = Array.from(doc.querySelectorAll("score-partwise > part"));
  const out = [];

  for (let pIdx = 0; pIdx < parts.length; pIdx++) {
    const partEl = parts[pIdx];
    const partId = partEl.getAttribute("id") || `P${pIdx + 1}`;
    const spEl = scoreParts.get(partId);
    const singleXml = parts.length === 1 ? xmlText : serializeSinglePart(doc, spEl, partEl);
    let parsed;
    try {
      parsed = parseMusicXml(singleXml, { DOMParser, retainXmlDom: true });
    } catch {
      continue;
    }
    const { noteEvents, ticksPerQuarter, measureTimelines, slurSpans, pedalIntervals } = parsed;
    if (!noteEvents.length || !(ticksPerQuarter > 0)) continue;

    const { fifthsByMeasure, articByUid, anyArtic } = extractXmlExtraMeta(
      parsed.xmlDoc,
      parsed.noteElementsByUid
    );

    const tlByMeasure = new Map();
    for (const tl of measureTimelines ?? []) {
      tlByMeasure.set(tl.measureIndex, tl);
    }

    // Build grace-prefix set: any non-grace note immediately following a grace note on same hand at same tick
    const graceTicksByHand = { RH: new Set(), LH: new Set() };
    for (const n of noteEvents) {
      if (n.isGrace && (n.hand === "RH" || n.hand === "LH")) {
        graceTicksByHand[n.hand].add(n.onsetTick);
      }
    }

    // Slur lookup per hand
    const slursByHand = { RH: [], LH: [] };
    for (const sp of slurSpans ?? []) {
      if (sp.hand === "RH" || sp.hand === "LH") {
        slursByHand[sp.hand].push(sp);
      }
    }
    const pedals = pedalIntervals ?? [];
    const hasMarkup = Boolean(anyArtic || (slurSpans && slurSpans.length > 0) || pedals.length > 0);

    const ends = new Map();
    for (const note of noteEvents) {
      const uid = note.tieChainRootUid ?? note.noteUid;
      ends.set(uid, Math.max(ends.get(uid) ?? 0, note.onsetTick + note.durationTick));
    }

    for (const hand of ["RH", "LH"]) {
      const kept = [];
      for (const n of noteEvents) {
        if (n.hand !== hand || n.isTieStop || n.isGrace || n.durationTick <= 0) continue;
        if (n.midi < 21 || n.midi > 108) continue;
        const duration = (ends.get(n.noteUid) ?? (n.onsetTick + n.durationTick)) - n.onsetTick;
        if (!(duration > 0)) continue;
        const last = kept.at(-1);
        if (last && last.tick === n.onsetTick && last.midi === n.midi) {
          last.dur = Math.max(last.dur, duration);
        } else {
          kept.push({
            uid: n.noteUid,
            tick: n.onsetTick,
            dur: duration,
            midi: n.midi,
            measureIndex: n.measureIndex,
            voice: String(n.voice || "1"),
            isArp: Boolean(n.isArpeggiated),
          });
        }
      }
      if (!kept.length) continue;

      // Map distinct voice strings to 1..V and identify outer vs inner voice per measure
      const voiceToInt = new Map();
      let nextVid = 1;
      for (const k of kept) {
        if (!voiceToInt.has(k.voice)) voiceToInt.set(k.voice, nextVid++);
      }
      const measVoiceMidis = new Map();
      for (const k of kept) {
        let mv = measVoiceMidis.get(k.measureIndex);
        if (!mv) {
          mv = new Map();
          measVoiceMidis.set(k.measureIndex, mv);
        }
        let arr = mv.get(k.voice);
        if (!arr) {
          arr = [];
          mv.set(k.voice, arr);
        }
        arr.push(k.midi);
      }
      const outerVoiceByMeas = new Map();
      for (const [mIdx, mv] of measVoiceMidis.entries()) {
        if (mv.size < 2) continue;
        let bestV = null;
        let bestVal = hand === "RH" ? -Infinity : Infinity;
        for (const [vStr, ms] of mv.entries()) {
          const avg = ms.reduce((a, b) => a + b, 0) / ms.length;
          if ((hand === "RH" && avg > bestVal) || (hand === "LH" && avg < bestVal)) {
            bestVal = avg;
            bestV = vStr;
          }
        }
        outerVoiceByMeas.set(mIdx, bestV);
      }

      const handSlurs = slursByHand[hand];
      const notes = [];
      const sem = [];
      const voiceIds = [];
      for (let i = 0; i < kept.length; i++) {
        const k = kept[i];
        notes.push([k.tick, k.dur, k.midi]);
        voiceIds.push(voiceToInt.get(k.voice) ?? 1);

        // 0..7: Meter & Beat hierarchy
        const tl = tlByMeasure.get(k.measureIndex);
        let phiBar = 0, phiBeat = 0, isDown = 0, isSec = 0, isTern = 0, isAnac = 0;
        if (tl && tl.nominalDurationTick > 0) {
          const beats = Math.max(1, tl.beats || 4);
          const beatType = Math.max(1, tl.beatType || 4);
          const mLen = Math.max(1, tl.endTick - tl.startTick);
          isAnac = mLen < tl.nominalDurationTick - 1 ? 1 : 0;
          const relTick = isAnac
            ? (tl.nominalDurationTick - mLen) + (k.tick - tl.startTick)
            : (k.tick - tl.startTick);
          phiBar = ((relTick / tl.nominalDurationTick) % 1 + 1) % 1;
          const isCompound = beatType === 8 && (beats === 6 || beats === 9 || beats === 12);
          const beatTicks = isCompound
            ? (ticksPerQuarter * 1.5)
            : (ticksPerQuarter * (4 / beatType));
          if (beatTicks > 0) {
            phiBeat = ((relTick / beatTicks) % 1 + 1) % 1;
          }
          isDown = Math.abs(phiBar) < 1e-3 || Math.abs(phiBar - 1) < 1e-3 ? 1 : 0;
          if (!isDown) {
            if (beats === 4 || beats === 2 || beats === 6 || beats === 12) {
              if (Math.abs(phiBar - 0.5) < 1e-3) isSec = 1;
            } else if (beats === 9) {
              if (Math.abs(phiBar - 1 / 3) < 1e-3 || Math.abs(phiBar - 2 / 3) < 1e-3) isSec = 1;
            }
          }
          const frac3 = (phiBeat * 3) % 1;
          const isTripletPos = Math.abs(phiBeat - 1 / 3) < 0.03 || Math.abs(phiBeat - 2 / 3) < 0.03 || (frac3 < 0.03 && phiBeat > 0.05);
          isTern = (isCompound || beats === 3 || isTripletPos) ? 1 : 0;
        }

        // 8..15: Slur, articulation, pedal
        let inSlur = 0, slurStart = 0, slurEnd = 0;
        for (const sp of handSlurs) {
          if (k.tick >= sp.startTick && k.tick <= sp.endTick) {
            inSlur = 1;
            if (k.tick === sp.startTick) slurStart = 1;
            if (k.tick === sp.endTick) slurEnd = 1;
          }
        }
        const art = articByUid.get(k.uid);
        const isStacc = art?.stacc ? 1 : 0;
        const isTenAcc = art?.tenAcc ? 1 : 0;
        let pedAct = 0, pedChg = 0;
        for (const p of pedals) {
          if (k.tick >= p.startTick && k.tick < p.endTick) {
            pedAct = 1;
            if (Math.abs(k.tick - p.startTick) <= 2) pedChg = 1;
            break;
          }
        }

        // 16..23: Explicit voice, grace, arpeggio, key terrain
        const outerV = outerVoiceByMeas.get(k.measureIndex);
        const isOuter = outerV !== undefined ? (k.voice === outerV ? 1 : 0) : 0;
        const isInner = outerV !== undefined ? (k.voice !== outerV ? 1 : 0) : 0;
        const prevSameV = i > 0 && kept[i - 1].voice === k.voice ? 1 : 0;
        const nextSameV = i + 1 < kept.length && kept[i + 1].voice === k.voice ? 1 : 0;
        const hasGrace = graceTicksByHand[hand].has(k.tick) ? 1 : 0;
        const isArp = k.isArp ? 1 : 0;

        const fifths = fifthsByMeasure.get(k.measureIndex) ?? 0;
        const scaleSet = keyScalePcs(fifths);
        const inScale = scaleSet.has(k.midi % 12) ? 1 : 0;
        const isAcc = (!inScale || Boolean(art?.hasAcc)) ? 1 : 0;

        sem.push([
          +Math.sin(2 * Math.PI * phiBar).toFixed(4),
          +Math.cos(2 * Math.PI * phiBar).toFixed(4),
          +Math.sin(2 * Math.PI * phiBeat).toFixed(4),
          +Math.cos(2 * Math.PI * phiBeat).toFixed(4),
          isDown,
          isSec,
          isTern,
          isAnac,
          inSlur,
          slurStart,
          slurEnd,
          isStacc,
          isTenAcc,
          pedAct,
          pedChg,
          hasMarkup ? 1 : 0,
          isOuter,
          isInner,
          prevSameV,
          nextSameV,
          hasGrace,
          isArp,
          inScale,
          isAcc,
        ]);
      }

      out.push({
        id,
        partId,
        hand,
        sec: 0.5 / ticksPerQuarter,
        notes,
        sem,
        voiceIds,
      });
    }
    try {
      parsed.xmlDoc?.documentElement?.remove();
    } catch {
      /* ignore */
    }
  }
  return out;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const items = JSON.parse(readFileSync(0, "utf8"));
  for (const item of items) {
    try {
      const xml = readFileSync(item.path, "utf8");
      const hands = extractSemanticsFromXml(item.id, xml);
      if (hands.length > 0) {
        console.log(JSON.stringify({ id: item.id, hands }));
      }
    } catch {
      // Skip malformed XML
    }
  }
}
