import type { Finger, NoteEvent } from "../domain/types";
import type { WriteFingeringsOptions } from "./writer";

const POST_NOTATIONS_TAGS = new Set(["lyric", "play", "listen"]);

interface XmlTagInfo {
  start: number;
  end: number; // exclusive
  kind: "open" | "close" | "self" | "other";
  rawName: string;
  localName: string;
  prefix: string;
  attrSlice: string;
}

function splitTagName(rawName: string): { prefix: string; localName: string } {
  const colon = rawName.indexOf(":");
  if (colon < 0) return { prefix: "", localName: rawName };
  return { prefix: rawName.slice(0, colon + 1), localName: rawName.slice(colon + 1) };
}

/** Finds the index right after the closing `>` of a tag, respecting quoted attribute values. */
function findTagEnd(xml: string, start: number): number {
  const len = xml.length;
  let quote = 0;
  for (let i = start + 1; i < len; i++) {
    const ch = xml.charCodeAt(i);
    if (quote !== 0) {
      if (ch === quote) quote = 0;
    } else if (ch === 34 /* " */ || ch === 39 /* ' */) {
      quote = ch;
    } else if (ch === 62 /* > */) {
      return i + 1;
    }
  }
  return -1;
}

/** Reads the next XML tag or comment/PI/CDATA/DOCTYPE token starting at or after `from`. */
function nextXmlToken(xml: string, from: number): XmlTagInfo | null {
  const len = xml.length;
  const lt = xml.indexOf("<", from);
  if (lt < 0) return null;

  if (xml.startsWith("<!--", lt)) {
    const end = xml.indexOf("-->", lt + 4);
    if (end < 0) return null;
    return { start: lt, end: end + 3, kind: "other", rawName: "", localName: "", prefix: "", attrSlice: "" };
  }
  if (xml.startsWith("<![CDATA[", lt)) {
    const end = xml.indexOf("]]>", lt + 9);
    if (end < 0) return null;
    return { start: lt, end: end + 3, kind: "other", rawName: "", localName: "", prefix: "", attrSlice: "" };
  }
  if (xml.startsWith("<?", lt)) {
    const end = xml.indexOf("?>", lt + 2);
    if (end < 0) return null;
    return { start: lt, end: end + 2, kind: "other", rawName: "", localName: "", prefix: "", attrSlice: "" };
  }
  if (xml.startsWith("<!", lt)) {
    // Handle DOCTYPE with optional internal subset `[ ... ]`.
    let bracketDepth = 0;
    let quote = 0;
    for (let i = lt + 2; i < len; i++) {
      const ch = xml.charCodeAt(i);
      if (quote !== 0) {
        if (ch === quote) quote = 0;
      } else if (ch === 34 || ch === 39) {
        quote = ch;
      } else if (ch === 91 /* [ */) {
        bracketDepth++;
      } else if (ch === 93 /* ] */) {
        if (bracketDepth > 0) bracketDepth--;
      } else if (ch === 62 /* > */ && bracketDepth === 0) {
        return { start: lt, end: i + 1, kind: "other", rawName: "", localName: "", prefix: "", attrSlice: "" };
      }
    }
    return null;
  }

  const end = findTagEnd(xml, lt);
  if (end < 0) return null;

  const isClose = xml.charCodeAt(lt + 1) === 47; // '/'
  const isSelf = !isClose && xml.charCodeAt(end - 2) === 47; // '/'
  const nameStart = isClose ? lt + 2 : lt + 1;
  const contentEnd = isSelf ? end - 2 : end - 1;
  let nameEnd = nameStart;
  while (nameEnd < contentEnd) {
    const ch = xml.charCodeAt(nameEnd);
    if (ch <= 32 || ch === 47 || ch === 62) break;
    nameEnd++;
  }
  const rawName = xml.slice(nameStart, nameEnd);
  const { prefix, localName } = splitTagName(rawName);
  const attrSlice = isClose ? "" : xml.slice(nameEnd, contentEnd);
  return {
    start: lt,
    end,
    kind: isClose ? "close" : isSelf ? "self" : "open",
    rawName,
    localName,
    prefix,
    attrSlice,
  };
}

function getAttrValue(attrSlice: string, name: string): string | null {
  if (!attrSlice) return null;
  const re = new RegExp(`(?:^|\\s)${name}\\s*=\\s*(?:"([^"]*)"|'([^']*)')`);
  const match = re.exec(attrSlice);
  return match ? (match[1] ?? match[2] ?? "") : null;
}

function hasAttr(attrSlice: string, name: string): boolean {
  if (!attrSlice) return false;
  const re = new RegExp(`(?:^|\\s)${name}\\s*=`);
  return re.test(attrSlice);
}

interface TextEdit {
  start: number;
  end: number;
  replacement: string;
}

interface DirectChildSpan {
  open: XmlTagInfo;
  closeStart: number; // start of </tag>, or open.start for self-closing
  end: number; // end of </tag> or />
}

/** Finds matching closing tag for an `open` token (returns closeStart & end). */
function findElementEnd(xml: string, open: XmlTagInfo): { closeStart: number; end: number } | null {
  if (open.kind === "self") {
    return { closeStart: open.start, end: open.end };
  }
  let depth = 1;
  let pos = open.end;
  while (pos < xml.length) {
    const tok = nextXmlToken(xml, pos);
    if (!tok) return null;
    pos = tok.end;
    if (tok.kind === "open" && tok.localName === open.localName) {
      depth++;
    } else if (tok.kind === "close" && tok.localName === open.localName) {
      depth--;
      if (depth === 0) return { closeStart: tok.start, end: tok.end };
    }
  }
  return null;
}

function buildNoteFingeringEdit(
  xml: string,
  noteOpen: XmlTagInfo,
  noteCloseStart: number,
  finger: Finger,
  placement: "above" | "below"
): TextEdit | null {
  const prefix = noteOpen.prefix;
  let firstNotations: DirectChildSpan | null = null;
  let postNotationsStart = -1;
  let pos = noteOpen.end;
  let depth = 0;

  while (pos < noteCloseStart) {
    const tok = nextXmlToken(xml, pos);
    if (!tok || tok.end > noteCloseStart) break;
    pos = tok.end;

    if (depth === 0) {
      if (tok.kind === "open" || tok.kind === "self") {
        if (!firstNotations && tok.localName === "notations") {
          const span = findElementEnd(xml, tok);
          if (!span) return null;
          firstNotations = { open: tok, closeStart: span.closeStart, end: span.end };
          pos = span.end;
          continue;
        }
        if (postNotationsStart < 0 && POST_NOTATIONS_TAGS.has(tok.localName)) {
          postNotationsStart = tok.start;
        }
        if (tok.kind === "open") depth++;
      }
    } else if (tok.kind === "open") {
      depth++;
    } else if (tok.kind === "close") {
      depth--;
    }
  }

  const fingeringMarkup = `<${prefix}fingering placement="${placement}">${finger}</${prefix}fingering>`;

  if (!firstNotations) {
    const insertAt = postNotationsStart >= 0 ? postNotationsStart : noteCloseStart;
    return {
      start: insertAt,
      end: insertAt,
      replacement: `<${prefix}notations><${prefix}technical>${fingeringMarkup}</${prefix}technical></${prefix}notations>`,
    };
  }

  // Self-closing <notations .../>
  if (firstNotations.open.kind === "self") {
    const attrs = firstNotations.open.attrSlice;
    const rawName = firstNotations.open.rawName;
    return {
      start: firstNotations.open.start,
      end: firstNotations.open.end,
      replacement: `<${rawName}${attrs}><${prefix}technical>${fingeringMarkup}</${prefix}technical></${rawName}>`,
    };
  }

  // Search direct <technical> child of first <notations>
  let firstTechnical: DirectChildSpan | null = null;
  pos = firstNotations.open.end;
  depth = 0;
  while (pos < firstNotations.closeStart) {
    const tok = nextXmlToken(xml, pos);
    if (!tok || tok.end > firstNotations.closeStart) break;
    pos = tok.end;
    if (depth === 0 && (tok.kind === "open" || tok.kind === "self")) {
      if (tok.localName === "technical") {
        const span = findElementEnd(xml, tok);
        if (!span) return null;
        firstTechnical = { open: tok, closeStart: span.closeStart, end: span.end };
        break;
      }
      if (tok.kind === "open") depth++;
    } else if (tok.kind === "open") {
      depth++;
    } else if (tok.kind === "close") {
      depth--;
    }
  }

  if (!firstTechnical) {
    return {
      start: firstNotations.closeStart,
      end: firstNotations.closeStart,
      replacement: `<${prefix}technical>${fingeringMarkup}</${prefix}technical>`,
    };
  }

  if (firstTechnical.open.kind === "self") {
    const attrs = firstTechnical.open.attrSlice;
    const rawName = firstTechnical.open.rawName;
    return {
      start: firstTechnical.open.start,
      end: firstTechnical.open.end,
      replacement: `<${rawName}${attrs}>${fingeringMarkup}</${rawName}>`,
    };
  }

  // Search direct primary <fingering> child of first <technical>
  let primaryFingering: DirectChildSpan | null = null;
  pos = firstTechnical.open.end;
  depth = 0;
  while (pos < firstTechnical.closeStart) {
    const tok = nextXmlToken(xml, pos);
    if (!tok || tok.end > firstTechnical.closeStart) break;
    pos = tok.end;
    if (depth === 0 && (tok.kind === "open" || tok.kind === "self")) {
      if (
        tok.localName === "fingering" &&
        getAttrValue(tok.attrSlice, "alternate") !== "yes" &&
        getAttrValue(tok.attrSlice, "substitution") !== "yes"
      ) {
        const span = findElementEnd(xml, tok);
        if (!span) return null;
        primaryFingering = { open: tok, closeStart: span.closeStart, end: span.end };
        break;
      }
      if (tok.kind === "open") depth++;
    } else if (tok.kind === "open") {
      depth++;
    } else if (tok.kind === "close") {
      depth--;
    }
  }

  if (!primaryFingering) {
    return {
      start: firstTechnical.closeStart,
      end: firstTechnical.closeStart,
      replacement: fingeringMarkup,
    };
  }

  const fOpen = primaryFingering.open;
  const attrs = hasAttr(fOpen.attrSlice, "placement")
    ? fOpen.attrSlice
    : `${fOpen.attrSlice} placement="${placement}"`;
  return {
    start: fOpen.start,
    end: primaryFingering.end,
    replacement: `<${fOpen.rawName}${attrs}>${finger}</${fOpen.rawName}>`,
  };
}

/**
 * Single-pass, zero-DOM MusicXML `<fingering>` patcher matching `parseMusicXml`'s exact
 * `noteUid` enumeration order and `applyFingeringsToDom`'s XSD placement rules.
 *
 * Returns `null` if the XML structure is unexpected or unsupported so callers can fall back
 * cleanly to the DOM-based writer.
 */
export function patchFingeringsInXml(
  rawXmlText: string,
  noteEvents: readonly NoteEvent[],
  fingerByNoteUid: Record<string, Finger>,
  options?: WriteFingeringsOptions
): string | null {
  const ignoreExisting = Boolean(options?.ignoreExistingFingerings);
  const forceWriteNoteUids = options?.forceWriteNoteUids;

  // Build quick lookup of notes that actually need a patch.
  const targetByUid = new Map<string, { finger: Finger; placement: "above" | "below" }>();
  for (let i = 0; i < noteEvents.length; i++) {
    const event = noteEvents[i];
    if (event.isTieStop) continue;
    const finger = fingerByNoteUid[event.noteUid];
    if (!finger) continue;
    const isForced = forceWriteNoteUids?.has(event.noteUid) ?? false;
    if (!ignoreExisting && event.anchorRawPreserved && !isForced) {
      // Raw XML already holds the exact original <fingering> node verbatim.
      continue;
    }
    targetByUid.set(event.noteUid, {
      finger,
      placement: event.hand === "LH" ? "below" : "above",
    });
  }

  if (targetByUid.size === 0) {
    return rawXmlText;
  }

  const edits: TextEdit[] = [];
  let pos = 0;
  let rootDepth = 0;
  let inRoot = false;
  let inPart = false;
  let partIndex = -1;
  let partId = "";
  let inMeasure = false;
  let measureIndex = -1;
  let noteSeq = 0;
  let sawScorePartwise = false;

  while (pos < rawXmlText.length) {
    const tok = nextXmlToken(rawXmlText, pos);
    if (!tok) break;
    pos = tok.end;

    if (tok.kind === "other") continue;

    if (!inRoot) {
      if (tok.kind === "open" || tok.kind === "self") {
        if (tok.localName !== "score-partwise") {
          return null;
        }
        sawScorePartwise = true;
        if (tok.kind === "open") {
          inRoot = true;
          rootDepth = 1;
        }
      }
      continue;
    }

    if (rootDepth === 1) {
      if (tok.kind === "close" && tok.localName === "score-partwise") {
        break;
      }
      if (tok.kind === "open" && tok.localName === "part") {
        inPart = true;
        partIndex++;
        partId = getAttrValue(tok.attrSlice, "id") ?? `P${partIndex + 1}`;
        measureIndex = -1;
        rootDepth = 2;
        continue;
      }
      if (tok.kind === "open") rootDepth++;
      continue;
    }

    if (inPart && rootDepth === 2) {
      if (tok.kind === "close" && tok.localName === "part") {
        inPart = false;
        rootDepth = 1;
        continue;
      }
      if (tok.kind === "open" && tok.localName === "measure") {
        inMeasure = true;
        measureIndex++;
        rootDepth = 3;
        continue;
      }
      if (tok.kind === "open") rootDepth++;
      continue;
    }

    if (inMeasure && rootDepth === 3) {
      if (tok.kind === "close" && tok.localName === "measure") {
        inMeasure = false;
        rootDepth = 2;
        continue;
      }
      if (tok.kind === "open" && tok.localName === "note") {
        const noteSpan = findElementEnd(rawXmlText, tok);
        if (!noteSpan) return null;

        // Inspect direct children to check <rest> / <pitch> just like parseMusicXml.
        let hasRest = false;
        let hasPitch = false;
        let scan = tok.end;
        let d = 0;
        while (scan < noteSpan.closeStart) {
          const childTok = nextXmlToken(rawXmlText, scan);
          if (!childTok || childTok.end > noteSpan.closeStart) break;
          scan = childTok.end;
          if (d === 0 && (childTok.kind === "open" || childTok.kind === "self")) {
            if (childTok.localName === "rest") hasRest = true;
            else if (childTok.localName === "pitch") hasPitch = true;
            if (childTok.kind === "open") d++;
          } else if (childTok.kind === "open") {
            d++;
          } else if (childTok.kind === "close") {
            d--;
          }
        }

        if (!hasRest && hasPitch) {
          const noteUid = `${partId}-m${measureIndex}-n${noteSeq++}`;
          const target = targetByUid.get(noteUid);
          if (target) {
            const edit = buildNoteFingeringEdit(
              rawXmlText,
              tok,
              noteSpan.closeStart,
              target.finger,
              target.placement
            );
            if (!edit) return null;
            edits.push(edit);
            targetByUid.delete(noteUid);
          }
        }

        pos = noteSpan.end;
        continue;
      }
      if (tok.kind === "open") rootDepth++;
      continue;
    }

    if (tok.kind === "open") rootDepth++;
    else if (tok.kind === "close") rootDepth--;
  }

  if (!sawScorePartwise || targetByUid.size > 0) {
    return null;
  }

  if (edits.length === 0) {
    return rawXmlText;
  }

  // Assemble output in one linear pass.
  const chunks: string[] = [];
  let cursor = 0;
  for (let i = 0; i < edits.length; i++) {
    const edit = edits[i];
    if (edit.start > cursor) {
      chunks.push(rawXmlText.slice(cursor, edit.start));
    }
    chunks.push(edit.replacement);
    cursor = edit.end;
  }
  if (cursor < rawXmlText.length) {
    chunks.push(rawXmlText.slice(cursor));
  }
  return chunks.join("");
}
