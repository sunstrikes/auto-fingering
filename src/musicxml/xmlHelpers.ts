export function findDirectChild(parent: Element, tagName: string): Element | null {
  for (let child = parent.firstElementChild; child; child = child.nextElementSibling) {
    if (child.localName === tagName || child.tagName === tagName) {
      return child;
    }
  }
  return null;
}

export function findDirectChildren(parent: Element, tagName: string): Element[] {
  const result: Element[] = [];
  for (let child = parent.firstElementChild; child; child = child.nextElementSibling) {
    if (child.localName === tagName || child.tagName === tagName) {
      result.push(child);
    }
  }
  return result;
}

export function textOfDirectChild(parent: Element, tagName: string): string | null {
  const child = findDirectChild(parent, tagName);
  return child ? (child.textContent ?? "").trim() : null;
}

export function createNsElement(xmlDoc: Document, tagName: string): Element {
  const ns = xmlDoc.documentElement?.namespaceURI ?? null;
  return xmlDoc.createElementNS(ns, tagName);
}

/**
 * Detaches all root children from a temporary XML Document so its element tree
 * becomes immediately GC-eligible. In jsdom, DOMParser-created Document shells
 * remain referenced by the parent Window/realm, so leaving documentElement
 * attached leaks ~90–170 MB per large score parse.
 */
export function disposeXmlDocument(xmlDoc: Document | null | undefined): void {
  if (!xmlDoc) return;
  try {
    while (xmlDoc.firstChild) {
      xmlDoc.removeChild(xmlDoc.firstChild);
    }
  } catch {
    // Best-effort cleanup for non-standard or frozen documents.
  }
}

export function stripInterTagWhitespace(xmlText: string): string {
  // Preserve comments and CDATA verbatim while dropping formatting whitespace between tags.
  return xmlText.replace(/(<!--[\s\S]*?-->|<!\[CDATA\[[\s\S]*?\]\]>)|>\s+</g, (match, preserved?: string) =>
    preserved ? match : "><"
  );
}

export function findXmlParserError(xmlDoc: Document): Element | null {
  const root = xmlDoc.documentElement;
  if (root && (root.localName === "parsererror" || root.tagName === "parsererror")) {
    return root;
  }
  const matches = xmlDoc.getElementsByTagName("parsererror");
  return matches.length > 0 ? matches[0] : null;
}
