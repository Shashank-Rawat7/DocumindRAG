// How an assistant answer and its citations become displayable pieces. Everything here is pure: no
// React, no fetch, no storage, and it never throws.
//
// The rules are the backend's own (app/rag/chat_citations.py), copied exactly, because the stored
// answer was written under them:
//  - a marker is exactly "[n]": one to three ASCII digits, no leading zero ("[007]" is not one),
//    and "[2020]", "[1, 2]", "[1-3]" and "[a]" are ordinary text;
//  - text inside Markdown code is literal: inline code and fenced blocks, found CommonMark-style
//    (a run of backticks closes at the next run of the SAME length; a run that never closes is
//    plain text and protects nothing);
//  - the backend keeps a marker in the stored text only if a citation with that marker exists, and
//    removes the others. So here a "[n]" outside code becomes a citation marker only when this
//    message has a citation with marker n; any other "[n]" stays plain text.
//
// `marker` and `ordinal` are different numbers and are never mixed up. The marker is the n of "[n]"
// in the text. The ordinal is the citation's place in the message's citation list (the order of
// first appearance) and is the number the source-text endpoint takes. This module only reads both;
// it does no request.

/** The largest marker the backend stores (the database check is 1..999). */
const MAX_MARKER = 999

// One to three ASCII digits between square brackets. A fresh RegExp per call: a shared one with the
// g flag would carry its position from one call to the next.
const markerPattern = () => /\[([0-9]{1,3})\]/g

const isPositiveInteger = (value) => Number.isInteger(value) && value > 0

/**
 * The half-open [start, end) spans of inline code and fenced code in `text`, found the way the
 * backend finds them (CommonMark-style backtick runs).
 * @param {string} text
 * @returns {Array<[number, number]>}
 */
export function codeRegions(text) {
  const regions = []
  const length = text.length
  let index = 0

  while (index < length) {
    if (text[index] !== '`') {
      index += 1
      continue
    }

    let runEnd = index

    while (runEnd < length && text[runEnd] === '`') {
      runEnd += 1
    }

    const runLength = runEnd - index
    let closingEnd = -1
    let cursor = runEnd

    while (cursor < length) {
      if (text[cursor] !== '`') {
        cursor += 1
        continue
      }

      let candidateEnd = cursor

      while (candidateEnd < length && text[candidateEnd] === '`') {
        candidateEnd += 1
      }

      if (candidateEnd - cursor === runLength) {
        closingEnd = candidateEnd
        break
      }

      cursor = candidateEnd
    }

    if (closingEnd === -1) {
      // Nothing closes this run: it is literal text, and the search goes on after it.
      index = runEnd
      continue
    }

    regions.push([index, closingEnd])
    index = closingEnd
  }

  return regions
}

/**
 * A "valid page range" has two positive whole numbers with start <= end (the backend stores both
 * or neither). Anything else gives no page text at all: nothing is guessed.
 * @param {unknown} start
 * @param {unknown} end
 * @returns {string | null}  for example "page 3" or "pages 3-4"
 */
export function pageText(start, end) {
  if (!isPositiveInteger(start) || !isPositiveInteger(end) || start > end) {
    return null
  }

  return start === end ? `page ${start}` : `pages ${start}–${end}`
}

/**
 * The citations of a message that can be used, in ordinal order, each as
 * { ordinal, marker, pages }. A citation is skipped when it is not an object, or its `ordinal` or
 * `marker` is not a positive whole number (a marker also at most 999). Of citations that share a
 * marker the first valid one in the list is used, and a later one that repeats an ordinal already
 * taken is skipped, so every marker and every ordinal appears once. Anything that is not an array
 * counts as no citations. Nothing else of a citation is read: no document id, chunk, offset or hash
 * ever leaves this function.
 * @param {unknown} citations
 * @returns {Array<{ ordinal: number, marker: number, pages: string | null }>}
 */
export function usableCitations(citations) {
  if (!Array.isArray(citations)) {
    return []
  }

  const markers = new Set()
  const ordinals = new Set()
  const usable = []

  for (const citation of citations) {
    if (citation === null || typeof citation !== 'object') {
      continue
    }

    const { ordinal, marker } = citation

    if (
      !isPositiveInteger(ordinal) ||
      !isPositiveInteger(marker) ||
      marker > MAX_MARKER ||
      markers.has(marker) ||
      ordinals.has(ordinal)
    ) {
      continue
    }

    markers.add(marker)
    ordinals.add(ordinal)
    usable.push({ ordinal, marker, pages: pageText(citation.page_start, citation.page_end) })
  }

  return usable.sort((a, b) => a.ordinal - b.ordinal)
}

/**
 * Splits an assistant answer into text and citation markers.
 *
 * `segments` is an ordered list of { type: 'text', text } and { type: 'marker', text, marker,
 * ordinal }; joining every segment's `text` gives back `content` exactly. A marker segment is a
 * "[n]" outside code for which this message has a citation with marker n (every repeat of the same
 * n resolves to the same citation). `sources` lists every usable citation in ordinal order with
 * `referenced` true when some marker segment shows it, and false for a citation whose marker is
 * not in the text outside code (nothing is invented for it).
 * @param {unknown} content
 * @param {unknown} citations
 * @returns {{
 *   segments: Array<{ type: 'text', text: string } |
 *     { type: 'marker', text: string, marker: number, ordinal: number }>,
 *   sources: Array<{ ordinal: number, marker: number, pages: string | null, referenced: boolean }>
 * }}
 */
export function splitAnswerText(content, citations) {
  const text = typeof content === 'string' ? content : ''
  const usable = usableCitations(citations)
  const byMarker = new Map(usable.map((citation) => [citation.marker, citation]))
  const referenced = new Set()
  const segments = []

  if (byMarker.size === 0) {
    if (text !== '') {
      segments.push({ type: 'text', text })
    }

    return { segments, sources: [] }
  }

  const regions = codeRegions(text)
  let region = 0
  let cursor = 0

  for (const match of text.matchAll(markerPattern())) {
    const start = match.index
    const raw = match[1]

    // The regions and the matches both come in increasing order, so one pointer is enough.
    while (region < regions.length && regions[region][1] <= start) {
      region += 1
    }

    if (region < regions.length && start >= regions[region][0]) {
      continue // inside code: literal
    }

    const number = Number(raw)

    // No leading zero ("[007]" is not a marker), and a citation with that marker must exist.
    if (raw !== String(number) || !byMarker.has(number)) {
      continue
    }

    if (start > cursor) {
      segments.push({ type: 'text', text: text.slice(cursor, start) })
    }

    const citation = byMarker.get(number)

    segments.push({
      type: 'marker',
      text: match[0],
      marker: citation.marker,
      ordinal: citation.ordinal,
    })
    referenced.add(number)
    cursor = start + match[0].length
  }

  if (cursor < text.length) {
    segments.push({ type: 'text', text: text.slice(cursor) })
  }

  return {
    segments,
    sources: usable.map((citation) => ({ ...citation, referenced: referenced.has(citation.marker) })),
  }
}

/**
 * Checks the body of a successful citation span response and reduces it to what the page shows.
 *
 * `expected` is the citation that was asked for ({ ordinal, marker }, both positive whole
 * numbers). The body is accepted only if it is an object that says `verified: true`, echoes that
 * same ordinal and marker (so an answer for another citation is never shown under this one), and
 * has a non-blank string `filename` and a non-empty string `text` (the backend guarantees a
 * non-empty span, not one with a visible character, so a whitespace-only passage is shown as it
 * is). Anything else gives null, and the caller shows its "could not be loaded" failure instead
 * of a passage.
 *
 * The result has exactly three fields: `filename` and `text` exactly as sent (both are untrusted
 * document content, to be shown only as plain text), and `pages` from the same rule as the Sources
 * list (null unless both page numbers are valid). No document id, chunk, offset, hash or version
 * is read or returned. It never throws.
 * @param {unknown} data
 * @param {{ ordinal: number, marker: number }} expected
 * @returns {{ filename: string, pages: string | null, text: string } | null}
 */
export function readCitationSpan(data, expected) {
  try {
    if (
      !isPositiveInteger(expected?.ordinal) ||
      !isPositiveInteger(expected?.marker) ||
      data === null ||
      typeof data !== 'object' ||
      Array.isArray(data)
    ) {
      return null
    }

    const { verified, ordinal, marker, filename, text } = data

    if (
      verified !== true ||
      ordinal !== expected.ordinal ||
      marker !== expected.marker ||
      typeof filename !== 'string' ||
      filename.trim() === '' ||
      typeof text !== 'string' ||
      text.length === 0
    ) {
      return null
    }

    return { filename, pages: pageText(data.page_start, data.page_end), text }
  } catch {
    // A body whose properties throw when read (never from JSON.parse, but cheap to be sure).
    return null
  }
}
