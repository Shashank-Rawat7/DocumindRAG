// The pure rules that turn an assistant answer and its citations into pieces: the backend's marker
// and code rules, marker versus ordinal, and malformed data. No React and no network here.
import { describe, expect, it } from 'vitest'

// The decision table the backend scanner is tested against too (tests/test_chat_citations.py).
import parity from './test/citation_parity_cases.json'
import { codeRegions, pageText, readCitationSpan, splitAnswerText, usableCitations } from './citationText'

// A citation in the shape the backend sends (all eleven fields).
const cite = (ordinal, marker, extra = {}) => ({
  ordinal,
  marker,
  document_id: 70 + ordinal,
  chunk_index: 3,
  start_offset: 0,
  end_offset: 5,
  page_start: null,
  page_end: null,
  span_sha256: 'a'.repeat(64),
  source_version: 1,
  source_sha256: 'b'.repeat(64),
  ...extra,
})

const joined = (parts) => parts.segments.map((segment) => segment.text).join('')
const markers = (parts) => parts.segments.filter((segment) => segment.type === 'marker')

describe('pageText', () => {
  it('names one page or a range', () => {
    expect(pageText(4, 4)).toBe('page 4')
    expect(pageText(3, 4)).toBe('pages 3–4')
  })

  it.each([
    [null, null],
    [3, null],
    [null, 4],
    [0, 4],
    [3, 0],
    [-1, 4],
    [4, 3],
    [1.5, 2],
    ['3', '4'],
    [undefined, undefined],
  ])('gives nothing for %s and %s', (start, end) => {
    expect(pageText(start, end)).toBeNull()
  })
})

describe('codeRegions', () => {
  it('finds inline code and a fenced block', () => {
    expect(codeRegions('a `b` c')).toEqual([[2, 5]])
    expect(codeRegions('x\n```\ncode\n```\ny')).toEqual([[2, 14]])
  })

  it('closes a run only at a run of the same length', () => {
    const text = '``a ` b``'
    expect(codeRegions(text)).toEqual([[0, text.length]])
  })

  it('treats an unclosed run as plain text', () => {
    expect(codeRegions('a ` b')).toEqual([])
  })

  it('protects everything after an unclosed fence', () => {
    expect(codeRegions('```\nnever closed\n')).toEqual([[0, 17]])
  })

  it('stops a region before the final line break', () => {
    expect(codeRegions('a\n\n    b\n    c\n')).toEqual([
      [3, 8],
      [9, 14],
    ])
    expect(codeRegions('> ```\n> a\nb')).toEqual([[0, 9]])
  })

  it('treats a heading as a block of its own', () => {
    expect(codeRegions('# a `b\nc `d')).toEqual([])
    expect(codeRegions('# use `x`\nplain')).toEqual([[6, 9]])
  })

  it('finds tilde fences and indented code', () => {
    expect(codeRegions('~~~\n[1]\n~~~')).toEqual([[0, 11]])
    expect(codeRegions('    [1]')).toEqual([[0, 7]])
  })

  it('gives the same regions on repeated calls (no shared regular-expression state)', () => {
    const text = '- ```\n  a\n  ```\n`b`'
    expect(codeRegions(text)).toEqual(codeRegions(text))
  })

  it('finds nothing in plain text, or in nothing', () => {
    expect(codeRegions('plain [1]')).toEqual([])
    expect(codeRegions('')).toEqual([])
  })
})

describe('usableCitations', () => {
  it('lists citations by ordinal, whatever order they arrive in', () => {
    expect(usableCitations([cite(2, 1), cite(1, 2)]).map((c) => [c.ordinal, c.marker])).toEqual([
      [1, 2],
      [2, 1],
    ])
  })

  it('treats anything that is not an array as no citations', () => {
    for (const value of [undefined, null, 'x', 7, {}, { 0: cite(1, 1) }]) {
      expect(usableCitations(value)).toEqual([])
    }
  })

  it('skips invalid items and keeps the valid ones', () => {
    const list = [
      null,
      undefined,
      'text',
      7,
      [],
      {},
      cite(0, 1),
      cite(1, 0),
      cite(-1, 2),
      cite(1.5, 3),
      cite('1', 4),
      cite(5, 1000),
      cite(6, 'x'),
      cite(9, 9),
    ]
    expect(usableCitations(list)).toEqual([{ ordinal: 9, marker: 9, pages: null }])
  })

  it('accepts marker 999 and refuses 1000', () => {
    expect(usableCitations([cite(1, 999)])).toHaveLength(1)
    expect(usableCitations([cite(1, 1000)])).toHaveLength(0)
  })

  it('uses the first valid citation for a marker, and skips a repeated ordinal', () => {
    const list = [cite(1, 5, { page_start: 1, page_end: 1 }), cite(2, 5), cite(1, 6)]
    expect(usableCitations(list)).toEqual([{ ordinal: 1, marker: 5, pages: 'page 1' }])
  })

  it('does not let an invalid first citation block a later valid one for the same marker', () => {
    expect(usableCitations([cite(0, 5), cite(2, 5)])).toEqual([{ ordinal: 2, marker: 5, pages: null }])
  })

  it('shows pages only for a valid range', () => {
    const list = [
      cite(1, 1, { page_start: 2, page_end: 3 }),
      cite(2, 2, { page_start: 2, page_end: null }),
      cite(3, 3, { page_start: 5, page_end: 4 }),
    ]
    expect(usableCitations(list).map((c) => c.pages)).toEqual(['pages 2–3', null, null])
  })

  it('passes on nothing but ordinal, marker and pages', () => {
    const [only] = usableCitations([cite(1, 1)])
    expect(Object.keys(only).sort()).toEqual(['marker', 'ordinal', 'pages'])
    expect(JSON.stringify(usableCitations([cite(1, 1)]))).not.toMatch(/a{64}|b{64}|document|chunk/)
  })

  it('does not throw on hostile objects', () => {
    const hostile = { get ordinal() { return 1 }, get marker() { return 1 } }
    expect(() => usableCitations([hostile, Object.create(null)])).not.toThrow()
  })
})

describe('splitAnswerText', () => {
  it('with no citations, the text is one piece and nothing is listed', () => {
    const parts = splitAnswerText('See [1] here.', [])
    expect(parts.segments).toEqual([{ type: 'text', text: 'See [1] here.' }])
    expect(parts.sources).toEqual([])
  })

  it('gives no pieces for empty or non-string content', () => {
    for (const value of [undefined, null, 5, {}, '']) {
      expect(splitAnswerText(value, [cite(1, 1)]).segments).toEqual([])
      expect(splitAnswerText(value, [])).toEqual({ segments: [], sources: [] })
    }
  })

  it('marks one citation', () => {
    const parts = splitAnswerText('A fact [1].', [cite(1, 1)])
    expect(parts.segments).toEqual([
      { type: 'text', text: 'A fact ' },
      { type: 'marker', text: '[1]', marker: 1, ordinal: 1 },
      { type: 'text', text: '.' },
    ])
    expect(parts.sources).toEqual([{ ordinal: 1, marker: 1, pages: null, referenced: true }])
  })

  it('marks several citations, back to back too', () => {
    const parts = splitAnswerText('[1][2] and [3]', [cite(1, 1), cite(2, 2), cite(3, 3)])
    expect(markers(parts).map((m) => m.text)).toEqual(['[1]', '[2]', '[3]'])
    expect(joined(parts)).toBe('[1][2] and [3]')
  })

  it('keeps marker and ordinal apart', () => {
    const text = 'b [2] then a [1] and [2] again [1][3]'
    const parts = splitAnswerText(text, [cite(1, 2), cite(2, 1), cite(3, 3)])
    expect(markers(parts).map((m) => [m.marker, m.ordinal])).toEqual([
      [2, 1],
      [1, 2],
      [2, 1],
      [1, 2],
      [3, 3],
    ])
    expect(parts.sources.map((s) => [s.marker, s.ordinal])).toEqual([
      [2, 1],
      [1, 2],
      [3, 3],
    ])
    expect(joined(parts)).toBe(text)
  })

  it('resolves every repeat of a marker to the same citation', () => {
    const parts = splitAnswerText('[7] x [7] y [7]', [cite(1, 7)])
    const found = markers(parts)
    expect(found).toHaveLength(3)
    expect(new Set(found.map((m) => m.ordinal))).toEqual(new Set([1]))
    expect(parts.sources).toHaveLength(1)
  })

  it('leaves a marker with no citation as plain text', () => {
    const parts = splitAnswerText('One [1] and two [2].', [cite(1, 1)])
    expect(markers(parts).map((m) => m.text)).toEqual(['[1]'])
    expect(joined(parts)).toBe('One [1] and two [2].')
  })

  it('lists a citation with no marker in the text as not referenced', () => {
    const parts = splitAnswerText('No markers here.', [cite(1, 4)])
    expect(markers(parts)).toEqual([])
    expect(parts.segments).toEqual([{ type: 'text', text: 'No markers here.' }])
    expect(parts.sources).toEqual([{ ordinal: 1, marker: 4, pages: null, referenced: false }])
  })

  it('does not count a marker inside code as a reference', () => {
    const parts = splitAnswerText('Use `[1]` only.', [cite(1, 1)])
    expect(markers(parts)).toEqual([])
    expect(parts.sources[0].referenced).toBe(false)
  })

  it('ignores markers in inline code and fenced blocks but not outside them', () => {
    const text = 'a [1] `[1]` b [1]\n```\n[1]\n```\nc [1]'
    const parts = splitAnswerText(text, [cite(1, 1)])
    expect(markers(parts)).toHaveLength(3)
    expect(joined(parts)).toBe(text)
  })

  it('lets a longer fence contain a shorter run', () => {
    const text = '````\n``` [1]\n````\n[1]'
    const parts = splitAnswerText(text, [cite(1, 1)])
    expect(markers(parts)).toHaveLength(1)
    expect(parts.segments.at(-1)).toMatchObject({ type: 'marker' })
  })

  it('treats an unclosed backtick as plain text that protects nothing', () => {
    const parts = splitAnswerText('stray ` then [1]', [cite(1, 1)])
    expect(markers(parts)).toHaveLength(1)
  })

  it.each(['[2020]', '[1, 2]', '[1-3]', '[a]', '[007]', '[0]', '[]', '[1234]', '[ 1 ]', '[+1]', '[1.0]'])(
    'does not take %s for a marker',
    (token) => {
      const parts = splitAnswerText(`see ${token} here`, [cite(1, 1), cite(2, 2), cite(3, 7), cite(4, 20)])
      expect(markers(parts)).toEqual([])
    },
  )

  it('takes [999] for a marker when it has a citation', () => {
    expect(markers(splitAnswerText('x [999]', [cite(1, 999)]))).toHaveLength(1)
  })

  it('ignores non-ASCII digits', () => {
    expect(markers(splitAnswerText('x [١]', [cite(1, 1)]))).toEqual([])
  })

  it('reproduces the original text exactly, whatever it holds', () => {
    const samples = [
      'plain',
      '[1]',
      '[1][1][1]',
      'line one\r\nline [1]\r\n',
      'café ☃ \u{1F600} [1] \u{1F600}',
      '  leading and trailing  ',
      '`a [1] b` [1] ``c [1] ` d`` [1]',
      '[1',
      '1]',
      '[[1]]',
    ]
    for (const text of samples) {
      const parts = splitAnswerText(text, [cite(1, 1)])
      expect(joined(parts)).toBe(text)
    }
  })

  it('handles nested brackets by marking only the inner marker', () => {
    const parts = splitAnswerText('[[1]]', [cite(1, 1)])
    expect(parts.segments.map((s) => s.text)).toEqual(['[', '[1]', ']'])
  })

  it('does not throw on malformed data', () => {
    const bad = [undefined, null, 5, 'x', {}, [null], [{}], [{ ordinal: {}, marker: [] }]]
    for (const citations of bad) {
      expect(() => splitAnswerText('A [1] b', citations)).not.toThrow()
      expect(joined(splitAnswerText('A [1] b', citations))).toBe('A [1] b')
    }
  })

  it('gives the same answer on repeated calls (no shared regular-expression state)', () => {
    const first = splitAnswerText('a [1] b [1]', [cite(1, 1)])
    const second = splitAnswerText('a [1] b [1]', [cite(1, 1)])
    expect(second).toEqual(first)
  })

  it('does not change its input', () => {
    const list = [cite(2, 1), cite(1, 2)]
    const copy = JSON.parse(JSON.stringify(list))
    splitAnswerText('[1] [2]', list)
    expect(list).toEqual(copy)
  })

  it('carries pages into the sources, and nothing else', () => {
    const parts = splitAnswerText('[1]', [cite(1, 1, { page_start: 3, page_end: 4 })])
    expect(parts.sources).toEqual([{ ordinal: 1, marker: 1, pages: 'pages 3–4', referenced: true }])
    expect(JSON.stringify(parts)).not.toMatch(/a{64}|b{64}|document_id|chunk_index|offset/)
  })
})

describe('parity with the backend scanner', () => {
  it.each(parity.cases)('$name', ({ answer, markers: expected, citations }) => {
    // A message that has a citation for every source, so that only validity and code decide.
    const all = Array.from({ length: parity.sources }, (_, index) => cite(index + 1, index + 1))
    const regions = codeRegions(answer)
    const starts = new Set()
    let offset = 0

    for (const segment of splitAnswerText(answer, all).segments) {
      if (segment.type === 'marker') {
        starts.add(offset)
      }

      offset += segment.text.length
    }

    // Decisions per occurrence, in order. Offsets differ from Python's and are not compared.
    const decisions = [...answer.matchAll(/\[[0-9]{1,3}\]/g)].map((match) => {
      if (regions.some(([start, end]) => start <= match.index && match.index < end)) {
        return [match[0], 'code']
      }

      return [match[0], starts.has(match.index) ? 'valid' : 'invalid']
    })

    expect(decisions).toEqual(expected)
    expect([
      ...new Set(
        decisions.filter(([, decision]) => decision === 'valid').map(([token]) => Number(token.slice(1, -1))),
      ),
    ]).toEqual(citations)
    expect(joined(splitAnswerText(answer, all))).toBe(answer)
  })
})

// The body of GET .../citations/{ordinal}/span, in the shape the backend sends.
const spanBody = (extra = {}) => ({
  document_id: 71,
  filename: 'handbook.pdf',
  ordinal: 2,
  marker: 5,
  chunk_index: 3,
  start_offset: 10,
  end_offset: 40,
  page_start: null,
  page_end: null,
  source_version: 1,
  span_sha256: 'a'.repeat(64),
  text: 'The cited passage.',
  verified: true,
  ...extra,
})

const ASKED = { ordinal: 2, marker: 5 }

describe('readCitationSpan', () => {
  it('reduces a valid body to filename, pages and text, and nothing else', () => {
    const result = readCitationSpan(spanBody(), ASKED)

    expect(result).toEqual({ filename: 'handbook.pdf', pages: null, text: 'The cited passage.' })
    expect(Object.keys(result).sort()).toEqual(['filename', 'pages', 'text'])
    expect(JSON.stringify(result)).not.toMatch(/a{64}|71|offset|chunk|version/)
  })

  it('gives the pages with the same rule as the Sources list', () => {
    expect(readCitationSpan(spanBody({ page_start: 4, page_end: 4 }), ASKED).pages).toBe('page 4')
    expect(readCitationSpan(spanBody({ page_start: 3, page_end: 4 }), ASKED).pages).toBe('pages 3\u20134')
    expect(readCitationSpan(spanBody({ page_start: 3, page_end: null }), ASKED).pages).toBeNull()
    expect(readCitationSpan(spanBody({ page_start: 5, page_end: 4 }), ASKED).pages).toBeNull()
    expect(readCitationSpan(spanBody({ page_start: 0, page_end: 0 }), ASKED).pages).toBeNull()
  })

  it('keeps the text and filename exactly as sent, whatever they contain', () => {
    const text = '  <b>bold</b> [1] **x** \u202eevil\r\nline two  '
    const filename = '<img src=x onerror=alert(1)>.pdf'

    expect(readCitationSpan(spanBody({ text, filename }), ASKED)).toEqual({ filename, pages: null, text })
  })

  it('refuses a body that does not say verified: true', () => {
    for (const verified of [false, undefined, null, 'true', 1, 0, {}]) {
      expect(readCitationSpan(spanBody({ verified }), ASKED)).toBeNull()
    }
  })

  it('refuses a body for another ordinal or another marker', () => {
    expect(readCitationSpan(spanBody({ ordinal: 3 }), ASKED)).toBeNull()
    expect(readCitationSpan(spanBody({ marker: 2 }), ASKED)).toBeNull()
    // The marker and the ordinal are not interchangeable.
    expect(readCitationSpan(spanBody({ ordinal: 5, marker: 2 }), ASKED)).toBeNull()
    expect(readCitationSpan(spanBody({ ordinal: '2' }), ASKED)).toBeNull()
    expect(readCitationSpan(spanBody({ marker: '5' }), ASKED)).toBeNull()
    expect(readCitationSpan(spanBody({ ordinal: undefined }), ASKED)).toBeNull()
    expect(readCitationSpan(spanBody({ marker: undefined }), ASKED)).toBeNull()
  })

  it.each([
    ['missing', undefined],
    ['null', null],
    ['a number', 5],
    ['empty', ''],
    ['an object', { a: 1 }],
  ])('refuses a body whose text is %s', (name, text) => {
    expect(readCitationSpan(spanBody({ text }), ASKED)).toBeNull()
  })

  it.each([' ', '   ', '\n', '\t \r\n', '\u00a0'])(
    'keeps a whitespace-only passage exactly as sent (%j): the backend only guarantees it is not empty',
    (text) => {
      expect(readCitationSpan(spanBody({ text }), ASKED)).toEqual({
        filename: 'handbook.pdf',
        pages: null,
        text,
      })
    },
  )

  it.each([
    ['missing', undefined],
    ['null', null],
    ['a number', 5],
    ['blank', '  '],
    ['empty', ''],
  ])('refuses a body whose filename is %s', (name, filename) => {
    expect(readCitationSpan(spanBody({ filename }), ASKED)).toBeNull()
  })

  it.each([undefined, null, 'x', 7, true, [], [spanBody()], () => spanBody()])(
    'refuses a body that is not an object (%#)',
    (data) => {
      expect(readCitationSpan(data, ASKED)).toBeNull()
    },
  )

  it.each([
    undefined,
    null,
    {},
    { ordinal: 0, marker: 5 },
    { ordinal: 2, marker: 0 },
    { ordinal: 2.5, marker: 5 },
    { ordinal: '2', marker: '5' },
  ])('refuses when what was asked for is not valid (%#)', (expected) => {
    expect(readCitationSpan(spanBody(), expected)).toBeNull()
  })

  it('does not throw on a body whose properties throw, and does not change its input', () => {
    const hostile = {
      get verified() {
        throw new Error('boom')
      },
    }
    expect(() => readCitationSpan(hostile, ASKED)).not.toThrow()
    expect(readCitationSpan(hostile, ASKED)).toBeNull()

    const body = spanBody({ page_start: 1, page_end: 2 })
    const copy = JSON.parse(JSON.stringify(body))
    readCitationSpan(body, ASKED)
    expect(body).toEqual(copy)
  })
})
