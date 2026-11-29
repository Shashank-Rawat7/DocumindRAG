// readIndexingStatus (strict checking of the indexing answer) and describeReadiness (the decision
// table from extraction and indexing facts to a state), both pure.
import { describe, expect, it } from 'vitest'

import {
  describeReadiness,
  expectedSearchable,
  isIndexReady,
  readIndexingStatus,
  terminalIndexingKey,
} from './documentReadiness'

// An answer as GET /documents/{id}/indexing sends it: a document that is indexed and current.
const answer = (extra = {}) => ({
  document_id: 7,
  indexing_status: 'indexed',
  indexing_error: null,
  indexing_attempt: 1,
  indexed_at: '2026-01-01T12:00:00Z',
  index_current: true,
  published_chunks_present: true,
  in_progress: false,
  ...extra,
})

const EXPECTED = { documentId: 7 }

const read = (extra) => readIndexingStatus(answer(extra), EXPECTED)

// The indexing part of describeReadiness for an answer, already checked.
const indexingOf = (extra) => {
  const checked = read(extra)
  expect(checked.ok).toBe(true)
  return checked
}

const completed = (extra) => describeReadiness({ processingStatus: 'completed', indexing: indexingOf(extra) })

describe('readIndexingStatus: a good answer', () => {
  it('is ok, with the fields renamed and nothing else', () => {
    expect(read()).toEqual({
      ok: true,
      status: {
        documentId: 7,
        indexingStatus: 'indexed',
        indexingError: null,
        indexingAttempt: 1,
        indexedAt: '2026-01-01T12:00:00Z',
        indexCurrent: true,
        publishedChunksPresent: true,
        inProgress: false,
      },
    })
  })

  it.each([
    ['never queued', { indexing_status: null, indexed_at: null, indexing_attempt: 0 }],
    ['pending', { indexing_status: 'pending', indexed_at: null }],
    ['indexing with a live lease', { indexing_status: 'indexing', in_progress: true, indexed_at: null }],
    ['indexing whose lease has run out', { indexing_status: 'indexing', in_progress: false }],
    ['failed with a message', { indexing_status: 'failed', indexing_error: 'Indexing failed unexpectedly', indexed_at: null }],
    ['indexed after a failed re-attempt', { indexing_error: 'The index could not be saved' }],
    ['not current, no chunks', { index_current: false, published_chunks_present: false }],
    ['a status this code does not know', { indexing_status: 'archived' }],
    ['an attempt count of 0', { indexing_attempt: 0 }],
  ])('accepts %s', (name, extra) => {
    expect(read(extra).ok).toBe(true)
  })

  it('carries an unfamiliar status through unchanged: it is valid data, not a malformed answer', () => {
    expect(read({ indexing_status: 'archived' }).status.indexingStatus).toBe('archived')
  })

  it('does not look at extra fields, and does not return them', () => {
    const checked = read({ extra_field: 'x', source_sha256: 'b'.repeat(64) })

    expect(checked.ok).toBe(true)
    expect(JSON.stringify(checked)).not.toContain('b'.repeat(64))
    expect(checked.status).not.toHaveProperty('extra_field')
  })
})

describe('readIndexingStatus: a malformed answer is never ok', () => {
  it.each([
    ['null', null],
    ['undefined', undefined],
    ['a string', 'indexed'],
    ['a number', 7],
    ['true', true],
    ['an array', [answer()]],
    ['an empty object', {}],
    ['a function', () => answer()],
  ])('rejects %s', (name, data) => {
    expect(readIndexingStatus(data, EXPECTED)).toEqual({ ok: false })
  })

  it.each([
    'document_id',
    'indexing_status',
    'indexing_error',
    'indexing_attempt',
    'indexed_at',
    'index_current',
    'published_chunks_present',
    'in_progress',
  ])('rejects an answer without %s', (field) => {
    const data = answer()
    delete data[field]

    expect(readIndexingStatus(data, EXPECTED)).toEqual({ ok: false })
  })

  it.each([
    ['document_id as a string', { document_id: '7' }],
    ['document_id of another document', { document_id: 8 }],
    ['document_id null', { document_id: null }],
    ['indexing_status a number', { indexing_status: 1 }],
    ['indexing_status an object', { indexing_status: {} }],
    ['indexing_error a number', { indexing_error: 5 }],
    ['indexing_error false', { indexing_error: false }],
    ['indexing_attempt negative', { indexing_attempt: -1 }],
    ['indexing_attempt fractional', { indexing_attempt: 1.5 }],
    ['indexing_attempt a string', { indexing_attempt: '1' }],
    ['indexing_attempt null', { indexing_attempt: null }],
    ['indexing_attempt NaN', { indexing_attempt: NaN }],
    ['indexed_at a number', { indexed_at: 0 }],
    ['indexed_at empty', { indexed_at: '' }],
    ['index_current a string', { index_current: 'true' }],
    ['index_current 1', { index_current: 1 }],
    ['index_current null', { index_current: null }],
    ['published_chunks_present 0', { published_chunks_present: 0 }],
    ['in_progress a string', { in_progress: 'false' }],
    ['in_progress null', { in_progress: null }],
    ['a live lease on a status other than indexing', { indexing_status: 'indexed', in_progress: true }],
    ['a live lease with no status', { indexing_status: null, in_progress: true }],
  ])('rejects %s', (name, extra) => {
    expect(read(extra)).toEqual({ ok: false })
  })

  it.each([
    ['no expectation', undefined],
    ['an empty expectation', {}],
    ['a string id', { documentId: '7' }],
    ['zero', { documentId: 0 }],
    ['a negative id', { documentId: -7 }],
    ['a fractional id', { documentId: 7.5 }],
  ])('rejects everything when the expected document is wrong: %s', (name, expected) => {
    expect(readIndexingStatus(answer(), expected)).toEqual({ ok: false })
  })

  it('does not throw for an object whose properties throw', () => {
    const hostile = new Proxy({}, { get: () => { throw new Error('boom') } })

    expect(readIndexingStatus(hostile, EXPECTED)).toEqual({ ok: false })
    expect(readIndexingStatus(answer(), { get documentId() { throw new Error('boom') } })).toEqual({ ok: false })
  })

  it('does not change the answer it was given', () => {
    const data = answer()
    const copy = JSON.parse(JSON.stringify(data))

    readIndexingStatus(data, EXPECTED)

    expect(data).toEqual(copy)
  })
})

describe('inherited properties never count as fields', () => {
  const ANSWER_KEYS = Object.keys(answer())
  const STATUS = () => ({ ...read().status })
  const STATUS_KEYS = Object.keys(STATUS())
  const asStatus = (status) => describeReadiness({ processingStatus: 'completed', indexing: { ok: true, status } })

  it('an answer whose eight fields are all inherited is malformed', () => {
    const inherited = Object.create(answer())

    expect(inherited.document_id).toBe(7) // reachable, but not its own
    expect(readIndexingStatus(inherited, EXPECTED)).toEqual({ ok: false })
  })

  it.each(ANSWER_KEYS)('an answer whose only missing own field is %s (inherited instead) is malformed', (field) => {
    const data = answer()
    const inheritedValue = data[field]
    delete data[field]
    const child = Object.create({ [field]: inheritedValue })
    Object.assign(child, data)

    expect(child[field]).toBe(inheritedValue)
    expect(readIndexingStatus(child, EXPECTED)).toEqual({ ok: false })
  })

  it.each(ANSWER_KEYS)('a polluted Object.prototype cannot supply a missing %s', (field) => {
    const data = answer()
    const inheritedValue = data[field]
    delete data[field]

    Object.prototype[field] = inheritedValue
    try {
      expect(readIndexingStatus(data, EXPECTED)).toEqual({ ok: false })
    } finally {
      delete Object.prototype[field]
    }
  })

  it('a class instance whose fields are getters on the prototype is malformed', () => {
    class Answer {
      get document_id() { return 7 }
      get indexing_status() { return 'indexed' }
      get indexing_error() { return null }
      get indexing_attempt() { return 1 }
      get indexed_at() { return '2026-01-01T12:00:00Z' }
      get index_current() { return true }
      get published_chunks_present() { return true }
      get in_progress() { return false }
    }

    expect(readIndexingStatus(new Answer(), EXPECTED)).toEqual({ ok: false })
  })

  it('a class instance whose status fields are getters on the prototype is malformed', () => {
    class Status {
      get documentId() { return 7 }
      get indexingStatus() { return 'indexed' }
      get indexingError() { return null }
      get indexingAttempt() { return 1 }
      get indexedAt() { return '2026-01-01T12:00:00Z' }
      get indexCurrent() { return true }
      get publishedChunksPresent() { return true }
      get inProgress() { return false }
    }

    expect(asStatus(new Status())).toMatchObject({
      state: 'unknown',
      reason: 'malformed',
    })
  })

  it('a status whose eight fields are all inherited is malformed, not a state', () => {
    const inherited = Object.create(STATUS())

    expect(inherited.indexingStatus).toBe('indexed')
    expect(asStatus(inherited)).toMatchObject({ state: 'unknown', reason: 'malformed', detail: null })
  })

  it.each(STATUS_KEYS)('a status whose only missing own field is %s (inherited instead) is malformed', (field) => {
    const status = STATUS()
    const inheritedValue = status[field]
    delete status[field]
    const child = Object.create({ [field]: inheritedValue })
    Object.assign(child, status)

    expect(child[field]).toBe(inheritedValue)
    expect(asStatus(child)).toMatchObject({ state: 'unknown', reason: 'malformed' })
  })

  it.each(STATUS_KEYS)('a polluted Object.prototype cannot supply a missing status field %s', (field) => {
    const status = STATUS()
    const inheritedValue = status[field]
    delete status[field]

    Object.prototype[field] = inheritedValue
    try {
      expect(asStatus(status)).toMatchObject({ state: 'unknown', reason: 'malformed' })
    } finally {
      delete Object.prototype[field]
    }
  })

  it('own fields still count, including falsy ones, and a null prototype is fine', () => {
    const data = Object.assign(Object.create(null), answer({ indexing_status: null, indexing_attempt: 0, indexed_at: null }))
    const status = Object.assign(Object.create(null), STATUS())

    expect(readIndexingStatus(data, EXPECTED).ok).toBe(true)
    expect(asStatus(status).state).toBe('ready')
  })

  it('the prototype pollution is cleaned up (nothing leaks into later tests)', () => {
    for (const field of [...ANSWER_KEYS, ...STATUS_KEYS]) {
      expect(Object.hasOwn(Object.prototype, field)).toBe(false)
    }
  })
})

describe('describeReadiness: extraction comes first', () => {
  it.each([
    ['pending', 'extracting'],
    ['processing', 'extracting'],
    ['failed', 'extraction_failed'],
  ])('extraction %s is %s, whatever the indexing answer says', (processingStatus, state) => {
    for (const indexing of [undefined, indexOf(), { ok: false }]) {
      const described = describeReadiness({ processingStatus, indexing })

      expect(described.state).toBe(state)
      expect(described.reason).toBeNull()
      expect(described.detail).toBeNull()
    }

    function indexOf() {
      return read()
    }
  })

  it.each([[null], [undefined]])('a document without extraction status (%s) is not_processed', (processingStatus) => {
    expect(describeReadiness({ processingStatus, indexing: read() }).state).toBe('not_processed')
    expect(describeReadiness({ processingStatus }).state).toBe('not_processed')
  })

  it.each([
    ['an unfamiliar string', 'archived'],
    ['an empty string', ''],
    ['an inherited object name', 'constructor'],
    ['a number', 3],
    ['an object', {}],
    ['false', false],
  ])('extraction %s is unknown, reason unfamiliar_extraction', (name, processingStatus) => {
    const described = describeReadiness({ processingStatus, indexing: read() })

    expect(described).toMatchObject({ state: 'unknown', reason: 'unfamiliar_extraction', detail: null })
  })

  it('a completed document whose indexing has not been asked for is unchecked', () => {
    expect(describeReadiness({ processingStatus: 'completed' })).toMatchObject({ state: 'unchecked', reason: null })
  })
})

describe('describeReadiness: a completed document and its indexing answer', () => {
  it.each([
    ['never queued', { indexing_status: null, indexed_at: null, indexing_attempt: 0 }, 'not_queued'],
    ['pending', { indexing_status: 'pending', indexed_at: null }, 'queued'],
    ['indexing with a live lease', { indexing_status: 'indexing', in_progress: true }, 'indexing'],
    ['indexing with an expired lease', { indexing_status: 'indexing', in_progress: false }, 'stalled'],
    ['failed', { indexing_status: 'failed', indexing_error: 'Indexing failed unexpectedly' }, 'failed'],
    ['failed with no message', { indexing_status: 'failed', indexing_error: null }, 'failed'],
    ['indexed, current, with chunks, no error', {}, 'ready'],
    ['indexed, current, with chunks, and an error', { indexing_error: 'The index could not be saved' }, 'ready_last_attempt_failed'],
    ['indexed but not current', { index_current: false }, 'out_of_date'],
    ['indexed without chunks', { published_chunks_present: false }, 'out_of_date'],
    ['indexed, not current and without chunks', { index_current: false, published_chunks_present: false }, 'out_of_date'],
  ])('%s is %s', (name, extra, state) => {
    expect(completed(extra).state).toBe(state)
  })

  it('shows the backend message for a failure, a failed re-attempt and an out-of-date index', () => {
    const message = 'The document text could not be split into chunks safely'

    expect(completed({ indexing_status: 'failed', indexing_error: message }).detail).toBe(message)
    expect(completed({ indexing_error: message }).detail).toBe(message)
    expect(completed({ index_current: false, indexing_error: message }).detail).toBe(message)
  })

  it('shows no detail for a blank message, and none for states that are not failures', () => {
    expect(completed({ indexing_status: 'failed', indexing_error: '   ' }).detail).toBeNull()
    expect(completed({ indexing_status: 'failed', indexing_error: '' }).detail).toBeNull()
    expect(completed({}).detail).toBeNull()
    expect(completed({ indexing_status: 'pending', indexing_error: 'old failure' }).detail).toBeNull()
    expect(completed({ indexing_status: 'indexing', in_progress: true, indexing_error: 'old failure' }).detail).toBeNull()
  })

  it('keeps a message as plain text, whatever it contains', () => {
    const odd = '<img src=x onerror=1> **x** [1]'

    expect(completed({ indexing_status: 'failed', indexing_error: odd }).detail).toBe(odd)
  })

  it('a status it does not know is unknown with reason unfamiliar_status, not malformed', () => {
    const described = completed({ indexing_status: 'archived' })

    expect(described).toMatchObject({ state: 'unknown', reason: 'unfamiliar_status', detail: null })
  })

  it('an unfamiliar status is told apart from a malformed answer', () => {
    const unfamiliar = completed({ indexing_status: 'archived' })
    const malformed = describeReadiness({ processingStatus: 'completed', indexing: readIndexingStatus({}, EXPECTED) })

    expect(unfamiliar.state).toBe('unknown')
    expect(malformed.state).toBe('unknown')
    expect(unfamiliar.reason).toBe('unfamiliar_status')
    expect(malformed.reason).toBe('malformed')
    expect(unfamiliar.label).toBe(malformed.label)
  })

  describe('a status object that is not complete is malformed, even if it has the deciding fields', () => {
    const FULL = () => ({ ...read().status })
    const FIELDS = [
      'documentId',
      'indexingStatus',
      'indexingError',
      'indexingAttempt',
      'indexedAt',
      'indexCurrent',
      'publishedChunksPresent',
      'inProgress',
    ]
    const asMalformed = (status) =>
      describeReadiness({ processingStatus: 'completed', indexing: { ok: true, status } })

    it('the complete status is classified (the baseline for the cases below)', () => {
      expect(asMalformed(FULL()).state).toBe('ready')
    })

    it('the exact object from the review (the four deciding fields only) is malformed, not ready', () => {
      const partial = {
        indexingStatus: 'indexed',
        indexCurrent: true,
        publishedChunksPresent: true,
        indexingError: null,
      }

      expect(asMalformed(partial)).toMatchObject({ state: 'unknown', reason: 'malformed', detail: null })
    })

    it.each(FIELDS)('a status without %s is malformed', (field) => {
      const status = FULL()
      delete status[field]

      expect(asMalformed(status)).toMatchObject({ state: 'unknown', reason: 'malformed' })
    })

    it.each([
      ['ready', {}],
      ['failed', { indexingStatus: 'failed', indexingError: 'Indexing failed unexpectedly' }],
      ['indexing', { indexingStatus: 'indexing', inProgress: true }],
      ['stalled', { indexingStatus: 'indexing', inProgress: false }],
      ['queued', { indexingStatus: 'pending' }],
      ['not_queued', { indexingStatus: null }],
    ])('a partial object that would otherwise be %s is malformed', (state, extra) => {
      const full = { ...FULL(), ...extra }

      expect(asMalformed(full).state).toBe(state) // complete: classified
      for (const field of ['documentId', 'indexingAttempt', 'indexedAt']) {
        const partial = { ...full }
        delete partial[field]

        expect(asMalformed(partial)).toMatchObject({ state: 'unknown', reason: 'malformed' })
      }
    })

    it('a partial object with inProgress left out is malformed rather than stalled or indexing', () => {
      const partial = { ...FULL(), indexingStatus: 'indexing' }
      delete partial.inProgress

      expect(asMalformed(partial)).toMatchObject({ state: 'unknown', reason: 'malformed' })
    })

    it.each([
      ['documentId a string', { documentId: '7' }],
      ['documentId zero', { documentId: 0 }],
      ['indexingStatus a number', { indexingStatus: 1 }],
      ['indexingError a number', { indexingError: 5 }],
      ['indexingError undefined', { indexingError: undefined }],
      ['indexingAttempt negative', { indexingAttempt: -1 }],
      ['indexingAttempt a string', { indexingAttempt: '1' }],
      ['indexedAt a number', { indexedAt: 0 }],
      ['indexedAt empty', { indexedAt: '' }],
      ['indexCurrent a string', { indexCurrent: 'true' }],
      ['publishedChunksPresent 1', { publishedChunksPresent: 1 }],
      ['inProgress a string', { inProgress: 'false' }],
    ])('a status with %s is malformed', (name, extra) => {
      expect(asMalformed({ ...FULL(), ...extra })).toMatchObject({ state: 'unknown', reason: 'malformed' })
    })

    it.each([
      ['a live lease on indexed', { indexingStatus: 'indexed', inProgress: true }],
      ['a live lease on failed', { indexingStatus: 'failed', inProgress: true }],
      ['a live lease on pending', { indexingStatus: 'pending', inProgress: true }],
      ['a live lease with no status', { indexingStatus: null, inProgress: true }],
      ['a live lease on an unfamiliar status', { indexingStatus: 'archived', inProgress: true }],
    ])('a contradictory status (%s) is malformed, not a state', (name, extra) => {
      expect(asMalformed({ ...FULL(), ...extra })).toMatchObject({ state: 'unknown', reason: 'malformed' })
    })

    it('a complete status with an unfamiliar indexingStatus is still unfamiliar, not malformed', () => {
      expect(asMalformed({ ...FULL(), indexingStatus: 'archived' })).toMatchObject({
        state: 'unknown',
        reason: 'unfamiliar_status',
      })
    })

    it.each([
      ['an array', []],
      ['a string', 'indexed'],
      ['a number', 1],
      ['a function', () => {}],
      ['an empty object', {}],
    ])('a status that is %s is malformed', (name, status) => {
      expect(asMalformed(status)).toMatchObject({ state: 'unknown', reason: 'malformed' })
    })

    it('a complete status is not changed, and extra fields on it do not matter', () => {
      const status = { ...FULL(), extra: 'x' }
      const copy = { ...status }

      expect(asMalformed(status).state).toBe('ready')
      expect(status).toEqual(copy)
    })
  })

  it.each([
    ['a failed check', { ok: false }],
    ['null', null],
    ['a string', 'indexed'],
    ['an object that is not a result', {}],
    ['ok without a status', { ok: true }],
    ['ok with a null status', { ok: true, status: null }],
    ['ok with a status that has no fields', { ok: true, status: {} }],
    ['ok as the string "true"', { ok: 'true', status: read().status }],
  ])('%s is unknown, reason malformed', (name, indexing) => {
    expect(describeReadiness({ processingStatus: 'completed', indexing })).toMatchObject({
      state: 'unknown',
      reason: 'malformed',
      detail: null,
    })
  })
})

describe('describeReadiness: the texts', () => {
  const ALL = [
    describeReadiness({ processingStatus: 'pending' }),
    describeReadiness({ processingStatus: 'failed' }),
    describeReadiness({ processingStatus: null }),
    describeReadiness({ processingStatus: 'completed' }),
    completed({ indexing_status: null }),
    completed({ indexing_status: 'pending' }),
    completed({ indexing_status: 'indexing', in_progress: true }),
    completed({ indexing_status: 'indexing' }),
    completed({ indexing_status: 'failed' }),
    completed({}),
    completed({ indexing_error: 'x' }),
    completed({ index_current: false }),
    completed({ indexing_status: 'archived' }),
  ]

  it('every state has its own non-empty label', () => {
    const labels = ALL.map((described) => described.label)

    expect(new Set(ALL.map((described) => described.state)).size).toBe(13)
    expect(labels.every((label) => typeof label === 'string' && label.trim() !== '')).toBe(true)
    expect(new Set(labels).size).toBe(labels.length)
  })

  it('no label promises that an answer will find or cite the document', () => {
    for (const { label } of ALL) {
      expect(label).not.toMatch(/\b(search(able)?|retriev\w*|cite[sd]?|answer\w*|ready to)\b/i)
    }
  })

  it('"ready" is the only label that says the document is indexed without a caveat', () => {
    const plain = ALL.filter(({ label }) => /^Indexed$/.test(label))

    expect(plain).toHaveLength(1)
    expect(plain[0].state).toBe('ready')
  })
})

describe('describeReadiness: it never throws', () => {
  it.each([
    ['nothing', undefined],
    ['null', null],
    ['a string', 'completed'],
    ['a number', 1],
    ['an array', []],
  ])('for %s as input it is unknown or not_processed', (name, input) => {
    const described = describeReadiness(input)

    expect(['not_processed', 'unknown']).toContain(described.state)
    expect(typeof described.label).toBe('string')
  })

  it('for input whose properties throw', () => {
    const hostile = new Proxy({}, { get: () => { throw new Error('boom') } })

    expect(describeReadiness(hostile)).toMatchObject({ state: 'unknown', reason: 'malformed' })
  })

  it('does not change what it was given', () => {
    const input = { processingStatus: 'completed', indexing: read() }
    const copy = JSON.parse(JSON.stringify(input))

    describeReadiness(input)

    expect(input).toEqual(copy)
  })
})

describe('isIndexReady: only searchable === true counts', () => {
  it('is true for true', () => {
    expect(isIndexReady({ searchable: true })).toBe(true)
  })

  it.each([
    ['false', { searchable: false }],
    ['a missing field', {}],
    ['undefined', { searchable: undefined }],
    ['null', { searchable: null }],
    ['the string "true"', { searchable: 'true' }],
    ['1', { searchable: 1 }],
    ['no object', null],
    ['a string', 'x'],
    ['nothing', undefined],
  ])('is false for %s', (name, document) => {
    expect(isIndexReady(document)).toBe(false)
  })
})

describe('terminalIndexingKey and expectedSearchable', () => {
  const NOT_TERMINAL = [
    ['not queued', { indexing_status: null, indexing_attempt: 0, indexed_at: null, index_current: false, published_chunks_present: false }],
    ['queued', { indexing_status: 'pending', indexed_at: null, index_current: false, published_chunks_present: false }],
    ['indexing', { indexing_status: 'indexing', indexed_at: null, index_current: false, published_chunks_present: false, in_progress: true }],
    ['an unfamiliar status', { indexing_status: 'weird' }],
  ]

  it.each(NOT_TERMINAL)('%s is not terminal: no key, no expectation', (name, extra) => {
    expect(terminalIndexingKey(indexingOf(extra))).toBeNull()
    expect(expectedSearchable(indexingOf(extra))).toBeNull()
  })

  it.each([
    ['nothing', undefined],
    ['a malformed answer', { ok: false }],
    ['null', null],
  ])('%s gives no key and no expectation', (name, indexing) => {
    expect(terminalIndexingKey(indexing)).toBeNull()
    expect(expectedSearchable(indexing)).toBeNull()
  })

  it('an indexed, current document with chunks and no error expects true', () => {
    expect(typeof terminalIndexingKey(indexingOf())).toBe('string')
    expect(expectedSearchable(indexingOf())).toBe(true)
  })

  it.each([
    ['failed', { indexing_status: 'failed', indexing_error: 'boom', index_current: false }],
    ['indexed but out of date', { index_current: false }],
    ['indexed without chunks', { published_chunks_present: false }],
    ['indexed with an error from the last attempt', { indexing_error: 'last attempt failed' }],
  ])('%s expects false', (name, extra) => {
    expect(typeof terminalIndexingKey(indexingOf(extra))).toBe('string')
    expect(expectedSearchable(indexingOf(extra))).toBe(false)
  })

  it('a new attempt or a new publication is a new key; the same outcome is the same key', () => {
    const base = terminalIndexingKey(indexingOf())

    expect(terminalIndexingKey(indexingOf())).toBe(base)
    expect(terminalIndexingKey(indexingOf({ indexing_attempt: 2 }))).not.toBe(base)
    expect(terminalIndexingKey(indexingOf({ indexed_at: '2026-02-01T00:00:00Z' }))).not.toBe(base)
  })

  it('never throws on hostile input', () => {
    const hostile = new Proxy({}, { get: () => { throw new Error('boom') } })

    expect(terminalIndexingKey(hostile)).toBeNull()
    expect(expectedSearchable(hostile)).toBeNull()
  })
})
