// indexingRequest.js: checking the answer to POST /documents/{id}/indexing, turning a failed request
// into fixed text, and choosing the action for a state. All pure. The backend's texts are written
// out literally on purpose.
import { describe, expect, it } from 'vitest'

import { ApiError, apiErrorFrom } from './apiErrors'
import {
  actionLabelFor,
  CONFLICT_MESSAGE,
  describeRequestFailure,
  EXTRACTION_FAILED_MESSAGE,
  EXTRACTION_UNFINISHED_MESSAGE,
  NO_EXTRACTED_TEXT_MESSAGE,
  NOT_FOUND_MESSAGE,
  OTHER_MESSAGE,
  OUTCOME_MESSAGES,
  OUTCOMES,
  RATE_LIMITED_MESSAGE,
  readIndexingRequest,
  STATE_CHANGED_MESSAGE,
  UNCONFIRMED_MESSAGE,
} from './indexingRequest'

const status = (extra = {}) => ({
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

const PENDING = { indexing_status: 'pending', indexed_at: null, index_current: false, published_chunks_present: false }
const INDEXING = { indexing_status: 'indexing', indexed_at: null, index_current: false, published_chunks_present: false, in_progress: true }
const FAILED = { indexing_status: 'failed', indexing_error: 'The index could not be saved', indexed_at: null, index_current: false, published_chunks_present: false }

const answer = (outcome, indexing) => ({ outcome, indexing })
const read = (data) => readIndexingRequest(data, { documentId: 7 })

describe('readIndexingRequest: good answers', () => {
  it('already_indexed with an indexed, current, error-free status', () => {
    const result = read(answer('already_indexed', status()))

    expect(result.ok).toBe(true)
    expect(result.outcome).toBe('already_indexed')
    expect(result.indexing.ok).toBe(true)
    expect(result.indexing.status).toMatchObject({ documentId: 7, indexingStatus: 'indexed', inProgress: false })
  })

  it('already_running with status indexing and a live lease', () => {
    const result = read(answer('already_running', status(INDEXING)))

    expect(result).toMatchObject({ ok: true, outcome: 'already_running' })
    expect(result.indexing.status.inProgress).toBe(true)
  })

  it.each([
    ['pending', PENDING],
    ['indexing', INDEXING],
    ['indexed', {}],
    ['indexed with an old error', { indexing_error: 'The index could not be saved' }],
    ['indexed but out of date', { index_current: false }],
    ['failed', FAILED],
    ['an unfamiliar future status', { indexing_status: 'archived', indexed_at: null }],
  ])('queued may carry a snapshot that is %s (the run can have moved on)', (name, extra) => {
    const result = read(answer('queued', status(extra)))

    expect(result.ok).toBe(true)
    expect(result.outcome).toBe('queued')
  })

  it('the returned indexing is the readIndexingStatus result, usable as an entry as it is', () => {
    const result = read(answer('queued', status(PENDING)))

    expect(Object.keys(result.indexing).sort()).toEqual(['ok', 'status'])
    expect(result.indexing.status.indexingStatus).toBe('pending')
  })

  it('does not look at attempt or indexed_at beyond their types (no optional requirements)', () => {
    expect(read(answer('already_indexed', status({ indexing_attempt: 0 }))).ok).toBe(true)
    expect(read(answer('already_indexed', status({ indexed_at: null }))).ok).toBe(true)
    expect(read(answer('already_running', status({ ...INDEXING, indexing_attempt: 0 }))).ok).toBe(true)
  })
})

describe('readIndexingRequest: rejected answers', () => {
  it.each([
    ['null', null],
    ['undefined', undefined],
    ['a string', 'queued'],
    ['a number', 202],
    ['an array', [answer('queued', status(PENDING))]],
    ['an empty object', {}],
    ['no indexing', { outcome: 'queued' }],
    ['no outcome', { indexing: status(PENDING) }],
    ['outcome undefined', answer(undefined, status(PENDING))],
    ['outcome null', answer(null, status(PENDING))],
    ['outcome of the wrong type', answer(1, status(PENDING))],
    ['an unknown outcome', answer('started', status(PENDING))],
    ['an outcome with other case', answer('Queued', status(PENDING))],
    ['an outcome with whitespace', answer(' queued', status(PENDING))],
    ['an outcome that names an inherited property', answer('constructor', status(PENDING))],
    ['indexing null', answer('queued', null)],
    ['indexing a string', answer('queued', 'pending')],
    ['indexing an array', answer('queued', [])],
    ['indexing an empty object', answer('queued', {})],
  ])('%s is { ok: false }', (name, data) => {
    expect(read(data)).toEqual({ ok: false })
  })

  it.each([
    ['a status for another document', status({ document_id: 8 })],
    ['a field of the wrong type', status({ index_current: 'true' })],
    ['a missing field', (() => { const data = status(); delete data.in_progress; return data })()],
    ['a lease on a non-indexing status', status({ ...PENDING, in_progress: true })],
    ['an unexpected type of attempt', status({ indexing_attempt: '1' })],
  ])('an invalid snapshot (%s) rejects the whole answer, for every outcome', (name, snapshot) => {
    for (const outcome of OUTCOMES) {
      expect(read(answer(outcome, snapshot))).toEqual({ ok: false })
    }
  })

  it('no documentId to check against is not ok', () => {
    expect(readIndexingRequest(answer('queued', status(PENDING)), {})).toEqual({ ok: false })
    expect(readIndexingRequest(answer('queued', status(PENDING)), undefined)).toEqual({ ok: false })
    expect(readIndexingRequest(answer('queued', status(PENDING)), { documentId: '7' })).toEqual({ ok: false })
  })

  describe('inconsistent outcomes', () => {
    it.each([
      ['pending', PENDING],
      ['indexing', INDEXING],
      ['failed', FAILED],
      ['null status', { indexing_status: null, indexed_at: null, index_current: false, published_chunks_present: false }],
    ])('already_indexed with a %s snapshot', (name, extra) => {
      expect(read(answer('already_indexed', status(extra)))).toEqual({ ok: false })
    })

    it.each([
      ['an error set', { indexing_error: 'The index could not be saved' }],
      ['not current', { index_current: false }],
      ['no chunks', { published_chunks_present: false }],
    ])('already_indexed with an indexed status but %s', (name, extra) => {
      expect(read(answer('already_indexed', status(extra)))).toEqual({ ok: false })
    })

    it('already_indexed with a live lease contradicts itself (the status check already rejects it)', () => {
      expect(read(answer('already_indexed', status({ in_progress: true })))).toEqual({ ok: false })
    })

    it.each([
      ['indexed', {}],
      ['pending', PENDING],
      ['failed', FAILED],
      ['null status', { indexing_status: null, indexed_at: null, index_current: false, published_chunks_present: false }],
    ])('already_running with a %s snapshot', (name, extra) => {
      expect(read(answer('already_running', status(extra)))).toEqual({ ok: false })
    })

    it('already_running with status indexing but no live lease (stalled)', () => {
      expect(read(answer('already_running', status({ ...INDEXING, in_progress: false })))).toEqual({ ok: false })
    })

    it('queued with a null status', () => {
      expect(
        read(answer('queued', status({ indexing_status: null, indexed_at: null, index_current: false, published_chunks_present: false }))),
      ).toEqual({ ok: false })
    })
  })

  describe('only an ordinary object is an answer', () => {
    it('an ordinary valid object is accepted', () => {
      const result = read(answer('queued', status(PENDING)))

      expect(result.ok).toBe(true)
      expect(result.outcome).toBe('queued')
    })

    it('a custom-prototype object with its own valid outcome and indexing is rejected', () => {
      const custom = Object.assign(Object.create({ extra: true }), answer('queued', status(PENDING)))

      expect(Object.hasOwn(custom, 'outcome')).toBe(true)
      expect(Object.hasOwn(custom, 'indexing')).toBe(true)
      expect(read(custom)).toEqual({ ok: false })
    })

    it('a class instance with its own valid outcome and indexing is rejected', () => {
      class Body {}
      const instance = Object.assign(new Body(), answer('queued', status(PENDING)))

      expect(read(instance)).toEqual({ ok: false })
    })

    it('a null-prototype object with its own valid outcome and indexing is rejected', () => {
      const bare = Object.assign(Object.create(null), answer('queued', status(PENDING)))

      expect(read(bare)).toEqual({ ok: false })
    })
  })

  describe('inherited properties are not part of the answer', () => {
    it('outcome and indexing inherited through the prototype are rejected', () => {
      const inherited = Object.create(answer('queued', status(PENDING)))

      expect(read(inherited)).toEqual({ ok: false })
    })

    it('only outcome inherited, or only indexing inherited', () => {
      const onlyOutcome = Object.assign(Object.create({ outcome: 'queued' }), { indexing: status(PENDING) })
      const onlyIndexing = Object.assign(Object.create({ indexing: status(PENDING) }), { outcome: 'queued' })

      expect(read(onlyOutcome)).toEqual({ ok: false })
      expect(read(onlyIndexing)).toEqual({ ok: false })
    })

    it('a polluted Object.prototype does not make an empty object an answer', () => {
      Object.prototype.outcome = 'queued'
      Object.prototype.indexing = status(PENDING)

      try {
        expect(read({})).toEqual({ ok: false })
      } finally {
        delete Object.prototype.outcome
        delete Object.prototype.indexing
      }
    })

    it('inherited status fields inside indexing are rejected by the status check', () => {
      const inheritedStatus = Object.create(status(PENDING))

      expect(read(answer('queued', inheritedStatus))).toEqual({ ok: false })
    })
  })

  it('never throws, whatever it is handed', () => {
    const hostile = {
      get outcome() {
        throw new Error('boom')
      },
      indexing: status(PENDING),
    }

    expect(read(hostile)).toEqual({ ok: false })
  })
})

describe('describeRequestFailure', () => {
  const fail = (status, data) => apiErrorFrom(status, data)

  it('a 401 and an abort are silent', () => {
    expect(describeRequestFailure(fail(401, { detail: 'Invalid or expired token' }))).toEqual({ silent: true })
    expect(describeRequestFailure(new ApiError('Request cancelled.', 0, { kind: 'aborted' }))).toEqual({ silent: true })
    expect(describeRequestFailure(new ApiError('Please log in', 401, { kind: 'unauthorized' }))).toEqual({ silent: true })
  })

  it('404 shows the fixed message whatever the backend says', () => {
    expect(describeRequestFailure(fail(404, { detail: 'Document not found' }))).toEqual({
      silent: false,
      message: NOT_FOUND_MESSAGE,
      refresh: false,
    })
    expect(describeRequestFailure(fail(404, { detail: '<b>x</b>' })).message).toBe(NOT_FOUND_MESSAGE)
  })

  it.each([
    ['Text extraction has not finished yet', EXTRACTION_UNFINISHED_MESSAGE, false],
    ['Text extraction failed for this document', EXTRACTION_FAILED_MESSAGE, false],
    ['This document has no extracted text', NO_EXTRACTED_TEXT_MESSAGE, false],
    ['Indexing state changed; please retry', STATE_CHANGED_MESSAGE, true],
  ])('409 %j is the known case (refresh: %s)', (detail, message, refresh) => {
    expect(describeRequestFailure(fail(409, { detail }))).toEqual({ silent: false, message, refresh })
    // After trimming, as classifyError keeps the detail as sent.
    expect(describeRequestFailure(fail(409, { detail: `  ${detail}\n` }))).toEqual({ silent: false, message, refresh })
  })

  it.each([
    ['another text', { detail: 'Something else entirely' }],
    ['different case', { detail: 'text extraction has not finished yet' }],
    ['extra text', { detail: 'Text extraction has not finished yet (soon)' }],
    ['no body', null],
    ['an empty detail', { detail: '' }],
    ['a non-string detail', { detail: ['x'] }],
    ['an Ask text', { detail: 'A request with this Idempotency-Key is still in progress' }],
    ['a citation code', { detail: 'source_changed' }],
  ])('an unknown 409 (%s) is the generic conflict, without the backend text', (name, body) => {
    const failure = describeRequestFailure(fail(409, body))

    expect(failure).toEqual({ silent: false, message: CONFLICT_MESSAGE, refresh: false })
  })

  it('429 shows the fixed message, with or without a detail, and never retries', () => {
    expect(describeRequestFailure(fail(429, { error: 'Rate limit exceeded: 5 per 1 minute' }))).toEqual({
      silent: false,
      message: RATE_LIMITED_MESSAGE,
      refresh: false,
    })
    expect(describeRequestFailure(fail(429, { detail: 'The daily usage limit has been reached' })).message).toBe(
      RATE_LIMITED_MESSAGE,
    )
    expect(describeRequestFailure(fail(429, null)).refresh).toBe(false)
    expect(RATE_LIMITED_MESSAGE).not.toMatch(/\d/) // no promised wait
  })

  it.each([
    ['a network error', new ApiError('Unable to connect', 0, { kind: 'network' })],
    ['a time limit', new ApiError('Timed out', 0, { kind: 'timeout' })],
    ['a 500', apiErrorFrom(500, { detail: 'Internal server error' })],
    ['a 502', apiErrorFrom(502, null)],
    ['a 503', apiErrorFrom(503, { detail: 'busy' })],
    ['a success body that is not JSON (kind unknown, status 202)', new ApiError('Something went wrong.', 202, { kind: 'unknown' })],
    ['a success body that is not JSON (status 200)', new ApiError('Something went wrong.', 200, { kind: 'unknown' })],
  ])('%s: the outcome is unconfirmed and the status is read once', (name, error) => {
    expect(describeRequestFailure(error)).toEqual({ silent: false, message: UNCONFIRMED_MESSAGE, refresh: true })
  })

  it.each([
    ['a 422', apiErrorFrom(422, { detail: [{ msg: 'bad' }] })],
    ['a 403', apiErrorFrom(403, { detail: 'Forbidden' })],
    ['a plain Error', new Error('weird')],
    ['null', null],
    ['undefined', undefined],
    ['a string', 'boom'],
  ])('%s is the generic message with no refresh', (name, error) => {
    expect(describeRequestFailure(error)).toEqual({ silent: false, message: OTHER_MESSAGE, refresh: false })
  })

  it('never shows backend text: every message is one of the fixed constants', () => {
    const fixed = new Set([
      NOT_FOUND_MESSAGE,
      EXTRACTION_UNFINISHED_MESSAGE,
      EXTRACTION_FAILED_MESSAGE,
      NO_EXTRACTED_TEXT_MESSAGE,
      STATE_CHANGED_MESSAGE,
      CONFLICT_MESSAGE,
      RATE_LIMITED_MESSAGE,
      UNCONFIRMED_MESSAGE,
      OTHER_MESSAGE,
    ])
    const hostile = '<img src=x onerror=alert(1)>'

    for (const status of [403, 404, 409, 422, 429, 500, 503]) {
      const failure = describeRequestFailure(apiErrorFrom(status, { detail: hostile, error: hostile }))

      expect(fixed.has(failure.message)).toBe(true)
    }
  })
})

describe('actionLabelFor', () => {
  it.each([
    ['not_queued', 'Index now'],
    ['failed', 'Retry indexing'],
    ['ready_last_attempt_failed', 'Retry indexing'],
    ['out_of_date', 'Re-index'],
    ['stalled', 'Retry indexing'],
    ['queued', 'Request indexing again'],
  ])('%s offers %j', (state, label) => {
    expect(actionLabelFor(state)).toBe(label)
  })

  it.each([
    ['indexing'],
    ['ready'],
    ['unknown'],
    ['unchecked'],
    ['extracting'],
    ['extraction_failed'],
    ['not_processed'],
    ['constructor'],
    ['__proto__'],
    ['toString'],
    [''],
    [null],
    [undefined],
    [7],
  ])('%j offers no action', (state) => {
    expect(actionLabelFor(state)).toBeNull()
  })
})

describe('OUTCOME_MESSAGES', () => {
  it('says what was requested and never that indexing started or finished', () => {
    expect(OUTCOME_MESSAGES).toEqual({
      queued: 'Indexing was requested. This is the status when last checked. Refresh the page to check again.',
      already_running: 'Indexing is already in progress.',
      already_indexed: 'This document is already indexed.',
    })
    expect(OUTCOME_MESSAGES.queued).not.toMatch(/started|finished|complete/i)
  })
})
