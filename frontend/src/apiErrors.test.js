// The error model is pure, so these tests need no fetch, storage or DOM.
import { describe, expect, it } from 'vitest'

import {
  ApiError,
  GENERIC_ERROR_MESSAGE,
  IN_PROGRESS_DETAIL,
  KEY_REUSED_DETAIL,
  TIMEOUT_MESSAGE,
  TOO_MANY_REQUESTS_MESSAGE,
  classifyError,
  isAbortError,
} from './apiErrors'

// [description, status, parsed body, expected kind, expected message, expected detail]
const CLASSIFICATION_ROWS = [
  [
    '429 from the per-IP limiter ({"error"}) is a rate limit with the friendly message',
    429,
    { error: 'Rate limit exceeded: 5 per 1 minute' },
    'rate_limited',
    TOO_MANY_REQUESTS_MESSAGE,
    null,
  ],
  [
    '429 with a detail is the stored daily quota failure, shown as the server wrote it',
    429,
    { detail: 'The daily usage limit has been reached' },
    'quota_exceeded',
    'The daily usage limit has been reached',
    'The daily usage limit has been reached',
  ],
  ['429 with no body is a rate limit', 429, null, 'rate_limited', TOO_MANY_REQUESTS_MESSAGE, null],
  [
    '429 with a blank detail is a rate limit',
    429,
    { detail: '   ' },
    'rate_limited',
    TOO_MANY_REQUESTS_MESSAGE,
    null,
  ],
  [
    '409 with the key-reused text',
    409,
    { detail: KEY_REUSED_DETAIL },
    'idempotency_key_reused',
    KEY_REUSED_DETAIL,
    KEY_REUSED_DETAIL,
  ],
  [
    '409 with the in-progress text',
    409,
    { detail: IN_PROGRESS_DETAIL },
    'request_in_progress',
    IN_PROGRESS_DETAIL,
    IN_PROGRESS_DETAIL,
  ],
  [
    '409 with the in-progress text and surrounding whitespace',
    409,
    { detail: `  ${IN_PROGRESS_DETAIL}\n` },
    'request_in_progress',
    `  ${IN_PROGRESS_DETAIL}\n`,
    `  ${IN_PROGRESS_DETAIL}\n`,
  ],
  [
    '409 with the right words in a different case is only a conflict',
    409,
    { detail: KEY_REUSED_DETAIL.toUpperCase() },
    'conflict',
    KEY_REUSED_DETAIL.toUpperCase(),
    KEY_REUSED_DETAIL.toUpperCase(),
  ],
  [
    '409 with extra text after the known text is only a conflict',
    409,
    { detail: `${IN_PROGRESS_DETAIL} (retry later)` },
    'conflict',
    `${IN_PROGRESS_DETAIL} (retry later)`,
    `${IN_PROGRESS_DETAIL} (retry later)`,
  ],
  [
    '409 from the indexing endpoint is only a conflict',
    409,
    { detail: 'Text extraction has not finished yet' },
    'conflict',
    'Text extraction has not finished yet',
    'Text extraction has not finished yet',
  ],
  ['409 with no body is only a conflict', 409, null, 'conflict', GENERIC_ERROR_MESSAGE, null],
  ['401', 401, { detail: 'Invalid or expired token' }, 'unauthorized', 'Invalid or expired token', 'Invalid or expired token'],
  ['404', 404, { detail: 'Not found' }, 'not_found', 'Not found', 'Not found'],
  [
    '422 shows the first validation message',
    422,
    { detail: [{ msg: 'String should have at most 2000 characters' }, { msg: 'second' }] },
    'validation',
    'String should have at most 2000 characters',
    null,
  ],
  ['422 with an empty list is generic', 422, { detail: [] }, 'validation', GENERIC_ERROR_MESSAGE, null],
  [
    '500',
    500,
    { detail: 'Internal server error' },
    'server_error',
    'Internal server error',
    'Internal server error',
  ],
  [
    '502 (finer 5xx handling arrives with the retry policy)',
    502,
    { detail: 'The answer service could not provide an answer' },
    'server_error',
    'The answer service could not provide an answer',
    'The answer service could not provide an answer',
  ],
  ['a status without a defined kind', 418, null, 'unknown', GENERIC_ERROR_MESSAGE, null],
]

describe('classifyError', () => {
  it.each(CLASSIFICATION_ROWS)('%s', (_description, status, body, kind, message, detail) => {
    expect(classifyError(status, body)).toEqual({ kind, message, detail })
  })
})

describe('ApiError', () => {
  it('is an Error that carries status, kind and detail (defaults: unknown and null)', () => {
    const plain = new ApiError('boom', 503)
    const detailed = new ApiError('slow down', 429, { kind: 'rate_limited', detail: 'x' })

    expect(plain).toBeInstanceOf(Error)
    expect(plain).toBeInstanceOf(ApiError)
    expect(plain.name).toBe('ApiError')
    expect(plain.message).toBe('boom')
    expect(plain.status).toBe(503)
    expect(plain.kind).toBe('unknown')
    expect(plain.detail).toBeNull()
    expect(detailed.kind).toBe('rate_limited')
    expect(detailed.detail).toBe('x')
  })

  it('shows a string detail as is, the first array msg, and otherwise the generic text', () => {
    expect(classifyError(400, { detail: 'Email already registered' }).message).toBe(
      'Email already registered',
    )
    expect(classifyError(422, { detail: [{ msg: 'bad value' }] }).message).toBe('bad value')
    expect(classifyError(400, { detail: [{ msg: '' }] }).message).toBe(GENERIC_ERROR_MESSAGE)
    expect(classifyError(400, { detail: '' }).message).toBe(GENERIC_ERROR_MESSAGE)
    expect(classifyError(400, null).message).toBe(GENERIC_ERROR_MESSAGE)
  })

  it('keeps detail null unless the server sent a non-blank string', () => {
    expect(classifyError(400, { detail: 42 }).detail).toBeNull()
    expect(classifyError(400, { detail: [{ msg: 'x' }] }).detail).toBeNull()
    expect(classifyError(400, { detail: '  ' }).detail).toBeNull()
    expect(classifyError(400, { detail: 'real text' }).detail).toBe('real text')
  })
})

describe('isAbortError', () => {
  it('is true only for an ApiError of kind "aborted"', () => {
    expect(isAbortError(new ApiError('Request cancelled.', 0, { kind: 'aborted' }))).toBe(true)

    // Other ApiErrors, whatever their status.
    expect(isAbortError(new ApiError('Unable to connect.', 0, { kind: 'network' }))).toBe(false)
    expect(isAbortError(new ApiError('nope', 401, { kind: 'unauthorized' }))).toBe(false)
    expect(isAbortError(new ApiError('plain', 0))).toBe(false)

    // Not ApiErrors: lookalikes and non-errors.
    expect(isAbortError(Object.assign(new Error('x'), { kind: 'aborted' }))).toBe(false)
    expect(isAbortError(new DOMException('aborted', 'AbortError'))).toBe(false)
    expect(isAbortError(null)).toBe(false)
    expect(isAbortError(undefined)).toBe(false)
  })
})

describe('the timeout kind', () => {
  it('is a failure the user is told about: not an abort, so isAbortError is false', () => {
    const timeout = new ApiError(TIMEOUT_MESSAGE, 0, { kind: 'timeout' })

    expect(timeout.kind).toBe('timeout')
    expect(timeout.status).toBe(0)
    expect(isAbortError(timeout)).toBe(false)
  })

  it('has a text that does not say the server stopped', () => {
    expect(TIMEOUT_MESSAGE).toMatch(/may still be processing/)
    expect(TIMEOUT_MESSAGE).toMatch(/same request/)
    expect(TIMEOUT_MESSAGE).not.toMatch(/cancel|stopped processing|did not receive/i)
  })

  it('is never produced by classifying an HTTP response, whatever the status', () => {
    for (const status of [0, 408, 429, 500, 502, 503, 504, 524]) {
      expect(classifyError(status, null).kind).not.toBe('timeout')
      expect(classifyError(status, { detail: 'timeout' }).kind).not.toBe('timeout')
    }
  })
})

describe('the citation span codes', () => {
  const kindOf = (status, body) => classifyError(status, body).kind

  it.each([
    ['409 source_unavailable', 409, 'source_unavailable', 'source_unavailable'],
    ['409 source_changed', 409, 'source_changed', 'source_changed'],
    ['410 document_unavailable', 410, 'document_unavailable', 'document_unavailable'],
    ['500 citation_integrity_error', 500, 'citation_integrity_error', 'citation_integrity_error'],
  ])('%s is its own kind, keeps the code in detail and has the generic message', (name, status, code, kind) => {
    expect(classifyError(status, { detail: code })).toEqual({
      kind,
      message: GENERIC_ERROR_MESSAGE,
      detail: code,
    })
  })

  it('compares the code after trimming, and exactly otherwise', () => {
    expect(kindOf(409, { detail: ' source_changed ' })).toBe('source_changed')
    expect(kindOf(409, { detail: 'Source_Changed' })).toBe('conflict')
    expect(kindOf(409, { detail: 'source_changed because' })).toBe('conflict')
    expect(kindOf(410, { detail: 'document_unavailable.' })).toBe('unknown')
    expect(kindOf(500, { detail: 'citation_integrity_error: x' })).toBe('server_error')
  })

  it('a code on the wrong status is not recognised (never from the code or the status alone)', () => {
    expect(kindOf(500, { detail: 'source_changed' })).toBe('server_error')
    expect(kindOf(410, { detail: 'source_changed' })).toBe('unknown')
    expect(kindOf(409, { detail: 'document_unavailable' })).toBe('conflict')
    expect(kindOf(409, { detail: 'citation_integrity_error' })).toBe('conflict')
    expect(kindOf(502, { detail: 'citation_integrity_error' })).toBe('server_error')
    expect(kindOf(404, { detail: 'source_unavailable' })).toBe('not_found')
  })

  it('a 410 or a 409 without a code keeps its ordinary kind', () => {
    expect(kindOf(410, null)).toBe('unknown')
    expect(kindOf(410, { detail: '' })).toBe('unknown')
    expect(kindOf(409, null)).toBe('conflict')
    expect(kindOf(409, { detail: 'something else' })).toBe('conflict')
    expect(kindOf(500, null)).toBe('server_error')
  })

  it('the existing 401, 404, 422 and 429 results are unchanged', () => {
    expect(classifyError(401, { detail: 'Invalid token' }).kind).toBe('unauthorized')
    expect(classifyError(404, { detail: 'Not found' })).toEqual({
      kind: 'not_found',
      message: 'Not found',
      detail: 'Not found',
    })
    expect(classifyError(422, { detail: 'bad' }).kind).toBe('validation')
    expect(classifyError(429, { error: 'Rate limit exceeded: 30 per 1 minute' })).toEqual({
      kind: 'rate_limited',
      message: TOO_MANY_REQUESTS_MESSAGE,
      detail: null,
    })
  })
})

describe('the ask failure classification is unchanged (literal regression table)', () => {
  it.each([
    [409, 'This Idempotency-Key was already used with a different request', 'idempotency_key_reused'],
    [409, 'A request with this Idempotency-Key is still in progress', 'request_in_progress'],
    [409, 'Some other conflict', 'conflict'],
    [429, 'The daily usage limit has been reached', 'quota_exceeded'],
    [404, 'Not found', 'not_found'],
    [500, 'Internal server error', 'server_error'],
    [502, 'The answer service could not provide an answer', 'server_error'],
    [503, 'The answer service is busy; try again later', 'server_error'],
    [503, 'Chat is currently unavailable', 'server_error'],
    [504, 'The answer service timed out', 'server_error'],
    [422, 'question must not contain a NUL character', 'validation'],
  ])('%i %s is %s, with the server text as the message', (status, detail, kind) => {
    expect(classifyError(status, { detail })).toEqual({ kind, message: detail, detail })
  })
})
