// The pure helpers behind the conversation pages: id parsing, timestamps and the paged state.
import { describe, expect, it, vi } from 'vitest'

import { ApiError, apiErrorFrom } from './apiErrors'
import {
  CHAT_UNAVAILABLE_DETAIL,
  CONVERSATION_PAGE_SIZE,
  KEY_CONFLICT_MESSAGE,
  MAX_QUESTION_LENGTH,
  MESSAGE_HISTORY_MAX_REQUESTS,
  MESSAGE_PAGE_SIZE,
  RATE_LIMIT_MESSAGE,
  NEW_ATTEMPT_LABEL,
  PERSIST_FAILED_MESSAGE,
  RESTORED_NOTICE,
  RESTORED_WITH_KEY_NOTICE,
  allowsNewAttempt,
  classifyFailure,
  createPagedState,
  describeSpanFailure,
  describeFailure,
  failureMessage,
  formatTimestamp,
  isStoredFailure,
  isUnresolvedServerError,
  keepsKeyAfter,
  keyForSubmit,
  loadMessageHistory,
  newAttemptWarning,
  newIdempotencyKey,
  normalizeQuestion,
  pagedReducer,
  parseConversationId,
  questionLength,
  questionProblem,
  reconcileAnswered,
  samePayload,
  storedFailureKind,
  storedFailureMessage,
  unresolvedMessage,
  validationMessage,
} from './conversationData'

describe('parseConversationId', () => {
  it.each([
    ['1', 1],
    ['12', 12],
    ['2147483647', 2147483647],
  ])('accepts %j', (raw, expected) => {
    expect(parseConversationId(raw)).toBe(expected)
  })

  it.each([
    '0',
    '-1',
    'abc',
    '1e3',
    '01',
    '1.5',
    ' 12', // padded
    '2147483648',
    '',
    undefined,
    '١٢', // Arabic-Indic digits
  ])('rejects %j', (raw) => {
    expect(parseConversationId(raw)).toBeNull()
  })
})

describe('formatTimestamp', () => {
  it.each([
    ['2026-01-01T12:00:00Z'],
    ['2026-01-01T12:00:00+05:30'],
    ['2026-01-01T12:00:00-0800'],
    ['2026-01-01T12:00:00.123456+00:00'],
  ])('shows the offset-aware %s in the reader\'s locale', (value) => {
    expect(formatTimestamp(value)).toBe(new Date(value).toLocaleString())
  })

  it('shows a timestamp without an offset exactly as received', () => {
    expect(formatTimestamp('2026-01-01T12:00:00')).toBe('2026-01-01T12:00:00')
  })

  it('shows a date without a time exactly as received', () => {
    expect(formatTimestamp('2026-01-01')).toBe('2026-01-01')
  })

  it('shows text that is not a timestamp exactly as received', () => {
    expect(formatTimestamp('yesterday')).toBe('yesterday')
  })

  it('shows a value that has the shape but is not a real date exactly as received', () => {
    expect(formatTimestamp('2026-13-45T99:99:99Z')).toBe('2026-13-45T99:99:99Z')
  })

  it('gives an empty text for a value that is not a string', () => {
    expect(formatTimestamp(null)).toBe('')
    expect(formatTimestamp(undefined)).toBe('')
    expect(formatTimestamp(1767268800000)).toBe('')
  })
})

// Items with just an id, from `first` to `last` inclusive.
const items = (first, last) =>
  Array.from({ length: last - first + 1 }, (_, index) => ({ id: first + index }))

const ids = (list) => list.map((item) => item.id)

const firstPage = (received, pageSize = CONVERSATION_PAGE_SIZE, extra = {}) =>
  pagedReducer(createPagedState(0), {
    type: 'first_page_loaded',
    generation: 0,
    received,
    pageSize,
    ...extra,
  })

describe('the paged state', () => {
  it('starts loading, with nothing shown', () => {
    expect(createPagedState(3)).toEqual({
      status: 'loading',
      items: [],
      nextOffset: 0,
      hasMore: false,
      error: '',
      loadingMore: false,
      moreError: '',
      generation: 3,
      meta: null,
    })
  })

  it('21 received: shows 20, there is a next page, and it starts after the 20th', () => {
    const state = firstPage(items(1, 21))

    expect(ids(state.items)).toEqual(ids(items(1, 20)))
    expect(state.hasMore).toBe(true)
    expect(state.nextOffset).toBe(20)
    expect(state.status).toBe('ready')
  })

  it('exactly 20 received: shows 20 and there is no next page', () => {
    const state = firstPage(items(1, 20))

    expect(state.items).toHaveLength(20)
    expect(state.hasMore).toBe(false)
  })

  it('7 received: shows 7 and there is no next page', () => {
    const state = firstPage(items(1, 7))

    expect(state.items).toHaveLength(7)
    expect(state.hasMore).toBe(false)
    expect(state.nextOffset).toBe(7)
  })

  it('nothing received: ready and empty', () => {
    const state = firstPage([])

    expect(state.status).toBe('ready')
    expect(state.items).toEqual([])
    expect(state.hasMore).toBe(false)
  })

  it('the next page appends what is shown and moves the offset by the page size, not by 21', () => {
    const first = firstPage(items(1, 21))
    const asked = pagedReducer(first, { type: 'more_requested', generation: 0 })

    const next = pagedReducer(asked, {
      type: 'more_loaded',
      generation: 0,
      received: items(21, 41), // 21 items: 20 to show and a lookahead
      pageSize: 20,
      offset: first.nextOffset,
    })

    expect(ids(next.items)).toEqual(ids(items(1, 40)))
    expect(next.nextOffset).toBe(40)
    expect(next.hasMore).toBe(true)
    expect(next.loadingMore).toBe(false)
  })

  it('the lookahead of one page is not lost: it comes back first on the next page and is kept', () => {
    const first = firstPage(items(1, 21))
    expect(ids(first.items)).not.toContain(21) // not shown yet

    const asked = pagedReducer(first, { type: 'more_requested', generation: 0 })
    const next = pagedReducer(asked, {
      type: 'more_loaded',
      generation: 0,
      received: items(21, 30),
      pageSize: 20,
      offset: first.nextOffset,
    })

    expect(ids(next.items)).toContain(21)
    expect(ids(next.items)).toEqual(ids(items(1, 30)))
    expect(next.hasMore).toBe(false)
  })

  it('drops an id that is already shown, and the offset still moves by what the page showed', () => {
    const first = firstPage(items(1, 21))
    const asked = pagedReducer(first, { type: 'more_requested', generation: 0 })

    // The order shifted: item 5 came back on the next page.
    const received = [{ id: 5 }, ...items(21, 40)]
    const next = pagedReducer(asked, {
      type: 'more_loaded',
      generation: 0,
      received,
      pageSize: 20,
      offset: first.nextOffset,
    })

    expect(ids(next.items).filter((id) => id === 5)).toHaveLength(1)
    expect(next.items).toHaveLength(39) // 20 + (20 shown - 1 repeated)
    expect(next.nextOffset).toBe(40) // 20 + 20 shown, not 20 + 19 kept
  })

  it('works the same for messages, with a page size of 99', () => {
    const state = firstPage(items(1, 100), MESSAGE_PAGE_SIZE)

    expect(state.items).toHaveLength(99)
    expect(state.hasMore).toBe(true)
    expect(state.nextOffset).toBe(99)
  })

  it('ignores a success from an older generation', () => {
    const reloaded = pagedReducer(createPagedState(0), { type: 'reload', generation: 1 })

    const state = pagedReducer(reloaded, {
      type: 'first_page_loaded',
      generation: 0,
      received: items(1, 5),
      pageSize: 20,
    })

    expect(state).toBe(reloaded)
    expect(state.status).toBe('loading')
  })

  it('ignores a failure from an older generation', () => {
    const reloaded = pagedReducer(createPagedState(0), { type: 'reload', generation: 1 })

    const state = pagedReducer(reloaded, {
      type: 'failed',
      generation: 0,
      message: 'old failure',
      notFound: false,
    })

    expect(state).toBe(reloaded)
  })

  it('a reload clears what was shown and starts the new generation', () => {
    const shown = firstPage(items(1, 21))

    const state = pagedReducer(shown, { type: 'reload', generation: 2 })

    expect(state).toEqual(createPagedState(2))
  })

  it('a second "load more" while one is running changes nothing', () => {
    const first = firstPage(items(1, 21))
    const asked = pagedReducer(first, { type: 'more_requested', generation: 0 })

    const again = pagedReducer(asked, { type: 'more_requested', generation: 0 })

    expect(again).toBe(asked)
  })

  it('a failed "load more" keeps the pages already loaded and reports the failure', () => {
    const first = firstPage(items(1, 21))
    const asked = pagedReducer(first, { type: 'more_requested', generation: 0 })

    const state = pagedReducer(asked, {
      type: 'failed',
      generation: 0,
      message: 'Unable to connect to the server.',
      notFound: false,
    })

    expect(ids(state.items)).toEqual(ids(items(1, 20)))
    expect(state.status).toBe('ready')
    expect(state.hasMore).toBe(true)
    expect(state.loadingMore).toBe(false)
    expect(state.moreError).toBe('Unable to connect to the server.')
  })

  it('a failed first load is an error, or "not found" for a 404', () => {
    const failed = pagedReducer(createPagedState(0), {
      type: 'failed',
      generation: 0,
      message: 'Something went wrong.',
      notFound: false,
    })
    const missing = pagedReducer(createPagedState(0), {
      type: 'failed',
      generation: 0,
      message: 'Conversation not found',
      notFound: true,
    })

    expect(failed.status).toBe('error')
    expect(failed.error).toBe('Something went wrong.')
    expect(missing.status).toBe('not_found')
  })

  it('keeps every item and every citation field exactly as received', () => {
    const citation = {
      ordinal: 1,
      marker: 1,
      document_id: 7,
      chunk_index: 3,
      start_offset: 10,
      end_offset: 42,
      page_start: 2,
      page_end: null,
      span_sha256: 'a'.repeat(64),
      source_version: 4,
      source_sha256: 'b'.repeat(64),
      field_added_later: { nested: true }, // unknown to this version of the page
    }
    const message = {
      id: 1,
      seq: 1,
      role: 'assistant',
      content: 'The answer [1]',
      created_at: '2026-01-01T12:00:00Z',
      citations: [citation],
      extra_message_field: 'kept too',
    }
    const second = { id: 2, seq: 2, role: 'user', content: 'More', created_at: 'x', citations: [] }

    const first = firstPage([message, ...items(100, 150)], MESSAGE_PAGE_SIZE, { meta: { id: 9 } })
    const asked = pagedReducer(first, { type: 'more_requested', generation: 0 })
    const next = pagedReducer(asked, {
      type: 'more_loaded',
      generation: 0,
      received: [second],
      pageSize: MESSAGE_PAGE_SIZE,
      offset: first.nextOffset,
    })

    // The same objects, not copies reduced to the fields the page uses.
    expect(next.items[0]).toBe(message)
    expect(next.items[0].citations[0]).toBe(citation)
    expect(Object.keys(next.items[0].citations[0]).sort()).toEqual(Object.keys(citation).sort())
    expect(next.items.at(-1)).toBe(second)
    expect(next.meta).toEqual({ id: 9 })
  })

  it('never changes the state or the received arrays it is given', () => {
    const received = items(1, 21)
    const copy = structuredClone(received)
    const first = firstPage(received)
    const frozen = structuredClone(first)
    const asked = pagedReducer(first, { type: 'more_requested', generation: 0 })
    const more = items(21, 30)
    const moreCopy = structuredClone(more)

    pagedReducer(asked, {
      type: 'more_loaded',
      generation: 0,
      received: more,
      pageSize: 20,
      offset: 20,
    })

    expect(received).toEqual(copy)
    expect(more).toEqual(moreCopy)
    expect(first).toEqual(frozen)
  })
})

// ---- the message history ----------------------------------------------------------------------

describe('loadMessageHistory', () => {
  // A server holding `total` messages, answering by skip and limit.
  const server = (total) => {
    const all = total === 0 ? [] : items(1, total)

    return vi.fn(async (skip, limit) => all.slice(skip, skip + limit))
  }

  const offsets = (fetchPage) => fetchPage.mock.calls.map(([skip]) => skip)

  it('asks for 100 messages at a time, at most 10 times', () => {
    expect(MESSAGE_PAGE_SIZE + 1).toBe(100)
    expect(MESSAGE_HISTORY_MAX_REQUESTS).toBe(10)
  })

  it.each([
    [0, 1],
    [1, 1],
    [99, 1],
    [100, 2],
    [198, 2],
    [199, 3],
    [990, 10],
  ])('loads all of %i messages, in order, with %i request(s)', async (total, requests) => {
    const fetchPage = server(total)

    const history = await loadMessageHistory(fetchPage)

    expect(ids(history.items)).toEqual(total === 0 ? [] : ids(items(1, total)))
    expect(history.hasMore).toBe(false)
    expect(history.nextOffset).toBe(total)
    expect(offsets(fetchPage)).toEqual(Array.from({ length: requests }, (_, index) => index * 99))
    expect(fetchPage.mock.calls.every(([, limit]) => limit === 100)).toBe(true)
  })

  it.each([991, 2500])('stops after 10 requests with %i messages, and says more exist', async (total) => {
    const fetchPage = server(total)

    const history = await loadMessageHistory(fetchPage)

    expect(fetchPage).toHaveBeenCalledTimes(10)
    expect(ids(history.items)).toEqual(ids(items(1, 990)))
    expect(history.hasMore).toBe(true)
    expect(history.nextOffset).toBe(990)
  })

  it('asks for the next page only after the one before it has arrived', async () => {
    let release
    const first = new Promise((resolve) => {
      release = resolve
    })
    const fetchPage = vi.fn().mockReturnValueOnce(first).mockResolvedValue([])

    const loading = loadMessageHistory(fetchPage)
    await Promise.resolve()
    expect(fetchPage).toHaveBeenCalledTimes(1)

    release(items(1, 100))
    await loading
    expect(offsets(fetchPage)).toEqual([0, 99])
  })

  it('rejects when a later page fails, returns nothing partial, and asks no further', async () => {
    const failure = new Error('page 2 failed')
    const fetchPage = vi.fn().mockResolvedValueOnce(items(1, 100)).mockRejectedValueOnce(failure)

    await expect(loadMessageHistory(fetchPage)).rejects.toBe(failure)
    expect(fetchPage).toHaveBeenCalledTimes(2)
  })

  it('makes no request when it is obsolete from the start', async () => {
    const fetchPage = server(5)

    expect(await loadMessageHistory(fetchPage, () => false)).toBeNull()
    expect(fetchPage).not.toHaveBeenCalled()
  })

  it('stops asking once it becomes obsolete', async () => {
    let current = true
    const fetchPage = vi.fn(async () => {
      current = false
      return items(1, 100)
    })

    expect(await loadMessageHistory(fetchPage, () => current)).toBeNull()
    expect(fetchPage).toHaveBeenCalledTimes(1)
  })

  it('returns nothing when it becomes obsolete during the last request', async () => {
    let current = true
    const fetchPage = vi.fn(async () => {
      current = false
      return items(1, 5)
    })

    expect(await loadMessageHistory(fetchPage, () => current)).toBeNull()
    expect(fetchPage).toHaveBeenCalledTimes(1)
  })

  it('keeps a repeated id once, and still moves the offset by the items shown', async () => {
    const fetchPage = vi
      .fn()
      .mockResolvedValueOnce(items(1, 100))
      .mockResolvedValueOnce(items(99, 110))

    const history = await loadMessageHistory(fetchPage)

    expect(ids(history.items)).toEqual(ids(items(1, 110)))
    expect(history.nextOffset).toBe(99 + 12)
  })

  it('keeps the message and citation objects exactly as received', async () => {
    const citation = { ordinal: 1, marker: 1 }
    const later = { id: 500, citations: [citation] }
    const fetchPage = vi.fn().mockResolvedValueOnce(items(1, 100)).mockResolvedValueOnce([later])

    const history = await loadMessageHistory(fetchPage)

    expect(history.items.at(-1)).toBe(later)
    expect(history.items.at(-1).citations[0]).toBe(citation)
  })
})

describe('pagedReducer: a loaded history', () => {
  const loaded = {
    type: 'history_loaded',
    generation: 0,
    items: items(1, 3),
    nextOffset: 3,
    hasMore: false,
    meta: { id: 9 },
  }

  it('shows the assembled history as it is', () => {
    const state = pagedReducer(createPagedState(0), loaded)

    expect(state.status).toBe('ready')
    expect(state.items).toBe(loaded.items)
    expect(state.nextOffset).toBe(3)
    expect(state.hasMore).toBe(false)
    expect(state.meta).toEqual({ id: 9 })
  })

  it('ignores a history of an older generation', () => {
    const reloaded = pagedReducer(createPagedState(0), { type: 'reload', generation: 1 })

    expect(pagedReducer(reloaded, loaded)).toBe(reloaded)
  })
})

// ---- asking a question ------------------------------------------------------------------------

describe('question validation', () => {
  it('trims the question and treats anything but text as empty', () => {
    expect(normalizeQuestion('  hello \n')).toBe('hello')
    expect(normalizeQuestion(null)).toBe('')
    expect(normalizeQuestion(42)).toBe('')
  })

  it('counts Unicode code points, as the backend does, not UTF-16 units', () => {
    expect(questionLength('😀😀')).toBe(2)
    expect(questionLength('  😀  ')).toBe(1)
  })

  it.each(['', '   ', '\n\t '])('refuses %j as empty', (text) => {
    expect(questionProblem(text)).toBe('empty')
  })

  it('accepts exactly the limit and refuses one more', () => {
    expect(questionProblem('a'.repeat(MAX_QUESTION_LENGTH))).toBeNull()
    expect(questionProblem('a'.repeat(MAX_QUESTION_LENGTH + 1))).toBe('too_long')
  })

  it('measures after trimming and in code points (2000 emoji are accepted)', () => {
    expect(questionProblem(`  ${'a'.repeat(MAX_QUESTION_LENGTH)}  `)).toBeNull()
    expect(questionProblem('😀'.repeat(MAX_QUESTION_LENGTH))).toBeNull()
    expect(questionProblem('😀'.repeat(MAX_QUESTION_LENGTH + 1))).toBe('too_long')
  })
})

describe('newIdempotencyKey', () => {
  const PATTERN = /^[A-Za-z0-9._:-]{1,128}$/

  it('is a UUID when the browser has randomUUID, and fits the backend pattern', () => {
    const key = newIdempotencyKey()

    expect(key).toMatch(PATTERN)
    expect(key).toHaveLength(36)
    expect(newIdempotencyKey()).not.toBe(key)
  })

  it('falls back to 32 random hex digits without randomUUID', () => {
    vi.stubGlobal('crypto', { getRandomValues: (bytes) => bytes.fill(171) })

    expect(newIdempotencyKey()).toBe('ab'.repeat(16))
  })

  it('is null without any random source, or when it throws', () => {
    vi.stubGlobal('crypto', undefined)
    expect(newIdempotencyKey()).toBeNull()

    vi.stubGlobal('crypto', {
      randomUUID: () => {
        throw new Error('no')
      },
    })
    expect(newIdempotencyKey()).toBeNull()
  })
})

describe('keyForSubmit (one binding per page)', () => {
  const A = { question: 'A?', conversationId: 5 }
  const B = { question: 'B?', conversationId: 5 }
  const keys = () => {
    let n = 0
    return () => `key-${(n += 1)}`
  }

  it('makes a key when nothing is bound', () => {
    expect(keyForSubmit(null, A, keys())).toEqual({
      key: 'key-1',
      binding: { key: 'key-1', question: 'A?', conversationId: 5 },
      reused: false,
    })
  })

  it('reuses the key for exactly the same payload', () => {
    const held = { key: 'held', question: 'A?', conversationId: 5 }
    const makeKey = vi.fn()

    expect(keyForSubmit(held, A, makeKey)).toEqual({ key: 'held', binding: held, reused: true })
    expect(makeKey).not.toHaveBeenCalled()
  })

  it('makes a new key for another question or another conversation', () => {
    const held = { key: 'held', question: 'A?', conversationId: 5 }

    expect(keyForSubmit(held, B, keys()).key).toBe('key-1')
    expect(keyForSubmit(held, { ...A, conversationId: null }, keys()).key).toBe('key-1')
  })

  it('A, then B, then A again sends the last A under a third key', () => {
    const makeKey = keys()
    const first = keyForSubmit(null, A, makeKey)
    const second = keyForSubmit(first.binding, B, makeKey)
    const third = keyForSubmit(second.binding, A, makeKey)

    expect([first.key, second.key, third.key]).toEqual(['key-1', 'key-2', 'key-3'])
    expect(third.reused).toBe(false)
  })

  it('is null when no key can be made', () => {
    expect(keyForSubmit(null, A, () => null)).toBeNull()
    expect(keyForSubmit(null, A, () => '')).toBeNull()
  })

  it('samePayload compares the question and the conversation', () => {
    expect(samePayload(A, { ...A })).toBe(true)
    expect(samePayload(A, B)).toBe(false)
    expect(samePayload(A, { ...A, conversationId: null })).toBe(false)
  })
})

describe('which failures are final', () => {
  const error = (status, detail, kind) => new ApiError(detail ?? 'x', status, { kind, detail })

  it.each([
    [429, 'The daily usage limit has been reached'],
    [502, 'The answer service could not provide an answer'],
    [503, 'The answer service is busy; try again later'],
    [504, 'The answer service timed out'],
  ])('a %i with the text %j is a stored failure', (status, detail) => {
    expect(isStoredFailure({ status, detail })).toBe(true)
    expect(isStoredFailure({ status, detail: `  ${detail}  ` })).toBe(true)
  })

  it.each([
    [502, null, 'a 502 with no text (a proxy)'],
    [502, 'Bad Gateway', 'a 502 with another text'],
    [500, 'The answer service timed out', 'the right text on the wrong status'],
    [504, 'The daily usage limit has been reached', 'a text of another status'],
    [500, 'Internal server error', 'a generic 500'],
  ])('%i %j is not a stored failure (%s)', (status, detail) => {
    expect(isStoredFailure({ status, detail })).toBe(false)
  })

  it('a server error is unresolved unless it is a stored failure or the unavailable refusal', () => {
    const unresolved = (status, detail) =>
      isUnresolvedServerError(error(status, detail, 'server_error'))

    expect(unresolved(500, 'Internal server error')).toBe(true)
    expect(unresolved(500, null)).toBe(true)
    expect(unresolved(502, null)).toBe(true)
    expect(unresolved(502, 'Bad Gateway')).toBe(true)
    expect(unresolved(504, 'gateway timeout')).toBe(true)
    expect(unresolved(502, 'The answer service could not provide an answer')).toBe(false)
    expect(unresolved(503, CHAT_UNAVAILABLE_DETAIL)).toBe(false)
    expect(isUnresolvedServerError(error(404, 'Not found', 'not_found'))).toBe(false)
    expect(isUnresolvedServerError(null)).toBe(false)
  })

  // [description, error, whether the key is kept]
  it.each([
    ['no response (network)', error(0, null, 'network'), true],
    ['an abort (the session ended)', error(0, null, 'aborted'), true],
    ['a 401', error(401, 'Invalid or expired token', 'unauthorized'), true],
    ['the per-address 429', error(429, null, 'rate_limited'), true],
    ['409 still in progress', error(409, 'A request with this Idempotency-Key is still in progress', 'request_in_progress'), true],
    ['another 409', error(409, 'Something else', 'conflict'), true],
    ['a generic 500', error(500, 'Internal server error', 'server_error'), true],
    ['a 500 with no text', error(500, null, 'server_error'), true],
    ['a 502 from a proxy (no backend text)', error(502, null, 'server_error'), true],
    ['a 504 with an unknown text', error(504, 'upstream timed out', 'server_error'), true],
    ['"Chat is currently unavailable"', error(503, CHAT_UNAVAILABLE_DETAIL, 'server_error'), true],
    ['a 429 with an unknown text', error(429, 'Slow down', 'quota_exceeded'), true],
    ['an unknown status', error(403, 'Forbidden', 'unknown'), true],
    ['something that is not an ApiError', new Error('boom'), true],
    ['nothing at all', undefined, true],
    ['the stored 502', error(502, 'The answer service could not provide an answer', 'server_error'), false],
    ['the stored 503 (busy)', error(503, 'The answer service is busy; try again later', 'server_error'), false],
    ['the stored 504', error(504, 'The answer service timed out', 'server_error'), false],
    ['the stored daily limit', error(429, 'The daily usage limit has been reached', 'quota_exceeded'), false],
    ['a 404', error(404, 'Not found', 'not_found'), false],
    ['a 422', error(422, 'question must not be empty or only whitespace', 'validation'), false],
    ['409 key already used', error(409, 'This Idempotency-Key was already used with a different request', 'idempotency_key_reused'), false],
  ])('after %s the key is kept: %s', (name, failure, keeps) => {
    expect(keepsKeyAfter(failure)).toBe(keeps)
  })

  it('shows the first server error text, then the repeated one, whatever the count of failures', () => {
    const generic = error(500, 'Internal server error', 'server_error')

    expect(failureMessage(generic, 12, 1)).toMatch(/may or may not have been processed/)
    expect(failureMessage(generic, 12, 2)).toMatch(/still unresolved/)
    expect(failureMessage(generic, 12, 7)).toMatch(/still unresolved/)
    expect(failureMessage(generic, 12, 2)).toMatch(/Reload the conversation/)
    expect(failureMessage(generic, null, 2)).toMatch(/Open your conversations list/)
  })

  it('shows the server text for a stored failure', () => {
    expect(failureMessage(error(504, 'The answer service timed out', 'server_error'), 1, 1)).toBe(
      'The answer service timed out',
    )
  })
})

// ---- F1.6: the decision table and the messages by outcome ---------------------------------------
// The exact texts below are the backend's own (app/api/chat_errors.py, app/api/chat.py). They are
// written out here on purpose: a test that imported them from the code under test would pass even
// if the code had them wrong.
const BACKEND = {
  quota: 'The daily usage limit has been reached',
  provider: 'The answer service could not provide an answer',
  busy: 'The answer service is busy; try again later',
  timeout: 'The answer service timed out',
  unavailable: 'Chat is currently unavailable',
  internal: 'Internal server error',
  inProgress: 'A request with this Idempotency-Key is still in progress',
  keyReused: 'This Idempotency-Key was already used with a different request',
}

// A failure exactly as api.js makes it for an HTTP response.
const http = (status, body) => apiErrorFrom(status, body)
const timeoutError = () => new ApiError('x', 0, { kind: 'timeout' })

describe('the failure decision table (classifyFailure)', () => {
  // [description, failure, outcome, key kept, stored failure]
  it.each([
    ['no response (network)', () => new ApiError('x', 0, { kind: 'network' }), 'unresolved', true, null],
    ['this page timing out', timeoutError, 'unresolved', true, null],
    ['an abort because the session ended', () => new ApiError('x', 0, { kind: 'aborted' }), 'cancelled', true, null],
    ['409 still in progress', () => http(409, { detail: BACKEND.inProgress }), 'unresolved', true, null],
    ['409 key already used', () => http(409, { detail: BACKEND.keyReused }), 'key_conflict', false, null],
    ['any other 409', () => http(409, { detail: 'Something else' }), 'unresolved', true, null],
    ['429 from the per-address limiter', () => http(429, { error: 'Rate limit exceeded: 5 per 1 minute' }), 'rate_limited', true, null],
    ['429 stored daily limit', () => http(429, { detail: BACKEND.quota }), 'stored_failure', false, 'quota'],
    ['a generic 500', () => http(500, { detail: BACKEND.internal }), 'unresolved', true, null],
    ['500 stored provider failure text on a 502', () => http(502, { detail: BACKEND.provider }), 'stored_failure', false, 'provider'],
    ['503 stored busy', () => http(503, { detail: BACKEND.busy }), 'stored_failure', false, 'busy'],
    ['503 "Chat is currently unavailable"', () => http(503, { detail: BACKEND.unavailable }), 'unresolved', true, null],
    ['504 stored timeout', () => http(504, { detail: BACKEND.timeout }), 'stored_failure', false, 'timeout'],
    ['422 validation', () => http(422, { detail: 'question must not be empty' }), 'invalid_input', false, null],
    ['404', () => http(404, { detail: 'Not found' }), 'not_found', false, null],
    ['401', () => http(401, { detail: 'Invalid or expired token' }), 'session', true, null],
    ['an unknown 5xx', () => http(501, null), 'unresolved', true, null],
    ['an unknown status', () => http(418, null), 'unresolved', true, null],
    ['something that is not an ApiError', () => new Error('boom'), 'unresolved', true, null],
    ['nothing at all', () => undefined, 'unresolved', true, null],
  ])('%s', (name, make, outcome, keepsKey, stored) => {
    const failure = make()

    expect(classifyFailure(failure)).toEqual({ outcome, keepsKey, stored })
    expect(keepsKeyAfter(failure)).toBe(keepsKey)
    expect(describeFailure(failure, 12).keepsKey).toBe(keepsKey)
    expect(describeFailure(failure, 12).outcome).toBe(outcome)
  })

  it('network and a timeout of this page both keep the key', () => {
    expect(keepsKeyAfter(new ApiError('x', 0, { kind: 'network' }))).toBe(true)
    expect(keepsKeyAfter(timeoutError())).toBe(true)
  })

  it('aborts and 401s are silent: no message at all', () => {
    for (const failure of [new ApiError('x', 0, { kind: 'aborted' }), http(401, { detail: 'No' })]) {
      expect(describeFailure(failure, 12).message).toBe('')
    }
  })

  it('every other outcome has a message', () => {
    const failures = [
      new ApiError('x', 0, { kind: 'network' }),
      timeoutError(),
      http(409, { detail: BACKEND.inProgress }),
      http(409, { detail: BACKEND.keyReused }),
      http(409, { detail: 'other' }),
      http(429, { error: 'Rate limit exceeded: 5 per 1 minute' }),
      http(429, { detail: BACKEND.quota }),
      http(500, { detail: BACKEND.internal }),
      http(502, { detail: BACKEND.provider }),
      http(503, { detail: BACKEND.busy }),
      http(503, { detail: BACKEND.unavailable }),
      http(504, { detail: BACKEND.timeout }),
      http(422, { detail: 'bad' }),
      http(404, { detail: 'Not found' }),
      http(501, null),
      new Error('boom'),
    ]

    for (const failure of failures) {
      expect(describeFailure(failure, 12).message.length).toBeGreaterThan(0)
    }
  })

  it('a generic 500 keeps the key however often it comes back, and the count only changes the wording', () => {
    const generic = http(500, { detail: BACKEND.internal })

    for (let count = 1; count <= 25; count += 1) {
      const view = describeFailure(generic, 12, count)

      expect(view.keepsKey).toBe(true)
      expect(view.outcome).toBe('unresolved')
      expect(view.stored).toBeNull()
    }

    expect(describeFailure(generic, 12, 1).message).not.toBe(describeFailure(generic, 12, 2).message)
    expect(describeFailure(generic, 12, 2).message).toBe(describeFailure(generic, 12, 9).message)
  })

  it('every other 5xx that is not a known stored failure keeps the key', () => {
    for (const status of [500, 501, 502, 503, 504, 505, 520, 599]) {
      for (const detail of [null, 'Bad Gateway', 'upstream timed out', 'Service Unavailable']) {
        const failure = http(status, detail === null ? null : { detail })

        expect(classifyFailure(failure).outcome).toBe('unresolved')
        expect(keepsKeyAfter(failure)).toBe(true)
      }
    }
  })

  describe('only the exact status and text make a failure a stored one', () => {
    it.each([
      [429, BACKEND.quota, 'quota'],
      [502, BACKEND.provider, 'provider'],
      [503, BACKEND.busy, 'busy'],
      [504, BACKEND.timeout, 'timeout'],
    ])('%i %j is the stored "%s" failure', (status, detail, stored) => {
      expect(storedFailureKind({ status, detail })).toBe(stored)
      expect(classifyFailure(http(status, { detail })).stored).toBe(stored)
    })

    // Every look-alike must stay unresolved and keep its key.
    it.each([
      [504, 'the answer service timed out', 'another letter case'],
      [504, 'The answer service timed out.', 'a trailing full stop'],
      [504, 'The answer service timed out again', 'extra words'],
      [504, 'The answer service has timed out', 'a changed word'],
      [504, 'Gateway Timeout', 'a proxy text'],
      [504, null, 'no text'],
      [503, 'The answer service is busy', 'a shortened text'],
      [503, 'The answer service is busy; try again later.', 'a full stop'],
      [503, 'Service Unavailable', 'a proxy text'],
      [503, 'Chat is currently unavailable.', 'the unavailable text with a full stop'],
      [502, 'The answer service could not provide an answer.', 'a full stop'],
      [502, 'Bad Gateway', 'a proxy text'],
      [502, null, 'no text'],
      [500, BACKEND.provider, 'the 502 text on a 500'],
      [500, BACKEND.timeout, 'the 504 text on a 500'],
      [500, BACKEND.busy, 'the 503 text on a 500'],
      [504, BACKEND.provider, 'the 502 text on a 504'],
      [503, BACKEND.timeout, 'the 504 text on a 503'],
      [502, BACKEND.quota, 'the quota text on a 502'],
      [429, 'The daily usage limit has been reached!', 'a quota text with an exclamation mark'],
      [429, 'Daily usage limit reached', 'a different quota text'],
    ])('%i %j is not stored (%s)', (status, detail) => {
      const failure = http(status, detail === null ? null : { detail })

      expect(storedFailureKind(failure)).toBeNull()
      expect(isStoredFailure(failure)).toBe(false)
      expect(classifyFailure(failure).outcome).toBe('unresolved')
      expect(keepsKeyAfter(failure)).toBe(true)
    })

    it('a stored failure text on a kind that is not an HTTP failure of that status is not stored', () => {
      expect(storedFailureKind({ status: 0, detail: BACKEND.timeout })).toBeNull()
      expect(classifyFailure({ kind: 'network', status: 504, detail: BACKEND.timeout }).outcome).toBe(
        'unresolved',
      )
    })
  })

  it('tells the per-address limit and the stored quota apart, in both directions', () => {
    const limiter = http(429, { error: 'Rate limit exceeded: 5 per 1 minute' })
    const quota = http(429, { detail: BACKEND.quota })

    expect(classifyFailure(limiter).outcome).toBe('rate_limited')
    expect(classifyFailure(limiter).keepsKey).toBe(true)
    expect(classifyFailure(quota).outcome).toBe('stored_failure')
    expect(classifyFailure(quota).keepsKey).toBe(false)
    expect(describeFailure(limiter, 12).message).not.toBe(describeFailure(quota, 12).message)
  })

  it('validation and a missing conversation keep their existing behavior: the key goes', () => {
    expect(keepsKeyAfter(http(422, { detail: 'x' }))).toBe(false)
    expect(keepsKeyAfter(http(404, { detail: 'Not found' }))).toBe(false)
    expect(describeFailure(http(404, { detail: 'Not found' }), 12).message).toBe('Not found')
  })

  it('does not change the failure it is given', () => {
    const failure = http(500, { detail: BACKEND.internal })
    const copy = { ...failure }

    describeFailure(failure, 12, 3)

    expect({ ...failure }).toEqual(copy)
  })
})

describe('the messages by outcome', () => {
  const conversationAdvice = /Reload the conversation to see whether an answer was saved/
  const listAdvice = /Open your conversations list to see whether an answer was saved/
  const unresolvedViews = (conversationId) => [
    ['network', describeFailure(new ApiError('x', 0, { kind: 'network' }), conversationId).message],
    ['timeout', describeFailure(timeoutError(), conversationId).message],
    ['in progress', describeFailure(http(409, { detail: BACKEND.inProgress }), conversationId).message],
    ['a generic 500', describeFailure(http(500, { detail: BACKEND.internal }), conversationId, 1).message],
    ['a repeated 500', describeFailure(http(500, { detail: BACKEND.internal }), conversationId, 3).message],
    ['an unknown 5xx', describeFailure(http(501, null), conversationId).message],
    ['unavailable', describeFailure(http(503, { detail: BACKEND.unavailable }), conversationId).message],
    ['another 409', describeFailure(http(409, { detail: 'Something else' }), conversationId).message],
    ['something else', describeFailure(new Error('boom'), conversationId).message],
  ]

  describe('a request that may exist (unresolved)', () => {
    it.each(unresolvedViews(12))('%s: may already be processed, resends the same request, says where to look, and that no answer proves nothing', (name, message) => {
      expect(message).toMatch(/may (already|or may not|still)/)
      expect(message).toMatch(/same request/)
      expect(message).toMatch(/same request identifier/)
      expect(message).toMatch(conversationAdvice)
      expect(message).toMatch(/not finding one does not prove that the request was not processed/)
    })

    it('points to the conversations list on the new-conversation form', () => {
      for (const [, message] of unresolvedViews(null)) {
        expect(message).toMatch(listAdvice)
        expect(message).not.toMatch(/Reload the conversation/)
      }
    })

    it('never says that the request definitely was not processed, received or saved', () => {
      const claims = /\b(was|has|had) not (been )?(received|processed|saved|registered|run)\b|\bdefinitely\b|\bnever (received|processed|saved)\b|\bnothing (was|has been) (saved|processed|run)\b/i

      // The advice sentence itself says that no answer does not prove "not processed": that is
      // the opposite of a claim, so it is taken out before looking for claims.
      const advice = /not finding one does not prove that the request was not processed\./

      for (const [name, message] of [...unresolvedViews(12), ...unresolvedViews(null)]) {
        expect(message, name).toMatch(advice)
        expect(message.replace(advice, ''), name).not.toMatch(claims)
      }
    })

    it('a timeout says this page stopped waiting, not that the server stopped', () => {
      const message = describeFailure(timeoutError(), 12).message

      expect(message).toMatch(/This page stopped waiting/)
      expect(message).toMatch(/may still be processing/)
      expect(message).not.toMatch(/cancel|stopped processing|gave up/i)
    })

    it('the unavailable refusal is hedged: it may not have been received, and this page cannot confirm it', () => {
      const message = describeFailure(http(503, { detail: BACKEND.unavailable }), 12).message

      expect(message).toMatch(/may not have been received/)
      expect(message).toMatch(/cannot confirm/)
      expect(message).toMatch(/may already have been processed/)
    })

    it('a repeated 500 has its own wording and the same advice', () => {
      const first = describeFailure(http(500, { detail: BACKEND.internal }), 12, 1).message
      const again = describeFailure(http(500, { detail: BACKEND.internal }), 12, 2).message

      expect(again).toMatch(/again/)
      expect(again).not.toBe(first)
    })

    it('uses the server text of an unknown refusal, and never the text of a plain Error', () => {
      expect(describeFailure(http(409, { detail: 'Something else' }), 12).message).toMatch(/^Something else /)
      expect(describeFailure(new Error('internal stack detail'), 12).message).not.toMatch(/internal stack detail/)
      expect(unresolvedMessage('other', 12, '  ')).toMatch(/^The outcome of your question is unknown\./)
    })

    it('does not offer an escape hatch or a button (that comes with the form)', () => {
      for (const [, message] of unresolvedViews(12)) {
        expect(message).not.toMatch(/start a new attempt anyway|new request identifier/i)
      }
    })
  })

  describe('a failure the server recorded', () => {
    it.each([
      ['quota', BACKEND.quota],
      ['provider', BACKEND.provider],
      ['busy', BACKEND.busy],
      ['timeout', BACKEND.timeout],
    ])('the %s failure says the attempt was recorded as failed and the next one gets a new identifier', (stored) => {
      const message = storedFailureMessage(stored)

      expect(message).toMatch(/recorded as failed/)
      expect(message).toMatch(/new attempt with a new request identifier/)
      expect(message).not.toMatch(/same request/)
      expect(message).not.toMatch(/may already have been processed/)
    })

    it('is what describeFailure shows for each stored failure', () => {
      expect(describeFailure(http(502, { detail: BACKEND.provider }), 12).message).toBe(storedFailureMessage('provider'))
      expect(describeFailure(http(503, { detail: BACKEND.busy }), 12).message).toBe(storedFailureMessage('busy'))
      expect(describeFailure(http(504, { detail: BACKEND.timeout }), 12).message).toBe(storedFailureMessage('timeout'))
      expect(describeFailure(http(429, { detail: BACKEND.quota }), 12).message).toBe(storedFailureMessage('quota'))
    })

    it('says nothing about when the daily limit ends (that is not verified)', () => {
      const message = storedFailureMessage('quota')

      expect(message).toMatch(/daily usage limit has been reached/)
      expect(message).toMatch(/may still apply/)
      expect(message).not.toMatch(/UTC|midnight|reset|tomorrow|today|hours?|at \d/i)
    })

    it('does not say that the stored 504 means this page timed out', () => {
      expect(storedFailureMessage('timeout')).toMatch(/answer service timed out/)
      expect(storedFailureMessage('timeout')).not.toMatch(/page/)
    })
  })

  describe('the per-address rate limit', () => {
    it('asks for about a minute, and promises no exact time or countdown', () => {
      expect(RATE_LIMIT_MESSAGE).toMatch(/about a minute/)
      expect(RATE_LIMIT_MESSAGE).toMatch(/same request can be sent again/)
      expect(RATE_LIMIT_MESSAGE).not.toMatch(/\d/)
      expect(RATE_LIMIT_MESSAGE).not.toMatch(/seconds|countdown|exactly|remaining/i)
    })

    it('says nothing was registered, which the backend guarantees for this refusal', () => {
      expect(RATE_LIMIT_MESSAGE).toMatch(/not registered/)
    })

    it('is what describeFailure shows for it, whatever the count', () => {
      const limiter = http(429, { error: 'Rate limit exceeded: 5 per 1 minute' })

      expect(describeFailure(limiter, 12, 1).message).toBe(RATE_LIMIT_MESSAGE)
      expect(describeFailure(limiter, null, 6).message).toBe(RATE_LIMIT_MESSAGE)
    })
  })

  describe('a refused question (validation)', () => {
    it('keeps the server text and says the question needs correcting', () => {
      const message = describeFailure(http(422, { detail: 'question must not contain a NUL character' }), 12).message

      expect(message).toMatch(/^question must not contain a NUL character /)
      expect(message).toMatch(/needs to be corrected before it can be sent/)
    })

    it('keeps the first message of a list of validation errors', () => {
      const message = describeFailure(http(422, { detail: [{ msg: 'Input should be a valid string' }] }), 12).message

      expect(message).toMatch(/^Input should be a valid string /)
    })

    it('validationMessage trims the server text', () => {
      expect(validationMessage('  bad  ')).toBe('bad Your question needs to be corrected before it can be sent.')
    })
  })

  describe('an idempotency conflict', () => {
    it('says the identifier was used with a different question and does not suggest repeating it', () => {
      const message = describeFailure(http(409, { detail: BACKEND.keyReused }), 12).message

      expect(message).toBe(KEY_CONFLICT_MESSAGE)
      expect(message).toMatch(/already used with a different question/)
      expect(message).toMatch(/a new request identifier will be used/)
      expect(message).not.toMatch(/same request|retry/i)
    })

    it('is different from the in-progress conflict', () => {
      const inProgress = describeFailure(http(409, { detail: BACKEND.inProgress }), 12)

      expect(inProgress.message).not.toBe(KEY_CONFLICT_MESSAGE)
      expect(inProgress.keepsKey).toBe(true)
    })
  })
})

describe('the older helpers are unchanged', () => {
  it('failureMessage still shows what the form relies on', () => {
    expect(failureMessage(http(429, { error: 'x' }), 12, 1)).toMatch(/^Too many requests/)
    expect(failureMessage(http(409, { detail: BACKEND.inProgress }), 12, 1)).toMatch(/still being processed/)
    expect(failureMessage(http(504, { detail: BACKEND.timeout }), 12, 1)).toBe(BACKEND.timeout)
  })

  it('a timeout of this page is shown through failureMessage with its own text, as before this step', () => {
    expect(failureMessage(timeoutError(), 12, 1)).toBe('x')
  })
})

describe('reconcileAnswered', () => {
  const msg = (id, seq, role, content, extra = {}) => ({
    id,
    seq,
    role,
    content,
    created_at: 'x',
    citations: [],
    ...extra,
  })
  const ready = (items, extra = {}) => ({ ...createPagedState(0), status: 'ready', items, ...extra })
  const history = [msg(1, 1, 'user', 'q1'), msg(2, 2, 'assistant', 'a1')]
  const answer = (overrides = {}) => ({
    status: 'answered',
    replayed: false,
    conversation_id: 12,
    user_message: msg(3, 3, 'user', 'q2'),
    assistant_message: msg(4, 4, 'assistant', 'a2 [1]', { citations: [{ ordinal: 1 }] }),
    ...overrides,
  })
  const verdict = (state, response) => reconcileAnswered(state, response, 12, 'q2')

  it('appends a valid pair that follows the last message', () => {
    expect(verdict(ready(history), answer())).toBe('append')
  })

  it('appends to an empty conversation only when the pair starts at seq 1', () => {
    const first = answer({
      user_message: msg(1, 1, 'user', 'q2'),
      assistant_message: msg(2, 2, 'assistant', 'a'),
    })

    expect(verdict(ready([]), first)).toBe('append')
    expect(verdict(ready([]), answer())).toBe('reload')
  })

  it('does nothing when the very same pair is already on screen', () => {
    const shown = [
      ...history,
      msg(3, 3, 'user', 'q2'),
      msg(4, 4, 'assistant', 'a2 [1]', { citations: [{ ordinal: 1 }] }),
    ]

    expect(verdict(ready(shown), answer())).toBe('noop')
  })

  describe('a replay counts as already shown only if every field agrees', () => {
    const shownWith = (userExtra = {}, assistantExtra = {}) => [
      ...history,
      msg(3, 3, 'user', 'q2', userExtra),
      msg(4, 4, 'assistant', 'a2 [1]', { citations: [{ ordinal: 1 }], ...assistantExtra }),
    ]

    it('reloads when a timestamp differs, on either message', () => {
      expect(verdict(ready(shownWith({ created_at: 'later' })), answer())).toBe('reload')
      expect(verdict(ready(shownWith({}, { created_at: 'later' })), answer())).toBe('reload')
    })

    it('reloads when the citations snapshot differs in any way', () => {
      // Different content, an extra field, a missing citation, an extra citation, a field that
      // exists on one side only, and a different value type.
      const variants = [
        [{ ordinal: 2 }],
        [{ ordinal: 1, extra: true }],
        [],
        [{ ordinal: 1 }, { ordinal: 2 }],
        [{ ordinal: '1' }],
        [{ ordinal: 1, nested: { a: 1 } }],
      ]

      for (const citations of variants) {
        expect(verdict(ready(shownWith({}, { citations })), answer())).toBe('reload')
      }
    })

    it('reloads when a nested citation value differs', () => {
      const returned = answer({
        assistant_message: msg(4, 4, 'assistant', 'a2 [1]', {
          citations: [{ ordinal: 1, nested: { a: 1 } }],
        }),
      })
      const shown = shownWith({}, { citations: [{ ordinal: 1, nested: { a: 2 } }] })

      expect(verdict(ready(shown), returned)).toBe('reload')
      expect(
        verdict(
          ready(shownWith({}, { citations: [{ ordinal: 1, nested: { a: 1 } }] })),
          returned,
        ),
      ).toBe('noop')
    })

    it('reloads when one side has no citations list at all', () => {
      const bare = answer({ assistant_message: { ...msg(4, 4, 'assistant', 'a2 [1]'), citations: undefined } })

      expect(verdict(ready(shownWith()), bare)).toBe('reload')
    })

    it('reloads when the role or the seq of a shown message differs', () => {
      expect(verdict(ready(shownWith({ seq: 9 })), answer())).toBe('reload')
    })
  })

  it('reloads when both messages of the pair have the same id', () => {
    const same = answer({
      user_message: msg(3, 3, 'user', 'q2'),
      assistant_message: msg(3, 4, 'assistant', 'a'),
    })

    expect(verdict(ready(history), same)).toBe('reload')
    // Not even when something with that id is already on screen.
    expect(verdict(ready([...history, msg(3, 3, 'user', 'q2')]), same)).toBe('reload')
  })

  it.each([
    ['undefined', undefined],
    ['null', null],
    ['the string "false"', 'false'],
    ['0', 0],
    ['an object', {}],
  ])('only appends when hasMore is exactly false (not %s)', (name, hasMore) => {
    expect(verdict(ready(history, { hasMore }), answer())).toBe('reload')
    expect(verdict(ready(history, { hasMore: false }), answer())).toBe('append')
  })

  it('reloads when the pair is on screen but differs (seq or text)', () => {
    const changed = [...history, msg(3, 3, 'user', 'q2'), msg(4, 4, 'assistant', 'other text')]

    expect(verdict(ready(changed), answer())).toBe('reload')
  })

  it('reloads when only one message of the pair is on screen', () => {
    expect(verdict(ready([...history, msg(3, 3, 'user', 'q2')]), answer())).toBe('reload')
    expect(verdict(ready([...history, msg(4, 4, 'assistant', 'a2 [1]')]), answer())).toBe('reload')
  })

  it('reloads when the page is not showing the end of the conversation', () => {
    expect(verdict(ready(history, { hasMore: true }), answer())).toBe('reload')
  })

  it('reloads when there is a gap or an overlap after the last message', () => {
    const gap = answer({
      user_message: msg(5, 5, 'user', 'q2'),
      assistant_message: msg(6, 6, 'assistant', 'a'),
    })
    const overlap = answer({
      user_message: msg(5, 2, 'user', 'q2'),
      assistant_message: msg(6, 3, 'assistant', 'a'),
    })

    expect(verdict(ready(history), gap)).toBe('reload')
    expect(verdict(ready(history), overlap)).toBe('reload')
  })

  it('reloads when the sequence numbers are not consecutive', () => {
    const apart = answer({ assistant_message: msg(4, 5, 'assistant', 'a') })

    expect(verdict(ready(history), apart)).toBe('reload')
  })

  it('reloads for the wrong conversation, wrong roles or a question that is not the one sent', () => {
    expect(verdict(ready(history), answer({ conversation_id: 13 }))).toBe('reload')
    expect(
      verdict(ready(history), answer({ user_message: msg(3, 3, 'assistant', 'q2') })),
    ).toBe('reload')
    expect(
      verdict(ready(history), answer({ assistant_message: msg(4, 4, 'user', 'a') })),
    ).toBe('reload')
    expect(reconcileAnswered(ready(history), answer(), 12, 'another question')).toBe('reload')
  })

  it.each([
    ['null', null],
    ['no_answer', { status: 'no_answer', conversation_id: 12 }],
    ['no messages', answer({ user_message: undefined })],
    ['a message without an id', answer({ user_message: { ...msg(3, 3, 'user', 'q2'), id: null } })],
    ['a message without a seq', answer({ assistant_message: { ...msg(4, 4, 'assistant', 'a'), seq: '4' } })],
    ['text that is not a string', answer({ assistant_message: msg(4, 4, 'assistant', null) })],
  ])('reloads for an invalid response: %s', (name, response) => {
    expect(verdict(ready(history), response)).toBe('reload')
  })

  it('reloads when the page is not ready, and never throws on a broken state', () => {
    expect(verdict(createPagedState(0), answer())).toBe('reload')
    expect(verdict({ ...ready(history), status: 'error' }, answer())).toBe('reload')
    expect(verdict(null, answer())).toBe('reload')
    expect(verdict({ status: 'ready' }, answer())).toBe('reload')
  })

  it('does not change the state or the response it is given', () => {
    const state = ready(history)
    const response = answer()
    const stateCopy = structuredClone(state)
    const responseCopy = structuredClone(response)

    verdict(state, response)

    expect(state).toEqual(stateCopy)
    expect(response).toEqual(responseCopy)
  })
})

describe('pagedReducer: an answer stored by the server', () => {
  const msg = (id, seq, role, content, citations = []) => ({
    id,
    seq,
    role,
    content,
    created_at: 'x',
    citations,
  })
  const ready = (items) =>
    pagedReducer(createPagedState(0), {
      type: 'first_page_loaded',
      generation: 0,
      received: items,
      pageSize: 50,
    })

  it('appends both messages, complete objects with their citations', () => {
    const user = msg(3, 3, 'user', 'q')
    const assistant = msg(4, 4, 'assistant', 'a [1]', [{ ordinal: 1, marker: 1, chunk_id: 9 }])
    const state = pagedReducer(ready([msg(1, 1, 'user', 'x'), msg(2, 2, 'assistant', 'y')]), {
      type: 'answer_appended',
      generation: 0,
      messages: [user, assistant],
    })

    expect(state.items.map((item) => item.id)).toEqual([1, 2, 3, 4])
    expect(state.items[2]).toBe(user)
    expect(state.items[3]).toBe(assistant)
    expect(state.items[3].citations).toEqual([{ ordinal: 1, marker: 1, chunk_id: 9 }])
    expect(state.nextOffset).toBe(4)
  })

  it('adds only the messages that are not on screen yet', () => {
    const first = ready([msg(1, 1, 'user', 'x')])
    const state = pagedReducer(first, {
      type: 'answer_appended',
      generation: 0,
      messages: [msg(1, 1, 'user', 'x'), msg(2, 2, 'assistant', 'y')],
    })

    expect(state.items.map((item) => item.id)).toEqual([1, 2])
  })

  it('ignores an answer of an older generation and a page that is not ready', () => {
    const state = ready([msg(1, 1, 'user', 'x')])
    const action = { type: 'answer_appended', generation: 0, messages: [msg(2, 2, 'assistant', 'y')] }

    expect(pagedReducer(state, { ...action, generation: 7 })).toBe(state)
    expect(pagedReducer(createPagedState(0), action).items).toEqual([])
  })

  it('not_found makes the page "not found", and an older generation cannot', () => {
    const state = ready([msg(1, 1, 'user', 'x')])

    expect(pagedReducer(state, { type: 'not_found', generation: 0 }).status).toBe('not_found')
    expect(pagedReducer(state, { type: 'not_found', generation: 3 })).toBe(state)
  })
})

describe('the new-attempt action (allowsNewAttempt)', () => {
  const failure = (status, detail, kind) => new ApiError(detail ?? 'x', status, { kind, detail })

  it('is allowed after a generic 500 only, with or without the backend text', () => {
    expect(allowsNewAttempt(failure(500, 'Internal server error', 'server_error'))).toBe(true)
    expect(allowsNewAttempt(failure(500, null, 'server_error'))).toBe(true)
  })

  it.each([
    ['a 502 without the backend text', failure(502, null, 'server_error')],
    ['an unknown 504', failure(504, 'gateway timeout', 'server_error')],
    ['the stored 502', failure(502, 'The answer service could not provide an answer', 'server_error')],
    ['the stored 503', failure(503, 'The answer service is busy; try again later', 'server_error')],
    ['"Chat is currently unavailable"', failure(503, 'Chat is currently unavailable', 'server_error')],
    ['the daily limit', failure(429, 'The daily usage limit has been reached', 'quota_exceeded')],
    ['a rate limit', failure(429, null, 'rate_limited')],
    ['a network failure', failure(0, null, 'network')],
    ['a timeout', failure(0, null, 'timeout')],
    ['a 409 in progress', failure(409, 'x', 'request_in_progress')],
    ['an abort', failure(0, null, 'aborted')],
  ])('is not allowed after %s', (name, error) => {
    expect(allowsNewAttempt(error)).toBe(false)
  })

  it('is not allowed for anything that is not an error object', () => {
    expect(allowsNewAttempt(null)).toBe(false)
    expect(allowsNewAttempt(undefined)).toBe(false)
    expect(allowsNewAttempt(new Error('boom'))).toBe(false)
  })

  it('has a fixed label and a warning that names the duplicate risk and where to check', () => {
    expect(NEW_ATTEMPT_LABEL).toBe('Start a new attempt anyway')
    expect(newAttemptWarning(5)).toMatch(/may already have been processed/)
    expect(newAttemptWarning(5)).toMatch(/duplicate answer/)
    expect(newAttemptWarning(5)).toMatch(/new request identifier/)
    expect(newAttemptWarning(5)).toMatch(/Reload the conversation/)
    expect(newAttemptWarning(null)).toMatch(/Open your conversations list/)
    expect(newAttemptWarning(5)).not.toMatch(/proves? that|was not processed/)
  })
})

describe('the persistence and restoration texts', () => {
  it('the save-failure message is exactly the approved one', () => {
    expect(PERSIST_FAILED_MESSAGE).toBe(
      "Your question hasn't been sent because this tab couldn't save the request identifier. " +
        'Check that session storage is available, then try again.',
    )
  })

  it('the restore notice for a draft with a key is exactly the approved one, and claims nothing about sending', () => {
    expect(RESTORED_WITH_KEY_NOTICE).toBe(
      'Your previous question and request identifier were restored. Submit again to retry the ' +
        'same request safely.',
    )
    expect(RESTORED_WITH_KEY_NOTICE).not.toMatch(/never sent|not sent|unsent|was not/i)
  })

  it('the notice for a draft without a key is unchanged', () => {
    expect(RESTORED_NOTICE).toBe('Your unsent question was restored.')
  })
})

describe('citation span failure messages (describeSpanFailure)', () => {
  const kindError = (kind, status = 0, extra = {}) => ({ kind, status, ...extra })

  // [name, error, outcome, the exact text]
  const ROWS = [
    [
      'a session that ended (401)',
      kindError('unauthorized', 401),
      'session',
      'Your session has ended. Please log in again to view this source.',
    ],
    [
      'a source that is not found (404)',
      kindError('not_found', 404),
      'not_found',
      'This source is not available. It may have been removed, or it may not be accessible from your account.',
    ],
    [
      'source text that is unavailable (409)',
      kindError('source_unavailable', 409),
      'source_unavailable',
      'The text of the source document is not available, so the cited passage cannot be shown.',
    ],
    [
      'a source that changed (409)',
      kindError('source_changed', 409),
      'source_changed',
      'The source document has changed since this answer was written, so the cited passage can no longer be verified and is not shown.',
    ],
    [
      'a deleted document (410)',
      kindError('document_unavailable', 410),
      'document_gone',
      'The source document for this citation has been deleted.',
    ],
    [
      'the rate limit (429)',
      kindError('rate_limited', 429),
      'rate_limited',
      'Too many source requests were made in a short time. Wait about a minute, then try again.',
    ],
    [
      'a citation that does not verify (500)',
      kindError('citation_integrity_error', 500),
      'integrity',
      'This citation could not be verified, so its source text is not shown.',
    ],
    [
      'a network failure',
      kindError('network'),
      'network',
      'Unable to connect to the server, so the source text could not be loaded. Try again.',
    ],
    [
      'a timeout',
      kindError('timeout'),
      'timeout',
      'This page stopped waiting for the source text. Try again.',
    ],
    [
      'a plain server error',
      kindError('server_error', 500),
      'unknown',
      'The source text could not be loaded. Try again.',
    ],
  ]

  it.each(ROWS)('%s has its own outcome and exact text', (name, error, outcome, message) => {
    expect(describeSpanFailure(error)).toEqual({ outcome, message })
  })

  it('every shown text is different from every other', () => {
    const texts = ROWS.map((row) => row[3])

    expect(new Set(texts.slice(0, 9)).size).toBe(9)
  })

  it('a cancelled request is silent', () => {
    expect(describeSpanFailure(kindError('aborted'))).toEqual({ outcome: 'cancelled', message: '' })
  })

  it('a 429 is the rate limit even when the error model read its body as the ask quota', () => {
    expect(describeSpanFailure(kindError('quota_exceeded', 429, { detail: 'x' }))).toMatchObject({
      outcome: 'rate_limited',
    })
  })

  it.each([
    ['a plain Error', new Error('boom: secret detail')],
    ['null', null],
    ['undefined', undefined],
    ['a string', 'source_changed'],
    ['an object without a kind', { status: 500 }],
    ['an unknown kind', kindError('something_new', 418)],
  ])('%s is unknown and shows nothing of the error itself', (name, error) => {
    expect(describeSpanFailure(error)).toEqual({
      outcome: 'unknown',
      message: 'The source text could not be loaded. Try again.',
    })
  })

  it('never shows the error\'s own message, code or detail', () => {
    const error = {
      kind: 'source_changed',
      status: 409,
      message: 'RAW MESSAGE',
      detail: 'source_changed',
    }

    const { message } = describeSpanFailure(error)

    expect(message).not.toContain('RAW MESSAGE')
    expect(message).not.toContain('source_changed')
  })

  it('the not-found text does not say what is missing', () => {
    const { message } = describeSpanFailure(kindError('not_found', 404))

    expect(message).not.toMatch(/conversation|message|citation/i)
  })

  it('the rate-limit text promises no countdown, number or reset time', () => {
    const { message } = describeSpanFailure(kindError('rate_limited', 429))

    expect(message).toContain('about a minute')
    expect(message).not.toMatch(/\d|seconds|reset|resets|until/i)
  })

  it('does not change the ask failure messages or decisions', () => {
    // Literal values from before this change.
    expect(describeFailure({ kind: 'network', status: 0, message: 'x' }, 12, 1).message).toBe(
      'Unable to connect to the server. Your question may already have been received and processed. Submitting again sends the same request, with the same request identifier. Reload the conversation to see whether an answer was saved; not finding one does not prove that the request was not processed.',
    )
    expect(storedFailureMessage('quota')).toBe(
      'The previous attempt was recorded as failed: the daily usage limit has been reached. Submitting again starts a new attempt with a new request identifier, and the limit may still apply.',
    )
    expect(classifyFailure({ kind: 'server_error', status: 500, detail: 'Internal server error' })).toEqual({
      outcome: 'unresolved',
      keepsKey: true,
      stored: null,
    })
    expect(keepsKeyAfter({ kind: 'not_found', status: 404 })).toBe(false)
    expect(keepsKeyAfter({ kind: 'rate_limited', status: 429 })).toBe(true)
  })
})

describe('pagedReducer: refreshing a page that is shown', () => {
  const loaded = (generation = 0) => ({
    type: 'history_loaded',
    generation,
    items: items(1, 3),
    nextOffset: 3,
    hasMore: true,
    meta: { id: 12 },
  })
  const shown = pagedReducer(createPagedState(0), loaded())
  const refreshing = pagedReducer(shown, { type: 'refresh', generation: 1 })
  const failed = (extra) => ({ type: 'failed', generation: 1, message: 'Offline.', ...extra })

  it('keeps what is shown and starts a new generation', () => {
    expect(refreshing).toMatchObject({ status: 'ready', generation: 1, refreshing: true, refreshError: '' })
    expect(refreshing.items).toBe(shown.items)
    expect(refreshing).toMatchObject({ hasMore: true, nextOffset: 3, meta: { id: 12 } })
  })

  it.each([
    ['loading', createPagedState(0)],
    ['error', pagedReducer(createPagedState(0), { type: 'failed', generation: 0, message: 'x' })],
    ['not_found', pagedReducer(createPagedState(0), { type: 'not_found', generation: 0 })],
  ])('is an ordinary reload when the page is %s', (_, state) => {
    expect(pagedReducer(state, { type: 'refresh', generation: 1 })).toEqual(createPagedState(1))
  })

  it('replaces the items when the new history arrives', () => {
    const next = pagedReducer(refreshing, { ...loaded(1), items: items(1, 5), hasMore: false })

    expect(ids(next.items)).toEqual([1, 2, 3, 4, 5])
    expect(next).toMatchObject({ status: 'ready', refreshing: false, refreshError: '', hasMore: false })
  })

  it('keeps the items when it fails, with the reason', () => {
    const next = pagedReducer(refreshing, failed())

    expect(next).toMatchObject({ status: 'ready', refreshing: false, refreshError: 'Offline.', error: '' })
    expect(next.items).toBe(shown.items)
  })

  it('shows "not found" when the conversation is gone', () => {
    expect(pagedReducer(refreshing, failed({ notFound: true })).status).toBe('not_found')
  })

  it('ends quietly when it is cancelled', () => {
    const next = pagedReducer(refreshing, { type: 'refresh_aborted', generation: 1 })

    expect(next).toMatchObject({ status: 'ready', refreshing: false, refreshError: '' })
    expect(next.items).toBe(shown.items)
  })

  it('ignores a cancellation when nothing is being refreshed', () => {
    expect(pagedReducer(shown, { type: 'refresh_aborted', generation: 0 })).toBe(shown)
  })

  it('ignores every outcome of an older generation', () => {
    const newer = pagedReducer(refreshing, { type: 'refresh', generation: 2 })

    for (const action of [loaded(1), failed(), { type: 'refresh_aborted', generation: 1 }]) {
      expect(pagedReducer(newer, action)).toBe(newer)
    }
  })

  it('starts no "load more" while refreshing, and forgets one that was running', () => {
    expect(pagedReducer(refreshing, { type: 'more_requested', generation: 1 })).toBe(refreshing)

    const asking = pagedReducer(shown, { type: 'more_requested', generation: 0 })
    expect(pagedReducer(asking, { type: 'refresh', generation: 1 }).loadingMore).toBe(false)
  })

  it('does not change the reload that the conversation list uses', () => {
    expect(pagedReducer(shown, { type: 'reload', generation: 1 })).toEqual(createPagedState(1))
  })
})
