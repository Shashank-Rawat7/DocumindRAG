// useIndexingRequests: the POST of the "request indexing" action, and what it does to the status the
// page shows. The api module is replaced here (requestDocumentIndexing and getIndexingStatus are
// controlled by the tests; one test at the end uses the real api.js for a 401).
import { act, renderHook } from '@testing-library/react'
import { StrictMode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { getIndexingStatus, requestDocumentIndexing } from './api'
import { ApiError, apiErrorFrom } from './apiErrors'
import { describeReadiness } from './documentReadiness'
import {
  CONFLICT_MESSAGE,
  EXTRACTION_FAILED_MESSAGE,
  EXTRACTION_UNFINISHED_MESSAGE,
  NO_EXTRACTED_TEXT_MESSAGE,
  NOT_FOUND_MESSAGE,
  OTHER_MESSAGE,
  RATE_LIMITED_MESSAGE,
  STATE_CHANGED_MESSAGE,
  UNCONFIRMED_MESSAGE,
} from './indexingRequest'
import * as session from './session'
import { useIndexingRequests } from './useIndexingRequests'

vi.mock('./api', async () => {
  const actual = await vi.importActual('./api')
  return { ...actual, getIndexingStatus: vi.fn(), requestDocumentIndexing: vi.fn() }
})

const status = (id, extra = {}) => ({
  document_id: id,
  indexing_status: 'indexed',
  indexing_error: null,
  indexing_attempt: 1,
  indexed_at: '2026-01-01T12:00:00Z',
  index_current: true,
  published_chunks_present: true,
  in_progress: false,
  ...extra,
})

const NOT_QUEUED = { indexing_status: null, indexed_at: null, index_current: false, published_chunks_present: false, indexing_attempt: 0 }
const PENDING = { indexing_status: 'pending', indexed_at: null, index_current: false, published_chunks_present: false }
const INDEXING = { indexing_status: 'indexing', indexed_at: null, index_current: false, published_chunks_present: false, in_progress: true }
const FAILED = { indexing_status: 'failed', indexing_error: 'The index could not be saved', indexed_at: null, index_current: false, published_chunks_present: false }

const post = (id, outcome, extra = {}) => ({ outcome, indexing: status(id, extra) })

const doc = (id, processing_status = 'completed', extra = {}) => ({
  id,
  filename: `file${id}.txt`,
  description: '',
  processing_status,
  ...extra,
})
const withStatus = (id, processing_status) => ({ ...doc(id), processing_status })

const aborted = () => new ApiError('Request cancelled.', 0, { kind: 'aborted' })
const unauthorized = () => new ApiError('Invalid token', 401, { kind: 'unauthorized' })
const serverError = () => apiErrorFrom(500, { detail: 'Internal server error' })

function deferred() {
  let resolve
  let reject
  const promise = new Promise((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

// Every GET and every POST stays pending until the test settles it.
function controlled() {
  const gets = []
  const posts = []

  getIndexingStatus.mockImplementation((id, options) => {
    const pending = deferred()
    gets.push({ id, signal: options?.signal, resolve: pending.resolve, reject: pending.reject })
    return pending.promise
  })
  requestDocumentIndexing.mockImplementation((id, options) => {
    const pending = deferred()
    posts.push({ id, signal: options?.signal, resolve: pending.resolve, reject: pending.reject })
    return pending.promise
  })

  return { gets, posts }
}

const settle = () => act(async () => {})
const settleWith = (call, outcome) =>
  act(async () => {
    if (outcome instanceof Error) {
      call.reject(outcome)
    } else {
      call.resolve(outcome)
    }
  })
const run = (fn) => {
  act(() => {
    fn()
  })
}

function mount(documents, options = {}) {
  return renderHook(({ list }) => useIndexingRequests(list), { initialProps: { list: documents }, ...options })
}

// Mounts, answers the first GET of each document with `snapshot`, and returns the controls.
async function mountAnswered(documents, snapshotFor = (id) => status(id), options = {}) {
  const calls = controlled()
  const hook = mount(documents, options)
  await settle()

  for (const get of [...calls.gets]) {
    await settleWith(get, snapshotFor(get.id))
  }

  return { ...hook, ...calls }
}

const stateOf = (entry) => describeReadiness({ processingStatus: 'completed', indexing: entry.indexing }).state
const forId = (calls, id) => calls.filter((call) => call.id === id)

beforeEach(() => {
  getIndexingStatus.mockReset()
  requestDocumentIndexing.mockReset()
})

afterEach(() => {
  session.setSessionExpiredHandler(null)
})

describe('nothing happens by itself', () => {
  it('no POST on mount, rerender, or time passing; no request state', async () => {
    vi.useFakeTimers()
    try {
      const { gets, posts } = controlled()
      const { result, rerender } = mount([doc(1), doc(2)])
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0)
      })
      await act(async () => {
        gets[0].resolve(status(1, NOT_QUEUED))
      })
      rerender({ list: [doc(1), doc(2)] })
      await act(async () => {
        await vi.advanceTimersByTimeAsync(600_000)
      })

      expect(posts).toHaveLength(0)
      expect(requestDocumentIndexing).not.toHaveBeenCalled()
      expect(result.current.requestStates).toEqual({})
      expect(gets).toHaveLength(2) // one GET per completed document, as before
    } finally {
      vi.useRealTimers()
    }
  })

  it('returns the statuses of the read-only hook unchanged', async () => {
    const { result } = await mountAnswered([doc(1), doc(2, 'pending')], (id) => status(id, PENDING))

    expect(Object.keys(result.current.statuses)).toEqual(['1'])
    expect(stateOf(result.current.statuses[1])).toBe('queued')
  })
})

describe('sending', () => {
  it('a click sends one POST with the id and an AbortSignal, and the document is "sending"', async () => {
    const { result, posts } = await mountAnswered([doc(1)], (id) => status(id, NOT_QUEUED))

    run(() => result.current.requestIndexing(1))
    await settle()

    expect(posts).toHaveLength(1)
    expect(posts[0].id).toBe(1)
    expect(posts[0].signal).toBeInstanceOf(AbortSignal)
    expect(posts[0].signal.aborted).toBe(false)
    expect(requestDocumentIndexing).toHaveBeenCalledWith(1, { signal: posts[0].signal })
    expect(result.current.requestStates[1]).toEqual({ phase: 'sending' })
  })

  it('a double click (two calls before anything is settled) sends one POST', async () => {
    const { result, posts } = await mountAnswered([doc(1)], (id) => status(id, NOT_QUEUED))

    run(() => {
      result.current.requestIndexing(1)
      result.current.requestIndexing(1)
    })
    run(() => result.current.requestIndexing(1))
    await settle()

    expect(posts).toHaveLength(1)
  })

  it('a click after the first POST finished sends a new one', async () => {
    const { result, posts } = await mountAnswered([doc(1)], (id) => status(id, NOT_QUEUED))
    run(() => result.current.requestIndexing(1))
    await settleWith(posts[0], post(1, 'queued', PENDING))

    run(() => result.current.requestIndexing(1))
    await settle()

    expect(posts).toHaveLength(2)
    expect(result.current.requestStates[1]).toEqual({ phase: 'sending' })
  })

  it('two documents post independently', async () => {
    const { result, posts } = await mountAnswered([doc(1), doc(2)], (id) => status(id, NOT_QUEUED))

    run(() => {
      result.current.requestIndexing(1)
      result.current.requestIndexing(2)
    })
    await settle()
    expect(posts.map((call) => call.id).sort()).toEqual([1, 2])

    await settleWith(forId(posts, 2)[0], post(2, 'queued', PENDING))

    expect(result.current.requestStates[1]).toEqual({ phase: 'sending' })
    expect(result.current.requestStates[2]).toEqual({ phase: 'done', outcome: 'queued' })
    expect(forId(posts, 1)[0].signal.aborted).toBe(false)
    expect(stateOf(result.current.statuses[2])).toBe('queued')
    expect(stateOf(result.current.statuses[1])).toBe('not_queued')
  })

  it.each([['pending'], ['processing'], ['failed'], [null]])(
    'a document that is %j, or an id that is not in the list, sends nothing',
    async (status) => {
      const { result, posts } = await mountAnswered([withStatus(1, status), doc(2)])

      run(() => result.current.requestIndexing(1))
      run(() => result.current.requestIndexing(99))
      run(() => result.current.requestIndexing(undefined))
      await settle()

      expect(posts).toHaveLength(0)
      expect(result.current.requestStates).toEqual({})
    },
  )

  it('a new click clears the previous failure message', async () => {
    const { result, posts } = await mountAnswered([doc(1)], (id) => status(id, NOT_QUEUED))
    run(() => result.current.requestIndexing(1))
    await settleWith(posts[0], apiErrorFrom(429, { error: 'Rate limit exceeded: 5 per 1 minute' }))
    expect(result.current.requestStates[1].phase).toBe('failed')

    run(() => result.current.requestIndexing(1))

    expect(result.current.requestStates[1]).toEqual({ phase: 'sending' })
  })
})

describe('a good answer', () => {
  it.each([
    ['queued', post(1, 'queued', PENDING), 'queued'],
    ['already_running', post(1, 'already_running', INDEXING), 'indexing'],
    ['already_indexed', post(1, 'already_indexed'), 'ready'],
  ])('%s: the outcome is kept and the snapshot becomes the status (%s)', async (outcome, body, state) => {
    const { result, posts, gets } = await mountAnswered([doc(1)], (id) => status(id, NOT_QUEUED))
    run(() => result.current.requestIndexing(1))

    await settleWith(posts[0], body)

    expect(result.current.requestStates[1]).toEqual({ phase: 'done', outcome })
    expect(stateOf(result.current.statuses[1])).toBe(state)
    expect(gets).toHaveLength(1) // a good answer needs no GET
  })

  it.each([
    ['indexing', INDEXING, 'indexing'],
    ['indexed', {}, 'ready'],
    ['failed', FAILED, 'failed'],
  ])('queued with a snapshot that already shows %s is shown as that state (%s)', async (name, extra, state) => {
    const { result, posts } = await mountAnswered([doc(1)], (id) => status(id, NOT_QUEUED))
    run(() => result.current.requestIndexing(1))

    await settleWith(posts[0], post(1, 'queued', extra))

    expect(result.current.requestStates[1]).toEqual({ phase: 'done', outcome: 'queued' })
    expect(stateOf(result.current.statuses[1])).toBe(state)
  })

  it('does not poll or ask again afterwards, however long it waits', async () => {
    vi.useFakeTimers()
    try {
      const { gets, posts } = controlled()
      const { result } = mount([doc(1)])
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0)
      })
      await act(async () => {
        gets[0].resolve(status(1, NOT_QUEUED))
      })
      run(() => result.current.requestIndexing(1))
      await act(async () => {
        posts[0].resolve(post(1, 'queued', PENDING))
      })

      await act(async () => {
        await vi.advanceTimersByTimeAsync(600_000)
      })

      expect(posts).toHaveLength(1)
      expect(gets).toHaveLength(1)
    } finally {
      vi.useRealTimers()
    }
  })
})

describe('POST and GET races', () => {
  it('a POST sent while the first GET is still out: the GET is aborted at the click and can never overwrite', async () => {
    const { gets, posts } = controlled()
    const { result } = mount([doc(1)])
    await settle()
    expect(gets[0].signal.aborted).toBe(false)

    run(() => result.current.requestIndexing(1))
    expect(gets[0].signal.aborted).toBe(true)

    await settleWith(posts[0], post(1, 'queued', PENDING))
    await settleWith(gets[0], status(1, NOT_QUEUED)) // the older GET answers late

    expect(stateOf(result.current.statuses[1])).toBe('queued')
  })

  it('the older GET answering BEFORE the POST changes nothing either', async () => {
    const { gets, posts } = controlled()
    const { result } = mount([doc(1)])
    await settle()
    run(() => result.current.requestIndexing(1))

    await settleWith(gets[0], status(1, NOT_QUEUED))
    expect(Object.hasOwn(result.current.statuses, 1)).toBe(false)

    await settleWith(posts[0], post(1, 'already_running', INDEXING))
    expect(stateOf(result.current.statuses[1])).toBe('indexing')
  })

  it('a GET of ANOTHER document is not touched by a POST', async () => {
    const { gets, posts } = controlled()
    const { result } = mount([doc(1), doc(2)])
    await settle()

    run(() => result.current.requestIndexing(1))
    await settleWith(posts[0], post(1, 'queued', PENDING))

    expect(forId(gets, 1)[0].signal.aborted).toBe(true)
    expect(forId(gets, 2)[0].signal.aborted).toBe(false)
    await settleWith(forId(gets, 2)[0], status(2))
    expect(stateOf(result.current.statuses[2])).toBe('ready')
  })

  it('the one GET after a failed POST can never be overwritten by an older answer', async () => {
    const { result, posts, gets } = await mountAnswered([doc(1)], (id) => status(id, NOT_QUEUED))
    run(() => result.current.requestIndexing(1))
    await settleWith(posts[0], serverError())
    expect(gets).toHaveLength(2)

    await settleWith(gets[1], status(1, PENDING))
    await settleWith(gets[0], status(1)) // the first GET answers again, late

    expect(stateOf(result.current.statuses[1])).toBe('queued')
  })
})

describe('a failed POST', () => {
  async function failWith(error, documents = [doc(1)]) {
    const mounted = await mountAnswered(documents, (id) => status(id, NOT_QUEUED))
    run(() => mounted.result.current.requestIndexing(1))
    await settleWith(mounted.posts[0], error)
    return mounted
  }

  it('404: the fixed message, no GET, the status stays', async () => {
    const { result, gets } = await failWith(apiErrorFrom(404, { detail: 'Document not found' }))

    expect(result.current.requestStates[1]).toEqual({ phase: 'failed', message: NOT_FOUND_MESSAGE })
    expect(gets).toHaveLength(1)
    expect(stateOf(result.current.statuses[1])).toBe('not_queued')
  })

  it.each([
    ['Text extraction has not finished yet', EXTRACTION_UNFINISHED_MESSAGE],
    ['Text extraction failed for this document', EXTRACTION_FAILED_MESSAGE],
    ['This document has no extracted text', NO_EXTRACTED_TEXT_MESSAGE],
  ])('409 %j: the fixed message and no GET (the indexing status cannot say anything new)', async (detail, message) => {
    const { result, gets } = await failWith(apiErrorFrom(409, { detail }))

    expect(result.current.requestStates[1]).toEqual({ phase: 'failed', message })
    expect(gets).toHaveLength(1)
  })

  it('409 "state changed": the fixed message, then exactly one GET whose answer is applied', async () => {
    const { result, gets } = await failWith(apiErrorFrom(409, { detail: 'Indexing state changed; please retry' }))
    await settle()

    expect(result.current.requestStates[1]).toEqual({ phase: 'failed', message: STATE_CHANGED_MESSAGE })
    expect(gets).toHaveLength(2)
    expect(gets[1].id).toBe(1)
    expect(gets[1].signal).toBeInstanceOf(AbortSignal)

    await settleWith(gets[1], status(1, INDEXING))

    expect(stateOf(result.current.statuses[1])).toBe('indexing')
    expect(result.current.requestStates[1].message).toBe(STATE_CHANGED_MESSAGE)
    expect(gets).toHaveLength(2)
  })

  it('409 with a text it does not know: the generic conflict, no GET, the backend text is not kept', async () => {
    const { result, gets } = await failWith(apiErrorFrom(409, { detail: '<b>Surprise</b>' }))

    expect(result.current.requestStates[1]).toEqual({ phase: 'failed', message: CONFLICT_MESSAGE })
    expect(gets).toHaveLength(1)
  })

  it('429: the fixed message, no GET, and no retry however long it waits', async () => {
    vi.useFakeTimers()
    try {
      const { gets, posts } = controlled()
      const { result } = mount([doc(1)])
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0)
      })
      await act(async () => {
        gets[0].resolve(status(1, NOT_QUEUED))
      })
      run(() => result.current.requestIndexing(1))
      await act(async () => {
        posts[0].reject(apiErrorFrom(429, { error: 'Rate limit exceeded: 5 per 1 minute' }))
      })

      await act(async () => {
        await vi.advanceTimersByTimeAsync(600_000)
      })

      expect(result.current.requestStates[1]).toEqual({ phase: 'failed', message: RATE_LIMITED_MESSAGE })
      expect(posts).toHaveLength(1)
      expect(gets).toHaveLength(1)
    } finally {
      vi.useRealTimers()
    }
  })

  it.each([
    ['a network error', new ApiError('Unable to connect', 0, { kind: 'network' })],
    ['a 500', serverError()],
    ['a 503', apiErrorFrom(503, { detail: 'busy' })],
    ['a success body that is not JSON', new ApiError('Something went wrong.', 202, { kind: 'unknown' })],
  ])('%s: unconfirmed, then exactly one GET', async (name, error) => {
    const { result, gets } = await failWith(error)
    await settle()

    expect(result.current.requestStates[1]).toEqual({ phase: 'failed', message: UNCONFIRMED_MESSAGE })
    expect(gets).toHaveLength(2)
  })

  it.each([
    ['null', null],
    ['undefined', undefined],
    ['a string', 'queued'],
    ['an empty object', {}],
    ['an unknown outcome', { outcome: 'started', indexing: status(1, PENDING) }],
    ['a snapshot of another document', post(2, 'queued', PENDING)],
    ['already_indexed with a pending snapshot', post(1, 'already_indexed', PENDING)],
    ['already_running with an indexed snapshot', post(1, 'already_running')],
    ['queued with a null status', post(1, 'queued', NOT_QUEUED)],
  ])('a 2xx answer that is %s is treated as unconfirmed, with one GET, and is not applied', async (name, body) => {
    const { result, posts, gets } = await mountAnswered([doc(1)], (id) => status(id, NOT_QUEUED))
    run(() => result.current.requestIndexing(1))

    await settleWith(posts[0], body)
    await settle()

    expect(result.current.requestStates[1]).toEqual({ phase: 'failed', message: UNCONFIRMED_MESSAGE })
    expect(gets).toHaveLength(2)
    expect(stateOf(result.current.statuses[1])).toBe('not_queued')
  })

  it('unconfirmed, and the GET fails too: the last snapshot and the message are both kept', async () => {
    const { result, gets } = await failWith(serverError())
    await settle()

    await settleWith(gets[1], serverError())

    expect(stateOf(result.current.statuses[1])).toBe('not_queued')
    expect(result.current.requestStates[1]).toEqual({ phase: 'failed', message: UNCONFIRMED_MESSAGE })
    expect(gets).toHaveLength(2) // and no further GET
  })

  it('unconfirmed, and the GET shows the state: the snapshot is replaced and the message stays', async () => {
    const { result, gets } = await failWith(serverError())
    await settle()

    await settleWith(gets[1], status(1, PENDING))

    expect(stateOf(result.current.statuses[1])).toBe('queued')
    expect(result.current.requestStates[1].message).toBe(UNCONFIRMED_MESSAGE)
  })

  it('anything else: the generic message, no GET', async () => {
    const { result, gets } = await failWith(apiErrorFrom(403, { detail: 'Forbidden' }))

    expect(result.current.requestStates[1]).toEqual({ phase: 'failed', message: OTHER_MESSAGE })
    expect(gets).toHaveLength(1)
  })

  it('a failure of one document does not touch another', async () => {
    const { result, posts, gets } = await mountAnswered([doc(1), doc(2)], (id) => status(id, NOT_QUEUED))
    run(() => {
      result.current.requestIndexing(1)
      result.current.requestIndexing(2)
    })

    await settleWith(forId(posts, 1)[0], serverError())
    await settle()

    expect(result.current.requestStates[1].phase).toBe('failed')
    expect(result.current.requestStates[2]).toEqual({ phase: 'sending' })
    expect(forId(posts, 2)[0].signal.aborted).toBe(false)
    expect(forId(gets, 2)).toHaveLength(1) // only document 1 was refreshed
  })
})

describe('silent endings', () => {
  it('a 401 clears the sending state and shows nothing, with no GET and no retry', async () => {
    const { result, posts, gets } = await mountAnswered([doc(1)], (id) => status(id, NOT_QUEUED))
    run(() => result.current.requestIndexing(1))

    await settleWith(posts[0], unauthorized())
    await settle()

    expect(result.current.requestStates).toEqual({})
    expect(gets).toHaveLength(1)
    expect(posts).toHaveLength(1)
    expect(stateOf(result.current.statuses[1])).toBe('not_queued')
  })

  it('an abort that is still current (the session ended) is silent too', async () => {
    const { result, posts, gets } = await mountAnswered([doc(1)], (id) => status(id, NOT_QUEUED))
    run(() => result.current.requestIndexing(1))

    await settleWith(posts[0], aborted())

    expect(result.current.requestStates).toEqual({})
    expect(gets).toHaveLength(1)
  })
})

describe('the document changes while a POST is in flight', () => {
  it('deleted: the POST is aborted, the late answer and the late failure are ignored', async () => {
    const { result, rerender, posts, gets } = await mountAnswered([doc(1), doc(2)], (id) => status(id, NOT_QUEUED))
    run(() => result.current.requestIndexing(1))

    rerender({ list: [doc(2)] })
    await settle()
    expect(posts[0].signal.aborted).toBe(true)
    await settleWith(posts[0], post(1, 'queued', PENDING))
    await settleWith(posts[0], serverError())

    expect(result.current.requestStates).toEqual({})
    expect(Object.hasOwn(result.current.statuses, 1)).toBe(false)
    expect(gets).toHaveLength(2) // no refresh for a document that is gone
  })

  it.each([['pending'], ['processing'], ['failed'], [null]])(
    'completed → %j: the POST is aborted and nothing is written, shown or refreshed',
    async (next) => {
      const { result, rerender, posts, gets } = await mountAnswered([doc(1)], (id) => status(id, NOT_QUEUED))
      run(() => result.current.requestIndexing(1))

      rerender({ list: [withStatus(1, next)] })
      await settle()
      expect(posts[0].signal.aborted).toBe(true)
      await settleWith(posts[0], serverError()) // would ask for a refresh if it counted

      expect(result.current.requestStates).toEqual({})
      expect(result.current.statuses).toEqual({})
      expect(gets).toHaveLength(1)
    },
  )

  it('a late answer of an earlier completed period cannot reach the document that completes again', async () => {
    const { result, rerender, posts, gets } = await mountAnswered([doc(1)], (id) => status(id, NOT_QUEUED))
    run(() => result.current.requestIndexing(1))
    rerender({ list: [doc(1, 'pending')] })
    await settle()
    rerender({ list: [doc(1)] })
    await settle()
    expect(gets).toHaveLength(2) // the new period asked once
    await settleWith(gets[1], status(1, FAILED))

    await settleWith(posts[0], post(1, 'already_indexed'))

    expect(stateOf(result.current.statuses[1])).toBe('failed')
    expect(result.current.requestStates).toEqual({})
  })

  it('in the new period a click starts a new POST (the aborted one does not block it)', async () => {
    const { result, rerender, posts, gets } = await mountAnswered([doc(1)], (id) => status(id, NOT_QUEUED))
    run(() => result.current.requestIndexing(1))
    rerender({ list: [doc(1, 'pending')] })
    rerender({ list: [doc(1)] })
    await settle()
    await settleWith(gets[1], status(1, NOT_QUEUED))

    run(() => result.current.requestIndexing(1))
    await settle()

    expect(posts).toHaveLength(2)
    expect(posts[1].signal.aborted).toBe(false)
  })

  it('an edit that keeps the document completed does not touch the POST', async () => {
    const { result, rerender, posts } = await mountAnswered([doc(1)], (id) => status(id, NOT_QUEUED))
    run(() => result.current.requestIndexing(1))

    rerender({ list: [doc(1, 'completed', { filename: 'renamed.txt' })] })
    await settle()

    expect(posts[0].signal.aborted).toBe(false)
    expect(result.current.requestStates[1]).toEqual({ phase: 'sending' })
    await settleWith(posts[0], post(1, 'queued', PENDING))
    expect(result.current.requestStates[1]).toEqual({ phase: 'done', outcome: 'queued' })
  })

  it('another document changing does not touch the POST', async () => {
    const { result, rerender, posts } = await mountAnswered([doc(1), doc(2)], (id) => status(id, NOT_QUEUED))
    run(() => result.current.requestIndexing(1))

    rerender({ list: [doc(1), doc(2, 'pending')] })
    await settle()

    expect(posts[0].signal.aborted).toBe(false)
    await settleWith(posts[0], post(1, 'queued', PENDING))
    expect(result.current.requestStates[1]).toEqual({ phase: 'done', outcome: 'queued' })
  })

  it('the sending state of a document that stops being completed is dropped in the same render', async () => {
    const { result, rerender } = await mountAnswered([doc(1)], (id) => status(id, NOT_QUEUED))
    run(() => result.current.requestIndexing(1))

    rerender({ list: [doc(1, 'pending')] })

    expect(result.current.requestStates).toEqual({})
  })
})

describe('leaving the page', () => {
  it('unmounting aborts every POST, and later answers and failures change nothing and report nothing', async () => {
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
    const { result, unmount, posts, gets } = await mountAnswered([doc(1), doc(2)], (id) => status(id, NOT_QUEUED))
    run(() => {
      result.current.requestIndexing(1)
      result.current.requestIndexing(2)
    })

    unmount()

    expect(posts.every((call) => call.signal.aborted)).toBe(true)
    await settleWith(posts[0], post(1, 'queued', PENDING))
    await settleWith(posts[1], serverError())
    await settle()

    expect(gets).toHaveLength(2) // no refresh after unmount
    expect(errorSpy).not.toHaveBeenCalled()
  })
})

describe('under StrictMode', () => {
  it('the replay at mount does not send or abort a POST: a click afterwards works normally', async () => {
    const { result, posts } = await mountAnswered([doc(1)], (id) => status(id, NOT_QUEUED), {
      wrapper: StrictMode,
    })
    expect(posts).toHaveLength(0)

    run(() => result.current.requestIndexing(1))
    await settle()

    expect(posts).toHaveLength(1)
    expect(posts[0].signal.aborted).toBe(false)
    await settleWith(posts[0], post(1, 'queued', PENDING))
    expect(result.current.requestStates[1]).toEqual({ phase: 'done', outcome: 'queued' })
    expect(stateOf(result.current.statuses[1])).toBe('queued')
  })

  it('a failure refresh under StrictMode ends with exactly one new live GET and the answer shown', async () => {
    const { result, posts, gets } = await mountAnswered([doc(1)], (id) => status(id, NOT_QUEUED), {
      wrapper: StrictMode,
    })
    const before = gets.length
    run(() => result.current.requestIndexing(1))
    await settleWith(posts[0], serverError())
    await settle()

    expect(gets).toHaveLength(before + 1)
    expect(gets[gets.length - 1].signal.aborted).toBe(false)
    await settleWith(gets[gets.length - 1], status(1, PENDING))
    expect(stateOf(result.current.statuses[1])).toBe('queued')
  })
})

describe('with the real api.js and session.js', () => {
  it('a 401 on the POST ends the session once (the existing handler runs), and the hook shows nothing', async () => {
    const actual = await vi.importActual('./api')
    getIndexingStatus.mockImplementation(() => new Promise(() => {}))
    requestDocumentIndexing.mockImplementation((...args) => actual.requestDocumentIndexing(...args))
    session.setToken('tok-A')
    const expired = vi.fn()
    session.setSessionExpiredHandler(expired)
    const fetchStub = vi.fn(() =>
      Promise.resolve(
        new Response(JSON.stringify({ detail: 'Invalid or expired token' }), {
          status: 401,
          headers: { 'Content-Type': 'application/json' },
        }),
      ),
    )
    vi.stubGlobal('fetch', fetchStub)

    const { result } = mount([doc(1)])
    await settle()
    run(() => result.current.requestIndexing(1))
    await settle()
    await settle()

    expect(expired).toHaveBeenCalledTimes(1)
    expect(result.current.requestStates).toEqual({})
    expect(session.getToken()).toBeNull()
    expect(fetchStub).toHaveBeenCalledTimes(1)
    const [url, init] = fetchStub.mock.calls[0]
    expect(url.endsWith('/documents/1/indexing')).toBe(true)
    expect(init.method).toBe('POST')
    expect(init.headers).toEqual({ Authorization: 'Bearer tok-A' })
    expect(init.body).toBeUndefined()
  })

  it('a session that ends while the POST is in flight aborts it: silent, and the handler ran once', async () => {
    const actual = await vi.importActual('./api')
    getIndexingStatus.mockImplementation(() => new Promise(() => {}))
    requestDocumentIndexing.mockImplementation((...args) => actual.requestDocumentIndexing(...args))
    session.setToken('tok-A')
    const expired = vi.fn()
    session.setSessionExpiredHandler(expired)
    vi.stubGlobal(
      'fetch',
      vi.fn(
        (url, init) =>
          new Promise((resolve, reject) => {
            init.signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
          }),
      ),
    )

    const { result } = mount([doc(1)])
    await settle()
    run(() => result.current.requestIndexing(1))
    await settle()
    expect(result.current.requestStates[1]).toEqual({ phase: 'sending' })

    act(() => {
      session.endSession('expired')
    })
    await settle()

    expect(expired).toHaveBeenCalledTimes(1)
    expect(result.current.requestStates).toEqual({})
  })
})
