// useIndexingStatuses: one read-only request for each completed document, and what happens to it
// when the document is deleted, stops being completed, completes again, or the page goes away.
// The api module is replaced here (every function but getIndexingStatus is the real one, which the
// one integration test in the session section uses for real).
import { act, renderHook } from '@testing-library/react'
import { StrictMode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { getIndexingStatus } from './api'
import { ApiError } from './apiErrors'
import { describeReadiness } from './documentReadiness'
import * as session from './session'
import { completedDocumentIds, useIndexingStatuses, useIndexingStatusControls } from './useIndexingStatuses'

vi.mock('./api', async () => {
  const actual = await vi.importActual('./api')
  return { ...actual, getIndexingStatus: vi.fn() }
})

// An answer as GET /documents/{id}/indexing sends it: indexed and current.
const answer = (id, extra = {}) => ({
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

const QUEUED = { indexing_status: 'pending', indexed_at: null, index_current: false, published_chunks_present: false }

// Passing undefined as the status would trigger the default, so use withStatus() for that case.
const doc = (id, status = 'completed', extra = {}) => ({
  id,
  filename: `file${id}.txt`,
  description: '',
  processing_status: status,
  ...extra,
})
const withStatus = (id, status) => ({ ...doc(id), processing_status: status })

const aborted = () => new ApiError('Request cancelled.', 0, { kind: 'aborted' })
const unauthorized = () => new ApiError('Invalid token', 401, { kind: 'unauthorized' })
const serverError = () => new ApiError('boom', 500, { kind: 'server_error' })

function deferred() {
  let resolve
  let reject
  const promise = new Promise((promiseResolve, promiseReject) => {
    resolve = promiseResolve
    reject = promiseReject
  })
  return { promise, resolve, reject }
}

// Every call of getIndexingStatus stays pending until the test settles it. `calls` lists them in
// order, each with the id it asked for, the signal it was given and resolve/reject.
function controlled() {
  const calls = []

  getIndexingStatus.mockImplementation((id, options) => {
    const pending = deferred()
    calls.push({ id, signal: options?.signal, resolve: pending.resolve, reject: pending.reject })
    return pending.promise
  })

  return calls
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

function mount(documents, options = {}) {
  return renderHook(({ list }) => useIndexingStatuses(list), { initialProps: { list: documents }, ...options })
}

// What the page would call the indexing state of an entry.
const stateOf = (entry) => describeReadiness({ processingStatus: 'completed', indexing: entry.indexing }).state

const callsFor = (calls, id) => calls.filter((call) => call.id === id)

beforeEach(() => {
  getIndexingStatus.mockReset()
})

afterEach(() => {
  session.setSessionExpiredHandler(null)
})

describe('which documents are asked about', () => {
  it('a completed document is asked once, with its id and an AbortSignal', async () => {
    const calls = controlled()

    mount([doc(7)])
    await settle()

    expect(calls).toHaveLength(1)
    expect(calls[0].id).toBe(7)
    expect(calls[0].signal).toBeInstanceOf(AbortSignal)
    expect(calls[0].signal.aborted).toBe(false)
    expect(getIndexingStatus).toHaveBeenCalledWith(7, { signal: calls[0].signal })
  })

  it.each([['pending'], ['processing'], ['failed'], [null], [undefined], ['archived'], ['']])(
    'a document whose extraction status is %j is never asked about',
    async (status) => {
      const calls = controlled()

      const { result } = mount([withStatus(1, status)])
      await settle()

      expect(calls).toHaveLength(0)
      expect(result.current).toEqual({})
    },
  )

  it('skips documents with an unusable id or shape, and asks about the others', async () => {
    const calls = controlled()

    mount([doc(0), doc(-1), doc(1.5), doc('3'), null, 'x', undefined, doc(4)])
    await settle()

    expect(calls.map((call) => call.id)).toEqual([4])
  })

  it('an empty list, or something that is not a list, asks for nothing and does not fail', async () => {
    const calls = controlled()

    mount([])
    mount(undefined)
    mount(null)
    await settle()

    expect(calls).toHaveLength(0)
  })

  it('each completed document is asked about once, the others not at all', async () => {
    const calls = controlled()

    mount([doc(1), doc(2, 'pending'), doc(3), doc(4, 'failed'), doc(5, null)])
    await settle()

    expect(calls.map((call) => call.id)).toEqual([1, 3])
  })

  it('pending → completed asks once, at that moment', async () => {
    const calls = controlled()
    const { rerender } = mount([doc(1, 'pending')])
    await settle()
    expect(calls).toHaveLength(0)

    rerender({ list: [doc(1, 'processing')] })
    await settle()
    expect(calls).toHaveLength(0)

    rerender({ list: [doc(1, 'completed')] })
    await settle()

    expect(calls).toHaveLength(1)
    expect(calls[0].id).toBe(1)
  })

  it('a document that is added already completed (an upload) is asked once', async () => {
    const calls = controlled()
    const { rerender } = mount([doc(1, null)])
    await settle()

    rerender({ list: [doc(1, null), doc(2, 'completed')] })
    await settle()

    expect(calls.map((call) => call.id)).toEqual([2])
  })
})

describe('no duplicate requests', () => {
  it('re-rendering with a new array of the same documents asks for nothing again', async () => {
    const calls = controlled()
    const { rerender } = mount([doc(1)])
    await settle()

    rerender({ list: [doc(1)] })
    rerender({ list: [{ ...doc(1) }] })
    rerender({ list: [doc(1)] })
    await settle()

    expect(calls).toHaveLength(1)
    expect(calls[0].signal.aborted).toBe(false)
  })

  it('an edit that keeps the document completed does not ask again or cancel', async () => {
    const calls = controlled()
    const { rerender } = mount([doc(1)])
    await settle()

    rerender({ list: [doc(1, 'completed', { filename: 'renamed.txt', description: 'new' })] })
    await settle()

    expect(calls).toHaveLength(1)
    expect(calls[0].signal.aborted).toBe(false)
  })

  it('an edit after the answer arrived does not ask again either', async () => {
    const calls = controlled()
    const { result, rerender } = mount([doc(1)])
    await settleWith(calls[0], answer(1))

    rerender({ list: [doc(1, 'completed', { description: 'new' })] })
    await settle()

    expect(calls).toHaveLength(1)
    expect(result.current[1].phase).toBe('done')
  })

  it('another document completing does not restart a request that is already out', async () => {
    const calls = controlled()
    const { rerender } = mount([doc(1), doc(2, 'pending')])
    await settle()

    rerender({ list: [doc(1), doc(2, 'completed')] })
    await settle()

    expect(callsFor(calls, 1)).toHaveLength(1)
    expect(callsFor(calls, 1)[0].signal.aborted).toBe(false)
    expect(callsFor(calls, 2)).toHaveLength(1)
  })

  it('an answered document is not asked about again when another one completes', async () => {
    const calls = controlled()
    const { result, rerender } = mount([doc(1), doc(2, 'pending')])
    await settleWith(calls[0], answer(1))

    rerender({ list: [doc(1), doc(2, 'completed')] })
    await settle()

    expect(callsFor(calls, 1)).toHaveLength(1)
    expect(result.current[1].phase).toBe('done')
  })

  it('does not ask again by itself: no polling, however long it waits', async () => {
    vi.useFakeTimers()
    try {
      const calls = controlled()
      mount([doc(1)])
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0)
      })
      await act(async () => {
        calls[0].resolve(answer(1, QUEUED))
      })

      await act(async () => {
        await vi.advanceTimersByTimeAsync(600_000)
      })

      expect(calls).toHaveLength(1)
    } finally {
      vi.useRealTimers()
    }
  })
})

describe('what an answer becomes', () => {
  it('while the request is out there is no entry (the document is being checked)', async () => {
    controlled()

    const { result } = mount([doc(1)])
    await settle()

    expect(Object.hasOwn(result.current, 1)).toBe(false)
  })

  it('a good answer is checked by readIndexingStatus and kept', async () => {
    const calls = controlled()
    const { result } = mount([doc(1)])

    await settleWith(calls[0], answer(1))

    expect(result.current[1].phase).toBe('done')
    expect(result.current[1].indexing.ok).toBe(true)
    expect(result.current[1].indexing.status.documentId).toBe(1)
    expect(stateOf(result.current[1])).toBe('ready')
  })

  it.each([
    ['null', null],
    ['undefined', undefined],
    ['an empty object', {}],
    ['an answer for another document', answer(99)],
    ['a field of the wrong type', answer(1, { index_current: 'true' })],
    ['a missing field', (() => { const data = answer(1); delete data.in_progress; return data })()],
    ['a contradiction (a live lease on a finished index)', answer(1, { in_progress: true })],
    ['a string', 'indexed'],
  ])('a malformed answer (%s) is { ok: false }, which reads as unknown and never as ready', async (name, body) => {
    const calls = controlled()
    const { result } = mount([doc(1)])

    await settleWith(calls[0], body)

    expect(result.current[1]).toEqual({ phase: 'done', indexing: { ok: false } })
    expect(stateOf(result.current[1])).toBe('unknown')
    expect(describeReadiness({ processingStatus: 'completed', indexing: result.current[1].indexing }).reason).toBe(
      'malformed',
    )
  })

  it('an unfamiliar future status is valid data that reads as unknown, not ready', async () => {
    const calls = controlled()
    const { result } = mount([doc(1)])

    await settleWith(calls[0], answer(1, { indexing_status: 'archived' }))

    expect(result.current[1].indexing.ok).toBe(true)
    expect(stateOf(result.current[1])).toBe('unknown')
    expect(describeReadiness({ processingStatus: 'completed', indexing: result.current[1].indexing }).reason).toBe(
      'unfamiliar_status',
    )
  })

  it.each([
    ['a server error', serverError()],
    ['a network error', new ApiError('Unable to connect', 0, { kind: 'network' })],
    ['a timeout', new ApiError('Timed out', 0, { kind: 'timeout' })],
    ['a 404', new ApiError('Document not found', 404, { kind: 'not_found' })],
    ['a rate limit', new ApiError('Too many', 429, { kind: 'rate_limited' })],
    ['something that is not an ApiError', new Error('weird')],
  ])('%s is a failed entry, and nothing is asked again', async (name, error) => {
    vi.useFakeTimers()
    try {
      const calls = controlled()
      const { result } = mount([doc(1)])
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0)
      })

      await act(async () => {
        calls[0].reject(error)
      })
      await act(async () => {
        await vi.advanceTimersByTimeAsync(600_000)
      })

      expect(result.current[1]).toEqual({ phase: 'failed' })
      expect(calls).toHaveLength(1)
    } finally {
      vi.useRealTimers()
    }
  })

  it('a call that throws at once is a failed entry too', async () => {
    getIndexingStatus.mockImplementation(() => {
      throw new Error('synchronous')
    })

    const { result } = mount([doc(1)])
    await settle()

    expect(result.current[1]).toEqual({ phase: 'failed' })
  })

  it('one failing document does not affect the others', async () => {
    const calls = controlled()
    const { result } = mount([doc(1), doc(2), doc(3)])

    await settleWith(callsFor(calls, 2)[0], serverError())
    await settleWith(callsFor(calls, 1)[0], answer(1))

    expect(result.current[1].phase).toBe('done')
    expect(result.current[2]).toEqual({ phase: 'failed' })
    expect(Object.hasOwn(result.current, 3)).toBe(false) // still being checked
    expect(callsFor(calls, 3)[0].signal.aborted).toBe(false)

    await settleWith(callsFor(calls, 3)[0], answer(3, QUEUED))

    expect(stateOf(result.current[3])).toBe('queued')
  })

  it('answers of different documents arriving in any order each reach their own document', async () => {
    const calls = controlled()
    const { result } = mount([doc(1), doc(2)])

    await settleWith(callsFor(calls, 2)[0], answer(2, QUEUED))
    await settleWith(callsFor(calls, 1)[0], answer(1))

    expect(stateOf(result.current[1])).toBe('ready')
    expect(stateOf(result.current[2])).toBe('queued')
  })
})

describe('a document that stops being completed', () => {
  it('completed → pending aborts the request that is out, and shows nothing for it', async () => {
    const calls = controlled()
    const { result, rerender } = mount([doc(1)])
    await settle()
    expect(calls[0].signal.aborted).toBe(false)

    rerender({ list: [doc(1, 'pending')] })
    await settle()

    expect(calls[0].signal.aborted).toBe(true)
    expect(result.current).toEqual({})
  })

  it('completed → pending drops an entry that had already arrived', async () => {
    const calls = controlled()
    const { result, rerender } = mount([doc(1)])
    await settleWith(calls[0], answer(1))
    expect(result.current[1].phase).toBe('done')

    rerender({ list: [doc(1, 'pending')] })

    expect(Object.hasOwn(result.current, 1)).toBe(false)
  })

  it.each([['pending'], ['processing'], ['failed'], [null], [undefined]])(
    'completed → %j retires the request: aborted, no entry, and the late answer is ignored',
    async (status) => {
      const calls = controlled()
      const { result, rerender } = mount([doc(1)])
      await settle()

      rerender({ list: [withStatus(1, status)] })
      await settle()
      await settleWith(calls[0], answer(1))

      expect(calls[0].signal.aborted).toBe(true)
      expect(result.current).toEqual({})
      expect(calls).toHaveLength(1)
    },
  )

  it('a late failure of the retired request is ignored too', async () => {
    const calls = controlled()
    const { result, rerender } = mount([doc(1)])
    await settle()
    rerender({ list: [doc(1, 'pending')] })
    await settle()

    await settleWith(calls[0], serverError())
    await settleWith(calls[0], aborted())

    expect(result.current).toEqual({})
  })

  it('the retired document is not asked about again while it stays not completed', async () => {
    const calls = controlled()
    const { rerender } = mount([doc(1)])
    await settle()

    rerender({ list: [doc(1, 'pending')] })
    rerender({ list: [doc(1, 'pending', { description: 'x' })] })
    rerender({ list: [doc(1, 'processing')] })
    await settle()

    expect(calls).toHaveLength(1)
  })

  it('another document is not touched by the transition: not aborted, and its answer is applied', async () => {
    const calls = controlled()
    const { result, rerender } = mount([doc(1), doc(2)])
    await settle()

    rerender({ list: [doc(1, 'pending'), doc(2)] })
    await settle()

    expect(callsFor(calls, 1)[0].signal.aborted).toBe(true)
    expect(callsFor(calls, 2)[0].signal.aborted).toBe(false)
    expect(callsFor(calls, 2)).toHaveLength(1)

    await settleWith(callsFor(calls, 2)[0], answer(2))

    expect(stateOf(result.current[2])).toBe('ready')
    expect(Object.hasOwn(result.current, 1)).toBe(false)
  })

  it('an answered neighbour keeps its entry through the transition', async () => {
    const calls = controlled()
    const { result, rerender } = mount([doc(1), doc(2)])
    await settleWith(callsFor(calls, 2)[0], answer(2))

    rerender({ list: [doc(1, 'pending'), doc(2)] })
    await settle()

    expect(stateOf(result.current[2])).toBe('ready')
  })
})

describe('a document that completes again', () => {
  it('completed → pending → completed asks once more, with a new request', async () => {
    const calls = controlled()
    const { rerender } = mount([doc(1)])
    await settle()

    rerender({ list: [doc(1, 'pending')] })
    await settle()
    rerender({ list: [doc(1, 'completed')] })
    await settle()

    expect(calls).toHaveLength(2)
    expect(calls[0].id).toBe(1)
    expect(calls[1].id).toBe(1)
    expect(calls[0].signal).not.toBe(calls[1].signal)
    expect(calls[0].signal.aborted).toBe(true)
    expect(calls[1].signal.aborted).toBe(false)
  })

  it('a late answer of the earlier period cannot overwrite the new one (it arrives after it)', async () => {
    const calls = controlled()
    const { result, rerender } = mount([doc(1)])
    await settle()
    rerender({ list: [doc(1, 'pending')] })
    await settle()
    rerender({ list: [doc(1, 'completed')] })
    await settle()

    await settleWith(calls[1], answer(1, QUEUED))
    expect(stateOf(result.current[1])).toBe('queued')

    await settleWith(calls[0], answer(1)) // the earlier period's answer: indexed

    expect(stateOf(result.current[1])).toBe('queued')
  })

  it('a late answer of the earlier period cannot show up first either (it arrives before it)', async () => {
    const calls = controlled()
    const { result, rerender } = mount([doc(1)])
    await settle()
    rerender({ list: [doc(1, 'pending')] })
    await settle()
    rerender({ list: [doc(1, 'completed')] })
    await settle()

    await settleWith(calls[0], answer(1))

    expect(Object.hasOwn(result.current, 1)).toBe(false) // still checking: only the new request counts

    await settleWith(calls[1], answer(1, QUEUED))

    expect(stateOf(result.current[1])).toBe('queued')
  })

  it('a late FAILURE of the earlier period cannot replace the new answer', async () => {
    const calls = controlled()
    const { result, rerender } = mount([doc(1)])
    await settle()
    rerender({ list: [doc(1, 'pending')] })
    await settle()
    rerender({ list: [doc(1, 'completed')] })
    await settle()

    await settleWith(calls[1], answer(1))
    await settleWith(calls[0], serverError())
    await settleWith(calls[0], unauthorized())

    expect(stateOf(result.current[1])).toBe('ready')
  })

  it('the old entry does not come back for the new period: it is "checking" until the new answer', async () => {
    const calls = controlled()
    const { result, rerender } = mount([doc(1)])
    await settleWith(calls[0], answer(1))
    expect(stateOf(result.current[1])).toBe('ready')

    rerender({ list: [doc(1, 'pending')] })
    rerender({ list: [doc(1, 'completed')] })
    await settle()

    expect(Object.hasOwn(result.current, 1)).toBe(false)
  })

  it('works for several periods in a row', async () => {
    const calls = controlled()
    const { result, rerender } = mount([doc(1)])

    for (let period = 0; period < 3; period += 1) {
      await settle()
      rerender({ list: [doc(1, 'pending')] })
      await settle()
      rerender({ list: [doc(1, 'completed')] })
    }
    await settle()
    await settleWith(calls[calls.length - 1], answer(1, QUEUED))

    expect(calls).toHaveLength(4)
    expect(calls.slice(0, 3).every((call) => call.signal.aborted)).toBe(true)
    expect(calls[3].signal.aborted).toBe(false)
    expect(stateOf(result.current[1])).toBe('queued')
  })
})

describe('a document that is deleted', () => {
  it('aborts the request that is out, and a late answer is ignored', async () => {
    const calls = controlled()
    const { result, rerender } = mount([doc(1), doc(2)])
    await settle()

    rerender({ list: [doc(2)] })
    await settle()
    await settleWith(callsFor(calls, 1)[0], answer(1))

    expect(callsFor(calls, 1)[0].signal.aborted).toBe(true)
    expect(callsFor(calls, 2)[0].signal.aborted).toBe(false)
    expect(Object.hasOwn(result.current, 1)).toBe(false)
  })

  it('removes an entry that had arrived', async () => {
    const calls = controlled()
    const { result, rerender } = mount([doc(1), doc(2)])
    await settleWith(callsFor(calls, 1)[0], answer(1))

    rerender({ list: [doc(2)] })

    expect(Object.hasOwn(result.current, 1)).toBe(false)
  })

  it('emptying the list aborts everything', async () => {
    const calls = controlled()
    const { result, rerender } = mount([doc(1), doc(2)])
    await settle()

    rerender({ list: [] })
    await settle()

    expect(calls.every((call) => call.signal.aborted)).toBe(true)
    expect(result.current).toEqual({})
  })
})

describe('leaving the page', () => {
  it('unmounting aborts every outstanding request, and later answers change nothing', async () => {
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
    const calls = controlled()
    const { unmount } = mount([doc(1), doc(2), doc(3)])
    await settle()
    await settleWith(callsFor(calls, 3)[0], answer(3)) // one has already been answered

    unmount()

    expect(calls.every((call) => call.signal.aborted)).toBe(true)

    await settleWith(callsFor(calls, 1)[0], answer(1))
    await settleWith(callsFor(calls, 2)[0], serverError())

    expect(errorSpy).not.toHaveBeenCalled()
  })
})

describe('under StrictMode (mount, clean up, mount again)', () => {
  it('the first request is aborted, the second stays active, and only the second can reach the screen', async () => {
    const calls = controlled()
    const { result } = mount([doc(1)], { wrapper: StrictMode })
    await settle()

    // The replay started a second request. (How many are started is React's business; what matters
    // is that all but the last are cancelled and the last one is alive.)
    expect(calls.length).toBeGreaterThanOrEqual(2)
    const first = calls[0]
    const last = calls[calls.length - 1]
    expect(first.signal.aborted).toBe(true)
    expect(last.signal.aborted).toBe(false)
    expect(calls.slice(0, -1).every((call) => call.signal.aborted)).toBe(true)

    // The first request answers: nothing shows, the document is still being checked.
    await settleWith(first, answer(1))
    expect(Object.hasOwn(result.current, 1)).toBe(false)

    // The second answers: that is what shows.
    await settleWith(last, answer(1, QUEUED))
    expect(stateOf(result.current[1])).toBe('queued')

    // An answer of the first request that comes even later changes nothing.
    await settleWith(first, answer(1, { indexing_status: 'failed', indexing_error: 'x' }))
    expect(stateOf(result.current[1])).toBe('queued')
  })

  it('ends up answered, not stuck on "checking"', async () => {
    getIndexingStatus.mockImplementation((id) => Promise.resolve(answer(id)))

    const { result } = mount([doc(1), doc(2)], { wrapper: StrictMode })
    await settle()

    expect(stateOf(result.current[1])).toBe('ready')
    expect(stateOf(result.current[2])).toBe('ready')
  })

  it('a transition after the replay still retires and restarts correctly', async () => {
    const calls = controlled()
    const { result, rerender } = mount([doc(1)], { wrapper: StrictMode })
    await settle()
    const before = calls.length

    rerender({ list: [doc(1, 'pending')] })
    await settle()
    expect(calls[before - 1].signal.aborted).toBe(true)

    rerender({ list: [doc(1, 'completed')] })
    await settle()
    expect(calls.length).toBeGreaterThan(before)
    const fresh = calls[calls.length - 1]
    expect(fresh.signal.aborted).toBe(false)

    await settleWith(fresh, answer(1))
    expect(stateOf(result.current[1])).toBe('ready')
  })
})

describe('the session ending (HTTP 401 and aborts the hook did not cause)', () => {
  it('a 401 is a silent entry: not shown as a failure, and nothing is asked again', async () => {
    vi.useFakeTimers()
    try {
      const calls = controlled()
      const { result } = mount([doc(1)])
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0)
      })

      await act(async () => {
        calls[0].reject(unauthorized())
      })
      await act(async () => {
        await vi.advanceTimersByTimeAsync(600_000)
      })

      expect(result.current[1]).toEqual({ phase: 'silent' })
      expect(calls).toHaveLength(1)
    } finally {
      vi.useRealTimers()
    }
  })

  it('a 401 with a status but another kind is still silent (the session is what ended)', async () => {
    const calls = controlled()
    const { result } = mount([doc(1)])
    await settle()

    await settleWith(calls[0], new ApiError('x', 401, { kind: 'unknown' }))

    expect(result.current[1]).toEqual({ phase: 'silent' })
  })

  it('an abort that is still current (the session ended) is a silent entry', async () => {
    const calls = controlled()
    const { result } = mount([doc(1)])
    await settle()

    await settleWith(calls[0], aborted())

    expect(result.current[1]).toEqual({ phase: 'silent' })
    expect(calls).toHaveLength(1)
  })

  it('an abort that the hook caused (a retired request) never shows anything', async () => {
    const calls = controlled()
    const { result, rerender } = mount([doc(1)])
    await settle()
    rerender({ list: [doc(1, 'pending')] })
    await settle()

    await settleWith(calls[0], aborted())

    expect(result.current).toEqual({})
  })

  it('unmounting never turns into an entry', async () => {
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
    const calls = controlled()
    const { unmount } = mount([doc(1)])
    await settle()

    unmount()
    await settleWith(calls[0], aborted())

    expect(errorSpy).not.toHaveBeenCalled()
  })

  it('with the real api and session, a 401 ends the session once (the existing handler runs) and the hook shows nothing', async () => {
    const actual = await vi.importActual('./api')
    getIndexingStatus.mockImplementation((...args) => actual.getIndexingStatus(...args))
    session.setToken('tok-A')
    const expired = vi.fn()
    session.setSessionExpiredHandler(expired)
    const fetchStub = vi.fn((url, init) =>
      url.endsWith('/documents/1/indexing')
        ? Promise.resolve(
            new Response(JSON.stringify({ detail: 'Invalid token' }), {
              status: 401,
              headers: { 'Content-Type': 'application/json' },
            }),
          )
        : new Promise((resolve, reject) => {
            init.signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
          }),
    )
    vi.stubGlobal('fetch', fetchStub)

    const { result } = mount([doc(1), doc(2)])
    await settle()
    await settle()

    // The helper ended the session by itself, once; the hook did not suppress or repeat it.
    expect(expired).toHaveBeenCalledTimes(1)
    // The 401 request is silent, and so is the other request, which the session end aborted.
    expect(result.current[1]).toEqual({ phase: 'silent' })
    expect(result.current[2]).toEqual({ phase: 'silent' })
    expect(session.getToken()).toBeNull()
    // Each document was asked about exactly once, with the token, and never again.
    expect(fetchStub).toHaveBeenCalledTimes(2)
    expect(fetchStub.mock.calls.map(([url]) => url.replace(/^.*\/documents/, '/documents')).sort()).toEqual([
      '/documents/1/indexing',
      '/documents/2/indexing',
    ])
    for (const [, init] of fetchStub.mock.calls) {
      expect(init.method).toBe('GET')
      expect(init.headers).toEqual({ Authorization: 'Bearer tok-A' })
    }
  })
})

// ---- The controls added for the "request indexing" action (F1.8.3) ----------------------------

function mountControls(documents, options = {}) {
  return renderHook(({ list }) => useIndexingStatusControls(list), { initialProps: { list: documents }, ...options })
}

const run = (fn) => {
  let value
  act(() => {
    value = fn()
  })
  return value
}

describe('completedDocumentIds', () => {
  it('lists the ids of completed documents with a usable id, ascending', () => {
    expect(
      completedDocumentIds([doc(5), doc(2), doc(9, 'pending'), doc(0), doc(-1), doc(1.5), null, 'x', doc(3)]),
    ).toEqual([2, 3, 5])
  })

  it('is empty for anything that is not a list', () => {
    expect(completedDocumentIds(undefined)).toEqual([])
    expect(completedDocumentIds(null)).toEqual([])
    expect(completedDocumentIds({})).toEqual([])
  })
})

describe('useIndexingStatusControls: shape', () => {
  it('returns the statuses and three functions; useIndexingStatuses still returns only the statuses', async () => {
    const calls = controlled()
    const controls = mountControls([doc(1)])
    const plain = mount([doc(1)])
    await settle()
    await settleWith(calls[0], answer(1))
    await settleWith(calls[1], answer(1))

    expect(Object.keys(controls.result.current).sort()).toEqual(['applyAnswer', 'claim', 'refresh', 'statuses'])
    expect(typeof controls.result.current.applyAnswer).toBe('function')
    expect(Object.keys(plain.result.current)).toEqual(['1'])
    expect(controls.result.current.statuses).toEqual(plain.result.current)
  })

  it('the functions keep their identity across renders', async () => {
    controlled()
    const { result, rerender } = mountControls([doc(1)])
    await settle()
    const first = result.current

    rerender({ list: [doc(1, 'completed', { description: 'x' })] })

    expect(result.current.applyAnswer).toBe(first.applyAnswer)
    expect(result.current.refresh).toBe(first.refresh)
    expect(result.current.claim).toBe(first.claim)
  })
})

describe('claim', () => {
  it('takes the authority: the GET in flight is aborted and its answer is dropped', async () => {
    const calls = controlled()
    const { result } = mountControls([doc(1)])
    await settle()

    const ticket = run(() => result.current.claim(1))
    await settleWith(calls[0], answer(1))

    expect(ticket).toBeInstanceOf(AbortController)
    expect(ticket.signal.aborted).toBe(false)
    expect(calls[0].signal.aborted).toBe(true)
    expect(Object.hasOwn(result.current.statuses, 1)).toBe(false)
    expect(calls).toHaveLength(1) // claiming sends nothing
  })

  it('leaves an entry that is already there as it is', async () => {
    const calls = controlled()
    const { result } = mountControls([doc(1)])
    await settleWith(calls[0], answer(1))

    run(() => result.current.claim(1))

    expect(stateOf(result.current.statuses[1])).toBe('ready')
  })

  it.each([['pending'], ['processing'], ['failed'], [null]])(
    'is null for a document that is %j, and for one that is not in the list',
    async (status) => {
      const calls = controlled()
      const { result } = mountControls([withStatus(1, status), doc(2)])
      await settle()

      expect(run(() => result.current.claim(1))).toBeNull()
      expect(run(() => result.current.claim(99))).toBeNull()
      expect(calls).toHaveLength(1) // only document 2 was ever asked about
      expect(calls[0].signal.aborted).toBe(false)
    },
  )

  it('does not touch another document', async () => {
    const calls = controlled()
    const { result } = mountControls([doc(1), doc(2)])
    await settle()

    run(() => result.current.claim(1))

    expect(callsFor(calls, 1)[0].signal.aborted).toBe(true)
    expect(callsFor(calls, 2)[0].signal.aborted).toBe(false)
    await settleWith(callsFor(calls, 2)[0], answer(2))
    expect(stateOf(result.current.statuses[2])).toBe('ready')
  })
})

describe('applyAnswer', () => {
  it('without a ticket: aborts the older GET and writes the validated snapshot', async () => {
    const calls = controlled()
    const { result } = mountControls([doc(1)])
    await settle()

    const written = run(() => result.current.applyAnswer(1, answer(1, QUEUED)))

    expect(written).toBe(true)
    expect(calls[0].signal.aborted).toBe(true)
    expect(result.current.statuses[1].phase).toBe('done')
    expect(stateOf(result.current.statuses[1])).toBe('queued')
  })

  it('an older GET that resolves AFTER it cannot overwrite the snapshot', async () => {
    const calls = controlled()
    const { result } = mountControls([doc(1)])
    await settle()
    run(() => result.current.applyAnswer(1, answer(1, QUEUED)))

    await settleWith(calls[0], answer(1))
    await settleWith(calls[0], serverError())

    expect(stateOf(result.current.statuses[1])).toBe('queued')
  })

  it('an older GET that resolved BEFORE it is simply replaced', async () => {
    const calls = controlled()
    const { result } = mountControls([doc(1)])
    await settleWith(calls[0], answer(1))

    run(() => result.current.applyAnswer(1, answer(1, QUEUED)))

    expect(stateOf(result.current.statuses[1])).toBe('queued')
  })

  it('a malformed snapshot is written as { ok: false } (unknown), never as a state', async () => {
    controlled()
    const { result } = mountControls([doc(1)])
    await settle()

    run(() => result.current.applyAnswer(1, { indexing_status: 'indexed' }))

    expect(result.current.statuses[1]).toEqual({ phase: 'done', indexing: { ok: false } })
  })

  it('a snapshot of another document is malformed for this one', async () => {
    controlled()
    const { result } = mountControls([doc(1)])
    await settle()

    run(() => result.current.applyAnswer(1, answer(2)))

    expect(result.current.statuses[1]).toEqual({ phase: 'done', indexing: { ok: false } })
  })

  it.each([['pending'], ['processing'], ['failed'], [null]])(
    'writes nothing for a document that is %j, or one that is unknown',
    async (status) => {
      controlled()
      const { result } = mountControls([withStatus(1, status)])
      await settle()

      expect(run(() => result.current.applyAnswer(1, answer(1)))).toBe(false)
      expect(run(() => result.current.applyAnswer(99, answer(99)))).toBe(false)
      expect(result.current.statuses).toEqual({})
    },
  )

  it('does not touch another document', async () => {
    const calls = controlled()
    const { result } = mountControls([doc(1), doc(2)])
    await settle()

    run(() => result.current.applyAnswer(1, answer(1)))

    expect(callsFor(calls, 2)[0].signal.aborted).toBe(false)
    expect(Object.hasOwn(result.current.statuses, 2)).toBe(false)
  })

  describe('with a ticket', () => {
    it('writes while the ticket holds the authority', async () => {
      controlled()
      const { result } = mountControls([doc(1)])
      await settle()
      const ticket = run(() => result.current.claim(1))

      expect(run(() => result.current.applyAnswer(1, answer(1, QUEUED), ticket))).toBe(true)
      expect(stateOf(result.current.statuses[1])).toBe('queued')
    })

    it('does not write once a later claim took the authority', async () => {
      controlled()
      const { result } = mountControls([doc(1)])
      await settle()
      const first = run(() => result.current.claim(1))
      const second = run(() => result.current.claim(1))

      expect(first.signal.aborted).toBe(true)
      expect(run(() => result.current.applyAnswer(1, answer(1, QUEUED), first))).toBe(false)
      expect(result.current.statuses).toEqual({})
      expect(run(() => result.current.applyAnswer(1, answer(1), second))).toBe(true)
      expect(stateOf(result.current.statuses[1])).toBe('ready')
    })

    it('does not write once a refresh took the authority', async () => {
      const calls = controlled()
      const { result } = mountControls([doc(1)])
      await settle()
      const ticket = run(() => result.current.claim(1))
      run(() => result.current.refresh(1))

      expect(run(() => result.current.applyAnswer(1, answer(1, QUEUED), ticket))).toBe(false)
      await settleWith(calls[1], answer(1))
      expect(stateOf(result.current.statuses[1])).toBe('ready')
    })

    it('does not write once an answer without a ticket took the authority', async () => {
      controlled()
      const { result } = mountControls([doc(1)])
      await settle()
      const ticket = run(() => result.current.claim(1))
      run(() => result.current.applyAnswer(1, answer(1)))

      expect(run(() => result.current.applyAnswer(1, answer(1, QUEUED), ticket))).toBe(false)
      expect(stateOf(result.current.statuses[1])).toBe('ready')
    })

    it.each([['pending'], ['processing'], ['failed'], [null]])(
      'does not write once the document is %j: the ticket is aborted with the rest',
      async (status) => {
        controlled()
        const { result, rerender } = mountControls([doc(1)])
        await settle()
        const ticket = run(() => result.current.claim(1))

        rerender({ list: [withStatus(1, status)] })

        expect(ticket.signal.aborted).toBe(true)
        expect(run(() => result.current.applyAnswer(1, answer(1), ticket))).toBe(false)
        expect(result.current.statuses).toEqual({})
      },
    )

    it('does not write after the document was deleted, and a document that completes again is a new period', async () => {
      const calls = controlled()
      const { result, rerender } = mountControls([doc(1)])
      await settle()
      const ticket = run(() => result.current.claim(1))

      rerender({ list: [] })
      rerender({ list: [doc(1)] })
      await settle()

      expect(run(() => result.current.applyAnswer(1, answer(1, QUEUED), ticket))).toBe(false)
      expect(calls).toHaveLength(2) // the new period asked once
      await settleWith(calls[1], answer(1))
      expect(stateOf(result.current.statuses[1])).toBe('ready')
    })

    it('does not write after unmount (and nothing is reported)', async () => {
      const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
      controlled()
      const { result, unmount } = mountControls([doc(1)])
      await settle()
      const ticket = run(() => result.current.claim(1))
      const { applyAnswer } = result.current

      unmount()

      expect(ticket.signal.aborted).toBe(true)
      expect(applyAnswer(1, answer(1), ticket)).toBe(false)
      expect(errorSpy).not.toHaveBeenCalled()
    })
  })
})

describe('refresh', () => {
  it('starts exactly one new GET and aborts the older one', async () => {
    const calls = controlled()
    const { result } = mountControls([doc(1)])
    await settle()

    const started = run(() => result.current.refresh(1))
    await settle()

    expect(started).toBe(true)
    expect(calls).toHaveLength(2)
    expect(calls[1].id).toBe(1)
    expect(calls[1].signal).toBeInstanceOf(AbortSignal)
    expect(calls[0].signal.aborted).toBe(true)
    expect(calls[1].signal.aborted).toBe(false)
  })

  it('applies the new answer, and an older GET cannot overwrite it (either order)', async () => {
    const calls = controlled()
    const { result } = mountControls([doc(1)])
    await settle()
    run(() => result.current.refresh(1))
    await settle()

    await settleWith(calls[1], answer(1, QUEUED))
    await settleWith(calls[0], answer(1))
    await settleWith(calls[0], serverError())

    expect(stateOf(result.current.statuses[1])).toBe('queued')
  })

  it('an older GET that arrives before the new one shows nothing yet', async () => {
    const calls = controlled()
    const { result } = mountControls([doc(1)])
    await settle()
    run(() => result.current.refresh(1))
    await settle()

    await settleWith(calls[0], answer(1))

    expect(Object.hasOwn(result.current.statuses, 1)).toBe(false)
  })

  it('an older GET cannot overwrite a newer GET after two refreshes', async () => {
    const calls = controlled()
    const { result } = mountControls([doc(1)])
    await settle()
    run(() => result.current.refresh(1))
    await settle()
    run(() => result.current.refresh(1))
    await settle()

    await settleWith(calls[2], answer(1, QUEUED))
    await settleWith(calls[1], answer(1))
    await settleWith(calls[0], answer(1, { indexing_status: 'failed', indexing_error: 'x' }))

    expect(calls).toHaveLength(3)
    expect(stateOf(result.current.statuses[1])).toBe('queued')
  })

  it('an older GET cannot overwrite a newer POST snapshot', async () => {
    const calls = controlled()
    const { result } = mountControls([doc(1)])
    await settle()
    run(() => result.current.applyAnswer(1, answer(1, QUEUED)))

    await settleWith(calls[0], answer(1))

    expect(stateOf(result.current.statuses[1])).toBe('queued')
  })

  it('a POST snapshot applied after a refresh replaces it, and the refresh answer is then ignored', async () => {
    const calls = controlled()
    const { result } = mountControls([doc(1)])
    await settle()
    run(() => result.current.refresh(1))
    await settle()
    run(() => result.current.applyAnswer(1, answer(1, QUEUED)))

    await settleWith(calls[1], answer(1))

    expect(stateOf(result.current.statuses[1])).toBe('queued')
  })

  describe('when the new GET fails', () => {
    it.each([
      ['a server error', serverError()],
      ['a network error', new ApiError('Unable to connect', 0, { kind: 'network' })],
      ['a 401', unauthorized()],
      ['a session abort', aborted()],
    ])('%s keeps the last known snapshot', async (name, error) => {
      const calls = controlled()
      const { result } = mountControls([doc(1)])
      await settleWith(calls[0], answer(1))
      run(() => result.current.refresh(1))
      await settle()

      await settleWith(calls[1], error)

      expect(stateOf(result.current.statuses[1])).toBe('ready')
    })

    it('records the failure when there was no snapshot to keep', async () => {
      const calls = controlled()
      const { result } = mountControls([doc(1)])
      await settle()
      run(() => result.current.refresh(1))
      await settle()

      await settleWith(calls[1], serverError())

      expect(result.current.statuses[1]).toEqual({ phase: 'failed' })
    })

    it('does not retry', async () => {
      vi.useFakeTimers()
      try {
        const calls = controlled()
        const { result } = mountControls([doc(1)])
        await act(async () => {
          await vi.advanceTimersByTimeAsync(0)
        })
        run(() => result.current.refresh(1))
        await act(async () => {
          calls[1].reject(serverError())
        })
        await act(async () => {
          await vi.advanceTimersByTimeAsync(600_000)
        })

        expect(calls).toHaveLength(2)
      } finally {
        vi.useRealTimers()
      }
    })
  })

  it.each([['pending'], ['processing'], ['failed'], [null]])(
    'does nothing for a document that is %j, or one that is unknown',
    async (status) => {
      const calls = controlled()
      const { result } = mountControls([withStatus(1, status)])
      await settle()

      expect(run(() => result.current.refresh(1))).toBe(false)
      expect(run(() => result.current.refresh(99))).toBe(false)
      expect(calls).toHaveLength(0)
    },
  )

  it('does not touch another document', async () => {
    const calls = controlled()
    const { result } = mountControls([doc(1), doc(2)])
    await settle()

    run(() => result.current.refresh(1))
    await settle()

    expect(callsFor(calls, 1)).toHaveLength(2)
    expect(callsFor(calls, 2)).toHaveLength(1)
    expect(callsFor(calls, 2)[0].signal.aborted).toBe(false)
    await settleWith(callsFor(calls, 2)[0], answer(2, QUEUED))
    expect(stateOf(result.current.statuses[2])).toBe('queued')
  })

  it('after the document stops being completed, its refresh is aborted and ignored', async () => {
    const calls = controlled()
    const { result, rerender } = mountControls([doc(1)])
    await settle()
    run(() => result.current.refresh(1))
    await settle()

    rerender({ list: [doc(1, 'pending')] })
    await settleWith(calls[1], answer(1))

    expect(calls[1].signal.aborted).toBe(true)
    expect(result.current.statuses).toEqual({})
  })
})

describe('the controls under StrictMode', () => {
  it('still work after the replay: claim, apply and refresh act on the live request', async () => {
    const calls = controlled()
    const { result } = mountControls([doc(1)], { wrapper: StrictMode })
    await settle()
    const live = calls[calls.length - 1]
    expect(live.signal.aborted).toBe(false)

    const ticket = run(() => result.current.claim(1))
    expect(live.signal.aborted).toBe(true)
    expect(run(() => result.current.applyAnswer(1, answer(1, QUEUED), ticket))).toBe(true)
    expect(stateOf(result.current.statuses[1])).toBe('queued')

    const before = calls.length
    run(() => result.current.refresh(1))
    await settle()
    expect(calls).toHaveLength(before + 1)
    await settleWith(calls[calls.length - 1], answer(1))
    expect(stateOf(result.current.statuses[1])).toBe('ready')
  })
})
