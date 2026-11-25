// The hook that owns the open citation and its request: what is asked for, what it does with each
// answer, and that no old answer, cancelled request or second click can change what is selected.
// getCitationSpan is replaced here; nothing reaches the network.
import { act, renderHook } from '@testing-library/react'
import { StrictMode } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { getCitationSpan } from './api'
import { ApiError, apiErrorFrom } from './apiErrors'
import { describeSpanFailure } from './conversationData'
import { useCitationSource } from './useCitationSource'

vi.mock('./api', () => ({ getCitationSpan: vi.fn() }))

const aborted = () => new ApiError('Request cancelled.', 0, { kind: 'aborted' })

// Replaces getCitationSpan with a version whose answers the test decides. Every call is recorded.
// By default an abort rejects the call as `aborted`, as api.js does; with rejectOnAbort: false the
// call ignores the abort, so a test can deliver an answer that arrives AFTER the cancellation.
function serve({ rejectOnAbort = true } = {}) {
  const calls = []

  vi.mocked(getCitationSpan).mockImplementation((conversationId, messageId, ordinal, options) => {
    const call = { conversationId, messageId, ordinal, options, signal: options?.signal }

    call.promise = new Promise((resolve, reject) => {
      call.resolve = resolve
      call.reject = reject

      if (rejectOnAbort) {
        options.signal.addEventListener('abort', () => reject(aborted()), { once: true })
      }
    })
    calls.push(call)

    return call.promise
  })

  return calls
}

// The body of a successful response.
const body = (ordinal, marker, extra = {}) => ({
  document_id: 71,
  filename: 'handbook.pdf',
  ordinal,
  marker,
  chunk_index: 3,
  start_offset: 10,
  end_offset: 40,
  page_start: null,
  page_end: null,
  source_version: 1,
  span_sha256: 'a'.repeat(64),
  text: `Passage ${ordinal}`,
  verified: true,
  ...extra,
})

// Three different citations: A and B are in one message (the ordinal and the marker differ), C is
// the same ordinal in another message.
const A = { messageId: 8, ordinal: 2, marker: 5 }
const B = { messageId: 8, ordinal: 1, marker: 9 }
const C = { messageId: 10, ordinal: 2, marker: 5 }

const flush = () => act(async () => {})

function setup(conversationId = 12, options = {}) {
  return renderHook(({ id }) => useCitationSource(id), { initialProps: { id: conversationId }, ...options })
}

// Runs a call of the hook inside act, and lets the promises that follow settle.
const run = async (callback) => {
  await act(async () => {
    callback()
  })
}

function makeTrigger() {
  const button = document.createElement('button')
  document.body.appendChild(button)

  return button
}

beforeEach(() => {
  vi.mocked(getCitationSpan).mockReset()
})

describe('before anything is opened', () => {
  it('is idle, and has asked for nothing', () => {
    const calls = serve()
    const { result } = setup()

    expect(result.current).toMatchObject({ selection: null, status: 'idle', source: null, failure: null })
    expect(calls).toHaveLength(0)
    expect(getCitationSpan).not.toHaveBeenCalled()
  })

  it('keeps the same open, retry, close and reset functions from one render to the next', async () => {
    serve()
    const { result } = setup()
    const first = { ...result.current }

    await run(() => result.current.open(A))

    for (const name of ['open', 'retry', 'close', 'reset']) {
      expect(result.current[name]).toBe(first[name])
    }
  })
})

describe('opening a citation', () => {
  it('asks for the ordinal of the message in this conversation, with a signal, and is loading', async () => {
    const calls = serve()
    const { result } = setup(12)

    await run(() => result.current.open(A))

    expect(getCitationSpan).toHaveBeenCalledTimes(1)
    expect(getCitationSpan).toHaveBeenCalledWith(12, 8, 2, { signal: expect.any(AbortSignal) })
    expect(calls[0].signal.aborted).toBe(false)
    expect(result.current.status).toBe('loading')
    expect(result.current.selection).toEqual({ conversationId: 12, messageId: 8, ordinal: 2, marker: 5 })
    expect(result.current.source).toBeNull()
    expect(result.current.failure).toBeNull()
  })

  it('sends the ordinal, never the marker', async () => {
    const calls = serve()
    const { result } = setup()

    await run(() => result.current.open({ messageId: 8, ordinal: 2, marker: 7 }))

    expect(calls[0].ordinal).toBe(2)
    expect(vi.mocked(getCitationSpan).mock.calls[0]).not.toContain(7)
  })

  it('shows the passage when the answer is valid', async () => {
    const calls = serve()
    const { result } = setup()

    await run(() => result.current.open(A))
    await act(async () => calls[0].resolve(body(2, 5, { page_start: 3, page_end: 4 })))

    expect(result.current.status).toBe('ready')
    expect(result.current.source).toEqual({ filename: 'handbook.pdf', pages: 'pages 3–4', text: 'Passage 2' })
    expect(result.current.failure).toBeNull()
    expect(result.current.selection).toMatchObject({ messageId: 8, ordinal: 2, marker: 5 })
  })

  it('hands on the filename, pages and text only', async () => {
    const calls = serve()
    const { result } = setup()

    await run(() => result.current.open(A))
    await act(async () => calls[0].resolve(body(2, 5)))

    expect(Object.keys(result.current.source).sort()).toEqual(['filename', 'pages', 'text'])
  })

  it('keeps a whitespace-only passage as it is', async () => {
    const calls = serve()
    const { result } = setup()

    await run(() => result.current.open(A))
    await act(async () => calls[0].resolve(body(2, 5, { text: ' \n ' })))

    expect(result.current.status).toBe('ready')
    expect(result.current.source.text).toBe(' \n ')
  })

  it.each([
    [undefined, A],
    [null, A],
    [{}, A],
    [{ messageId: 0, ordinal: 2, marker: 5 }, A],
    [{ messageId: 8, ordinal: 0, marker: 5 }, A],
    [{ messageId: 8, ordinal: 2, marker: 0 }, A],
    [{ messageId: '8', ordinal: 2, marker: 5 }, A],
    [{ messageId: 8, ordinal: 2.5, marker: 5 }, A],
    [{ messageId: 8, ordinal: 2 }, A],
    ['8', A],
  ])('asks for nothing and changes nothing for an invalid citation (%#)', async (citation) => {
    serve()
    const { result } = setup()

    await run(() => result.current.open(citation))

    expect(getCitationSpan).not.toHaveBeenCalled()
    expect(result.current.status).toBe('idle')
  })

  it.each([undefined, null, 0, -3, 1.5, '12'])('asks for nothing when the conversation id is %j', async (id) => {
    serve()
    const { result } = renderHook(() => useCitationSource(id))

    await run(() => result.current.open(A))

    expect(getCitationSpan).not.toHaveBeenCalled()
    expect(result.current.status).toBe('idle')
  })
})

describe('an answer that is not a valid source', () => {
  it.each([
    ['nothing', undefined],
    ['null', null],
    ['an empty object', {}],
    ['a string', 'text'],
    ['an array', [body(2, 5)]],
    ['the answer for another ordinal', body(1, 5)],
    ['the answer for another marker', body(2, 9)],
    ['the ordinal and marker swapped', body(5, 2)],
    ['an unverified answer', body(2, 5, { verified: false })],
    ['an answer without verified', body(2, 5, { verified: undefined })],
    ['an empty passage', body(2, 5, { text: '' })],
    ['a passage that is not text', body(2, 5, { text: 12 })],
    ['a blank file name', body(2, 5, { filename: '  ' })],
    ['no file name', body(2, 5, { filename: undefined })],
  ])('is an unexpected failure, not a passage: %s', async (name, data) => {
    const calls = serve()
    const { result } = setup()

    await run(() => result.current.open(A))
    await act(async () => calls[0].resolve(data))

    expect(result.current.status).toBe('error')
    expect(result.current.source).toBeNull()
    expect(result.current.failure).toEqual(describeSpanFailure(null))
    expect(result.current.failure.outcome).toBe('unknown')
    expect(result.current.selection).toMatchObject(A)
  })

  it('is an unexpected failure when getCitationSpan returns no promise', async () => {
    vi.mocked(getCitationSpan).mockImplementation(() => undefined)
    const { result } = setup()

    await run(() => result.current.open(A))

    expect(result.current.status).toBe('error')
    expect(result.current.failure.outcome).toBe('unknown')
  })

  it('is an unexpected failure when getCitationSpan throws at once', async () => {
    vi.mocked(getCitationSpan).mockImplementation(() => {
      throw new Error('boom: secret detail')
    })
    const { result } = setup()

    await run(() => result.current.open(A))

    expect(result.current.status).toBe('error')
    expect(result.current.failure).toEqual(describeSpanFailure(null))
    expect(JSON.stringify(result.current.failure)).not.toContain('secret')
  })
})

describe('failures', () => {
  // [name, the error the API layer would throw, the outcome]
  const ERRORS = [
    ['401', apiErrorFrom(401, { detail: 'Invalid or expired token' }), 'session'],
    ['404', apiErrorFrom(404, { detail: 'Not found' }), 'not_found'],
    ['409 source_unavailable', apiErrorFrom(409, { detail: 'source_unavailable' }), 'source_unavailable'],
    ['409 source_changed', apiErrorFrom(409, { detail: 'source_changed' }), 'source_changed'],
    ['410 document_unavailable', apiErrorFrom(410, { detail: 'document_unavailable' }), 'document_gone'],
    ['429 rate limit', apiErrorFrom(429, { error: 'Rate limit exceeded: 30 per 1 minute' }), 'rate_limited'],
    ['429 read as the ask quota', apiErrorFrom(429, { detail: 'The daily usage limit has been reached' }), 'rate_limited'],
    ['500 citation_integrity_error', apiErrorFrom(500, { detail: 'citation_integrity_error' }), 'integrity'],
    ['500 any other', apiErrorFrom(500, { detail: 'Internal server error' }), 'unknown'],
    ['502', apiErrorFrom(502, { detail: 'bad gateway' }), 'unknown'],
    ['409 any other', apiErrorFrom(409, { detail: 'something else' }), 'unknown'],
    ['a network failure', new ApiError('Unable to connect to the server.', 0, { kind: 'network' }), 'network'],
    ['a plain Error', new TypeError('boom: secret detail'), 'unknown'],
  ]

  it.each(ERRORS)('%s is shown through describeSpanFailure', async (name, error, outcome) => {
    const calls = serve()
    const { result } = setup()

    await run(() => result.current.open(A))
    await act(async () => calls[0].reject(error))

    expect(result.current.status).toBe('error')
    expect(result.current.failure).toEqual(describeSpanFailure(error))
    expect(result.current.failure.outcome).toBe(outcome)
    expect(result.current.source).toBeNull()
    expect(result.current.selection).toMatchObject(A)
    expect(result.current.failure.message).not.toMatch(/secret|source_changed|Rate limit exceeded|bad gateway/)
  })

  it('never produces a message of its own: only describeSpanFailure texts reach the state', async () => {
    const calls = serve()
    const { result } = setup()

    await run(() => result.current.open(A))
    await act(async () => calls[0].reject(new ApiError('RAW MESSAGE', 409, { kind: 'source_changed', detail: 'RAW' })))

    expect(result.current.failure.message).not.toContain('RAW')
    expect(result.current.failure).toEqual(describeSpanFailure({ kind: 'source_changed' }))
  })

  it('goes back to idle, quietly, when the request is cancelled but not by this hook (the session ended)', async () => {
    const calls = serve()
    const { result } = setup()
    const trigger = makeTrigger()
    const other = makeTrigger()

    await run(() => result.current.open(A, trigger))
    other.focus()
    await act(async () => calls[0].reject(aborted()))

    expect(result.current.status).toBe('idle')
    expect(result.current.selection).toBeNull()
    expect(result.current.failure).toBeNull()
    expect(other).toHaveFocus()
  })

  it('does not ask again by itself after a failure', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'setInterval'] })

    try {
      const calls = serve()
      const { result } = setup()

      await run(() => result.current.open(A))
      await act(async () => calls[0].reject(new ApiError('x', 0, { kind: 'network' })))
      await act(async () => {
        vi.advanceTimersByTime(10 * 60 * 1000)
      })
      await flush()

      expect(getCitationSpan).toHaveBeenCalledTimes(1)
      expect(result.current.status).toBe('error')
      expect(vi.getTimerCount()).toBe(0)
    } finally {
      vi.useRealTimers()
    }
  })
})

describe('opening the citation that is already open', () => {
  it.each(['loading', 'ready', 'error'])('does nothing while it is %s: no request, no change, no focus move', async (stage) => {
    const calls = serve()
    const { result } = setup()
    const trigger = makeTrigger()
    const other = makeTrigger()

    await run(() => result.current.open(A, trigger))

    if (stage === 'ready') {
      await act(async () => calls[0].resolve(body(2, 5)))
    } else if (stage === 'error') {
      await act(async () => calls[0].reject(new ApiError('x', 0, { kind: 'network' })))
    }

    const before = { ...result.current }
    other.focus()
    await run(() => result.current.open({ ...A }, makeTrigger()))
    await run(() => result.current.open(A))

    expect(getCitationSpan).toHaveBeenCalledTimes(1)
    expect(result.current.status).toBe(stage)
    expect(result.current.selection).toBe(before.selection)
    expect(result.current.source).toBe(before.source)
    expect(result.current.failure).toBe(before.failure)
    expect(calls[0].signal.aborted).toBe(false)
    expect(other).toHaveFocus()
  })

  it('treats the same ordinal in another message, and another ordinal in the same message, as other citations', async () => {
    const calls = serve()
    const { result } = setup()

    await run(() => result.current.open(A))
    await run(() => result.current.open(C))
    await run(() => result.current.open(B))

    expect(calls.map((call) => [call.messageId, call.ordinal])).toEqual([
      [8, 2],
      [10, 2],
      [8, 1],
    ])
  })

  it('keeps the trigger that opened it: a second trigger of the same citation does not replace it', async () => {
    serve()
    const { result } = setup()
    const first = makeTrigger()
    const second = makeTrigger()

    await run(() => result.current.open(A, first))
    await run(() => result.current.open(A, second))
    await run(() => result.current.close())

    expect(first).toHaveFocus()
  })
})

describe('switching to another citation', () => {
  it('cancels the first request, asks for the second, and shows the second', async () => {
    const calls = serve()
    const { result } = setup()

    await run(() => result.current.open(A))
    await run(() => result.current.open(B))

    expect(calls[0].signal.aborted).toBe(true)
    expect(calls[1].signal.aborted).toBe(false)
    expect(result.current.status).toBe('loading')
    expect(result.current.selection).toMatchObject(B)

    await act(async () => calls[1].resolve(body(1, 9)))

    expect(result.current.status).toBe('ready')
    expect(result.current.source.text).toBe('Passage 1')
  })

  it('does not show the abort of the first request as a failure', async () => {
    serve()
    const { result } = setup()

    await run(() => result.current.open(A))
    await run(() => result.current.open(B))

    expect(result.current.failure).toBeNull()
    expect(result.current.status).toBe('loading')
  })

  it('ignores a late answer to the first request that arrives after the second one is shown', async () => {
    const calls = serve({ rejectOnAbort: false })
    const { result } = setup()

    await run(() => result.current.open(A))
    await run(() => result.current.open(B))
    await act(async () => calls[1].resolve(body(1, 9)))
    await act(async () => calls[0].resolve(body(2, 5)))

    expect(result.current.status).toBe('ready')
    expect(result.current.selection).toMatchObject(B)
    expect(result.current.source.text).toBe('Passage 1')
  })

  it('ignores a late answer to the first request that arrives while the second is loading', async () => {
    const calls = serve({ rejectOnAbort: false })
    const { result } = setup()

    await run(() => result.current.open(A))
    await run(() => result.current.open(B))
    await act(async () => calls[0].resolve(body(2, 5)))

    expect(result.current.status).toBe('loading')
    expect(result.current.source).toBeNull()

    await act(async () => calls[1].resolve(body(1, 9)))
    expect(result.current.source.text).toBe('Passage 1')
  })

  it('ignores a late failure of the first request, whether or not the second has finished', async () => {
    const calls = serve({ rejectOnAbort: false })
    const { result } = setup()

    await run(() => result.current.open(A))
    await run(() => result.current.open(B))
    await act(async () => calls[0].reject(apiErrorFrom(409, { detail: 'source_changed' })))

    expect(result.current.status).toBe('loading')
    expect(result.current.failure).toBeNull()

    await act(async () => calls[1].resolve(body(1, 9)))
    await act(async () => calls[0].reject(apiErrorFrom(500, { detail: 'citation_integrity_error' })))

    expect(result.current.status).toBe('ready')
    expect(result.current.failure).toBeNull()
  })

  it('ignores an answer for a citation that was switched away from even if it looks valid for the new one', async () => {
    const calls = serve({ rejectOnAbort: false })
    const { result } = setup()

    await run(() => result.current.open(A))
    await run(() => result.current.open(C)) // the same ordinal and marker, in another message
    await act(async () => calls[0].resolve(body(2, 5, { text: 'from the first message' })))

    expect(result.current.status).toBe('loading')
    expect(result.current.source).toBeNull()
  })

  it('keeps only the last of several quick switches', async () => {
    const calls = serve({ rejectOnAbort: false })
    const { result } = setup()

    await run(() => result.current.open(A))
    await run(() => result.current.open(B))
    await run(() => result.current.open(C))

    expect(calls.map((call) => call.signal.aborted)).toEqual([true, true, false])

    await act(async () => calls[2].resolve(body(2, 5, { text: 'third' })))
    await act(async () => calls[0].resolve(body(2, 5, { text: 'first' })))
    await act(async () => calls[1].resolve(body(1, 9, { text: 'second' })))

    expect(result.current.selection).toMatchObject(C)
    expect(result.current.source.text).toBe('third')
  })

  it('can switch from a failure, from a result and back to an earlier citation', async () => {
    const calls = serve()
    const { result } = setup()

    await run(() => result.current.open(A))
    await act(async () => calls[0].reject(new ApiError('x', 0, { kind: 'network' })))
    await run(() => result.current.open(B))
    await act(async () => calls[1].resolve(body(1, 9)))
    await run(() => result.current.open(A))

    expect(calls).toHaveLength(3)
    expect(result.current.status).toBe('loading')
    expect(result.current.selection).toMatchObject(A)
    expect(result.current.failure).toBeNull()
  })

  it('moves the trigger on to the new citation', async () => {
    serve()
    const { result } = setup()
    const first = makeTrigger()
    const second = makeTrigger()

    await run(() => result.current.open(A, first))
    await run(() => result.current.open(B, second))
    await run(() => result.current.close())

    expect(second).toHaveFocus()
  })
})

describe('retry', () => {
  it('asks again for the same conversation, message and ordinal, with a new signal', async () => {
    const calls = serve()
    const { result } = setup(12)

    await run(() => result.current.open(A))
    await act(async () => calls[0].reject(apiErrorFrom(429, { error: 'Rate limit exceeded' })))
    const failed = result.current.selection

    await run(() => result.current.retry())

    expect(calls).toHaveLength(2)
    expect([calls[1].conversationId, calls[1].messageId, calls[1].ordinal]).toEqual([12, 8, 2])
    expect(calls[1].signal).not.toBe(calls[0].signal)
    expect(calls[1].signal.aborted).toBe(false)
    expect(result.current.status).toBe('loading')
    expect(result.current.failure).toBeNull()
    expect(result.current.selection).toBe(failed)

    await act(async () => calls[1].resolve(body(2, 5)))

    expect(result.current.status).toBe('ready')
    expect(result.current.source.text).toBe('Passage 2')
  })

  it('can fail again and be retried again, one request each time', async () => {
    const calls = serve()
    const { result } = setup()

    await run(() => result.current.open(A))
    await act(async () => calls[0].reject(new ApiError('x', 0, { kind: 'network' })))
    await run(() => result.current.retry())
    await act(async () => calls[1].reject(new ApiError('x', 0, { kind: 'network' })))
    await run(() => result.current.retry())

    expect(calls).toHaveLength(3)
    expect(result.current.status).toBe('loading')
  })

  it('does nothing unless the last request failed', async () => {
    const calls = serve()
    const { result } = setup()

    await run(() => result.current.retry()) // idle
    expect(getCitationSpan).not.toHaveBeenCalled()

    await run(() => result.current.open(A))
    await run(() => result.current.retry()) // loading
    expect(calls).toHaveLength(1)

    await act(async () => calls[0].resolve(body(2, 5)))
    await run(() => result.current.retry()) // ready
    expect(calls).toHaveLength(1)
    expect(result.current.status).toBe('ready')
  })

  it('does nothing after a close or a reset', async () => {
    const calls = serve()
    const { result } = setup()

    await run(() => result.current.open(A))
    await act(async () => calls[0].reject(new ApiError('x', 0, { kind: 'network' })))
    await run(() => result.current.close())
    await run(() => result.current.retry())

    await run(() => result.current.open(A))
    await act(async () => calls[1].reject(new ApiError('x', 0, { kind: 'network' })))
    await run(() => result.current.reset())
    await run(() => result.current.retry())

    expect(calls).toHaveLength(2)
  })

  it('does not make the cancelled earlier request count again: a late answer to the failed one is ignored', async () => {
    const calls = serve({ rejectOnAbort: false })
    const { result } = setup()

    await run(() => result.current.open(A))
    await act(async () => calls[0].reject(new ApiError('x', 0, { kind: 'network' })))
    await run(() => result.current.retry())
    await act(async () => calls[0].resolve(body(2, 5, { text: 'old' }))) // settled already: no effect

    expect(result.current.status).toBe('loading')
    await act(async () => calls[1].resolve(body(2, 5, { text: 'new' })))
    expect(result.current.source.text).toBe('new')
  })

  it('keeps the trigger it was opened with', async () => {
    const calls = serve()
    const { result } = setup()
    const trigger = makeTrigger()

    await run(() => result.current.open(A, trigger))
    await act(async () => calls[0].reject(new ApiError('x', 0, { kind: 'network' })))
    await run(() => result.current.retry())
    await run(() => result.current.close())

    expect(trigger).toHaveFocus()
  })

  it('never calls anything but getCitationSpan', async () => {
    const calls = serve()
    const { result } = setup()
    const fetchSpy = vi.fn()
    vi.stubGlobal('fetch', fetchSpy)

    await run(() => result.current.open(A))
    await act(async () => calls[0].reject(new ApiError('x', 0, { kind: 'network' })))
    await run(() => result.current.retry())

    expect(getCitationSpan).toHaveBeenCalledTimes(2)
    expect(fetchSpy).not.toHaveBeenCalled()
  })
})

describe('close', () => {
  it('cancels the request, goes idle and ignores the answer that still arrives', async () => {
    const calls = serve({ rejectOnAbort: false })
    const { result } = setup()

    await run(() => result.current.open(A))
    await run(() => result.current.close())

    expect(calls[0].signal.aborted).toBe(true)
    expect(result.current).toMatchObject({ selection: null, status: 'idle', source: null, failure: null })

    await act(async () => calls[0].resolve(body(2, 5)))

    expect(result.current.status).toBe('idle')
    expect(result.current.source).toBeNull()
  })

  it('ignores the cancellation of its own request (no failure appears)', async () => {
    serve()
    const { result } = setup()

    await run(() => result.current.open(A))
    await run(() => result.current.close())
    await flush()

    expect(result.current.status).toBe('idle')
    expect(result.current.failure).toBeNull()
  })

  it.each(['loading', 'ready', 'error'])('gives focus back to the trigger that is still in the page (%s)', async (stage) => {
    const calls = serve()
    const { result } = setup()
    const trigger = makeTrigger()
    const inPanel = makeTrigger()

    await run(() => result.current.open(A, trigger))

    if (stage === 'ready') {
      await act(async () => calls[0].resolve(body(2, 5)))
    } else if (stage === 'error') {
      await act(async () => calls[0].reject(new ApiError('x', 0, { kind: 'network' })))
    }

    inPanel.focus()
    await run(() => result.current.close())

    expect(trigger).toHaveFocus()
  })

  it('does not focus a trigger that has been removed from the page', async () => {
    serve()
    const { result } = setup()
    const trigger = makeTrigger()
    const inPanel = makeTrigger()
    const focusSpy = vi.spyOn(trigger, 'focus')

    await run(() => result.current.open(A, trigger))
    inPanel.focus()
    trigger.remove()
    await run(() => result.current.close())

    expect(focusSpy).not.toHaveBeenCalled()
    expect(trigger.isConnected).toBe(false)
    expect(inPanel).toHaveFocus()
  })

  it('moves no focus when it was opened without a trigger, or with something that cannot take focus', async () => {
    serve()
    const { result } = setup()
    const other = makeTrigger()

    for (const trigger of [undefined, null, {}, 'button', 5]) {
      await run(() => result.current.open(A, trigger))
      other.focus()
      await run(() => result.current.close())
      expect(other).toHaveFocus()
    }
  })

  it('causes no render when nothing is open (close and reset)', async () => {
    serve()
    let renders = 0
    const { result } = renderHook(() => {
      renders += 1
      return useCitationSource(12)
    })
    await flush()
    const before = renders

    await run(() => result.current.close())
    await run(() => result.current.reset())

    expect(renders).toBe(before)
  })

  it('does nothing when nothing is open, and twice is the same as once', async () => {
    serve()
    const { result } = setup()
    const trigger = makeTrigger()
    const other = makeTrigger()

    await run(() => result.current.close())
    expect(result.current.status).toBe('idle')

    await run(() => result.current.open(A, trigger))
    await run(() => result.current.close())
    other.focus()
    await run(() => result.current.close())

    expect(other).toHaveFocus()
    expect(result.current.status).toBe('idle')
  })

  it('does not give focus back to an old trigger after the citation was opened again without one', async () => {
    serve()
    const { result } = setup()
    const trigger = makeTrigger()
    const other = makeTrigger()

    await run(() => result.current.open(A, trigger))
    await run(() => result.current.close())
    await run(() => result.current.open(A))
    other.focus()
    await run(() => result.current.close())

    expect(other).toHaveFocus()
  })
})

describe('reset', () => {
  it('cancels the request, goes idle, ignores a late answer and moves no focus', async () => {
    const calls = serve({ rejectOnAbort: false })
    const { result } = setup()
    const trigger = makeTrigger()
    const other = makeTrigger()

    await run(() => result.current.open(A, trigger))
    other.focus()
    await run(() => result.current.reset())

    expect(calls[0].signal.aborted).toBe(true)
    expect(result.current.status).toBe('idle')
    expect(result.current.selection).toBeNull()
    expect(other).toHaveFocus()

    await act(async () => calls[0].resolve(body(2, 5)))
    expect(result.current.status).toBe('idle')
  })

  it('clears a result and a failure too, and is harmless when nothing is open', async () => {
    const calls = serve()
    const { result } = setup()

    await run(() => result.current.reset())
    expect(result.current.status).toBe('idle')

    await run(() => result.current.open(A))
    await act(async () => calls[0].resolve(body(2, 5)))
    await run(() => result.current.reset())
    expect(result.current).toMatchObject({ selection: null, status: 'idle', source: null })

    await run(() => result.current.open(B))
    await act(async () => calls[1].reject(new ApiError('x', 0, { kind: 'network' })))
    await run(() => result.current.reset())
    expect(result.current).toMatchObject({ selection: null, status: 'idle', failure: null })
  })

  it('lets the same citation be opened again afterwards', async () => {
    const calls = serve()
    const { result } = setup()

    await run(() => result.current.open(A))
    await run(() => result.current.reset())
    await run(() => result.current.open(A))

    expect(calls).toHaveLength(2)
    expect(result.current.status).toBe('loading')
  })

  it('does not give focus back to a trigger that was opened before the reset', async () => {
    serve()
    const { result } = setup()
    const trigger = makeTrigger()
    const other = makeTrigger()

    await run(() => result.current.open(A, trigger))
    await run(() => result.current.reset())
    await run(() => result.current.open(A))
    other.focus()
    await run(() => result.current.close())

    expect(other).toHaveFocus()
  })
})

describe('no cache and no prefetch', () => {
  it('fetches and verifies a citation again every time it is opened', async () => {
    const calls = serve()
    const { result } = setup()

    await run(() => result.current.open(A))
    await act(async () => calls[0].resolve(body(2, 5, { text: 'first reading' })))
    await run(() => result.current.close())
    await run(() => result.current.open(A))

    expect(calls).toHaveLength(2)
    expect(result.current.status).toBe('loading')
    expect(result.current.source).toBeNull()

    await act(async () => calls[1].resolve(body(2, 5, { text: 'second reading' })))
    expect(result.current.source.text).toBe('second reading')
  })

  it('fetches again when coming back to an earlier citation after another one', async () => {
    const calls = serve()
    const { result } = setup()

    await run(() => result.current.open(A))
    await act(async () => calls[0].resolve(body(2, 5)))
    await run(() => result.current.open(B))
    await act(async () => calls[1].resolve(body(1, 9)))
    await run(() => result.current.open(A))

    expect(calls).toHaveLength(3)
    expect(result.current.status).toBe('loading')
  })

  it('asks for exactly one citation at a time, and only when one is opened', async () => {
    const calls = serve()
    const { result, rerender } = setup()

    rerender({ id: 12 })
    await flush()
    expect(calls).toHaveLength(0)

    await run(() => result.current.open(A))
    rerender({ id: 12 })
    await flush()
    expect(calls).toHaveLength(1)
  })
})

describe('leaving the page', () => {
  it('cancels the request on unmount, and a late answer or failure changes nothing and warns of nothing', async () => {
    const calls = serve({ rejectOnAbort: false })
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
    const { result, unmount } = setup()

    await run(() => result.current.open(A))
    unmount()

    expect(calls[0].signal.aborted).toBe(true)

    await act(async () => calls[0].resolve(body(2, 5)))
    await act(async () => calls[0].reject(new ApiError('x', 0, { kind: 'network' })))

    expect(errorSpy).not.toHaveBeenCalled()
  })

  it('cancels with the real abort rejection too, without a warning', async () => {
    const calls = serve()
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
    const { result, unmount } = setup()

    await run(() => result.current.open(A))
    unmount()
    await flush()

    expect(calls[0].signal.aborted).toBe(true)
    expect(errorSpy).not.toHaveBeenCalled()
  })

  it('unmounts cleanly when nothing is open, or the request already ended', async () => {
    const calls = serve()
    const first = setup()
    expect(() => first.unmount()).not.toThrow()

    const second = setup()
    await run(() => second.result.current.open(A))
    await act(async () => calls[0].resolve(body(2, 5)))
    expect(() => second.unmount()).not.toThrow()
    expect(calls[0].signal.aborted).toBe(false) // finished requests are not aborted afterwards
  })

  it('moves no focus when it unmounts', async () => {
    serve()
    const { result, unmount } = setup()
    const trigger = makeTrigger()
    const other = makeTrigger()

    await run(() => result.current.open(A, trigger))
    other.focus()
    unmount()

    expect(other).toHaveFocus()
  })
})

describe('moving to another conversation', () => {
  it('cancels the request, shows nothing of the old selection, and ignores the old answer', async () => {
    const calls = serve({ rejectOnAbort: false })
    const { result, rerender } = setup(12)

    await run(() => result.current.open(A))
    rerender({ id: 13 })
    await flush()

    expect(calls[0].signal.aborted).toBe(true)
    expect(result.current).toMatchObject({ selection: null, status: 'idle', source: null })

    await act(async () => calls[0].resolve(body(2, 5)))

    expect(result.current.status).toBe('idle')
    expect(result.current.source).toBeNull()
  })

  it('opens the same message and ordinal in the new conversation as a new request', async () => {
    const calls = serve()
    const { result, rerender } = setup(12)

    await run(() => result.current.open(A))
    rerender({ id: 13 })
    await run(() => result.current.open(A))

    expect(calls.map((call) => [call.conversationId, call.messageId, call.ordinal])).toEqual([
      [12, 8, 2],
      [13, 8, 2],
    ])
    expect(result.current.selection).toMatchObject({ conversationId: 13, messageId: 8, ordinal: 2 })
  })

  it.each(['loading', 'ready', 'error'])(
    'does not bring the old selection back when the page returns to the first conversation (%s)',
    async (stage) => {
      const calls = serve()
      const { result, rerender } = setup(12)

      await run(() => result.current.open(A))

      if (stage === 'ready') {
        await act(async () => calls[0].resolve(body(2, 5)))
      } else if (stage === 'error') {
        await act(async () => calls[0].reject(new ApiError('x', 0, { kind: 'network' })))
      }

      rerender({ id: 13 })
      expect(result.current).toMatchObject({ selection: null, status: 'idle', source: null, failure: null })

      rerender({ id: 12 })
      await flush()

      expect(result.current).toMatchObject({ selection: null, status: 'idle', source: null, failure: null })
      expect(calls).toHaveLength(1)

      // The same citation is not "already open": opening it is a fresh request.
      await run(() => result.current.open(A))

      expect(calls).toHaveLength(2)
      expect(calls[1]).toMatchObject({ conversationId: 12, messageId: 8, ordinal: 2 })
      expect(calls[1].signal).not.toBe(calls[0].signal)
      expect(calls[1].signal.aborted).toBe(false)
      expect(result.current.status).toBe('loading')
      expect(result.current.source).toBeNull()
      expect(result.current.failure).toBeNull()
    },
  )

  it('shows nothing of the old selection in any render after the change, not even the first one', async () => {
    serve()
    const seen = []
    const { result, rerender } = renderHook(
      ({ id }) => {
        const hook = useCitationSource(id)
        seen.push({ id, selection: hook.selection, status: hook.status })
        return hook
      },
      { initialProps: { id: 12 } },
    )

    await run(() => result.current.open(A))
    seen.length = 0
    rerender({ id: 13 })
    await flush()

    expect(seen.length).toBeGreaterThan(0)
    expect(seen.every((render) => render.selection === null && render.status === 'idle')).toBe(true)
  })

  it('does not focus the old trigger when close() is called after the conversation changed', async () => {
    serve()
    const { result, rerender } = setup(12)
    const oldTrigger = makeTrigger()
    const other = makeTrigger()
    const focusSpy = vi.spyOn(oldTrigger, 'focus')

    await run(() => result.current.open(A, oldTrigger))
    rerender({ id: 13 })
    other.focus()
    await run(() => result.current.close())

    expect(focusSpy).not.toHaveBeenCalled()
    expect(other).toHaveFocus()
  })

  it('does not focus the old trigger for a citation opened in the new conversation without one', async () => {
    serve()
    const { result, rerender } = setup(12)
    const oldTrigger = makeTrigger()
    const other = makeTrigger()
    const focusSpy = vi.spyOn(oldTrigger, 'focus')

    await run(() => result.current.open(A, oldTrigger))
    rerender({ id: 13 })
    await run(() => result.current.open(A))
    other.focus()
    await run(() => result.current.close())

    expect(focusSpy).not.toHaveBeenCalled()
    expect(other).toHaveFocus()
  })

  it('does not focus the old trigger after going back to the first conversation and closing', async () => {
    serve()
    const { result, rerender } = setup(12)
    const oldTrigger = makeTrigger()
    const other = makeTrigger()
    const focusSpy = vi.spyOn(oldTrigger, 'focus')

    await run(() => result.current.open(A, oldTrigger))
    rerender({ id: 13 })
    rerender({ id: 12 })
    await run(() => result.current.open(A))
    other.focus()
    await run(() => result.current.close())

    expect(focusSpy).not.toHaveBeenCalled()
    expect(other).toHaveFocus()
  })

  it('aborts the request on the change, and a late answer or failure stays ignored, also after returning', async () => {
    const calls = serve({ rejectOnAbort: false })
    const { result, rerender } = setup(12)

    await run(() => result.current.open(A))
    rerender({ id: 13 })
    await flush()

    expect(calls[0].signal.aborted).toBe(true)

    rerender({ id: 12 })
    await flush()
    await act(async () => calls[0].resolve(body(2, 5, { text: 'from the first visit' })))

    expect(result.current).toMatchObject({ selection: null, status: 'idle', source: null })

    // A second visit's request is the current one; the first visit's answer still changes nothing.
    await run(() => result.current.open(A))
    await act(async () => calls[0].reject(new ApiError('x', 0, { kind: 'network' })))

    expect(result.current.status).toBe('loading')
    expect(result.current.failure).toBeNull()

    await act(async () => calls[1].resolve(body(2, 5, { text: 'from the second visit' })))
    expect(result.current.source.text).toBe('from the second visit')
  })

  it('a late failure of the old conversation does not bring the hook out of idle', async () => {
    const calls = serve({ rejectOnAbort: false })
    const { result, rerender } = setup(12)

    await run(() => result.current.open(A))
    rerender({ id: 13 })
    await flush()
    await act(async () => calls[0].reject(apiErrorFrom(500, { detail: 'citation_integrity_error' })))

    expect(result.current).toMatchObject({ selection: null, status: 'idle', failure: null })
  })

  it('unmounts after a change without a warning, and a late answer then changes nothing', async () => {
    const calls = serve({ rejectOnAbort: false })
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
    const { result, rerender, unmount } = setup(12)

    await run(() => result.current.open(A))
    rerender({ id: 13 })
    await run(() => result.current.open(A))
    unmount()
    await act(async () => calls[0].resolve(body(2, 5)))
    await act(async () => calls[1].resolve(body(2, 5)))

    expect(calls.map((call) => call.signal.aborted)).toEqual([true, true])
    expect(errorSpy).not.toHaveBeenCalled()
  })

  it('works the same under Strict Mode: nothing comes back after going away and returning', async () => {
    const calls = serve()
    const { result, rerender } = setup(12, { wrapper: StrictMode })
    const trigger = makeTrigger()
    const other = makeTrigger()

    await run(() => result.current.open(A, trigger))
    rerender({ id: 13 })
    rerender({ id: 12 })
    await flush()

    expect(result.current).toMatchObject({ selection: null, status: 'idle' })

    await run(() => result.current.open(A))
    expect(calls).toHaveLength(2)

    other.focus()
    await run(() => result.current.close())
    expect(other).toHaveFocus()
  })

  it('retries only a failure of the conversation it is on, and with that conversation id', async () => {
    const calls = serve()
    const { result, rerender } = setup(12)

    await run(() => result.current.open(A))
    await act(async () => calls[0].reject(new ApiError('x', 0, { kind: 'network' })))
    rerender({ id: 13 })
    await run(() => result.current.retry())

    expect(calls).toHaveLength(1)

    rerender({ id: 12 })
    await run(() => result.current.open(B))
    await act(async () => calls[1].reject(new ApiError('x', 0, { kind: 'network' })))
    await run(() => result.current.retry())

    expect(calls[2]).toMatchObject({ conversationId: 12, messageId: 8, ordinal: 1 })
  })
})

describe('React Strict Mode', () => {
  const strict = { wrapper: StrictMode }

  it('asks once per open, and shows the result', async () => {
    const calls = serve()
    const { result } = setup(12, strict)

    await run(() => result.current.open(A))
    await act(async () => calls[0].resolve(body(2, 5)))

    expect(getCitationSpan).toHaveBeenCalledTimes(1)
    expect(result.current.status).toBe('ready')
    expect(result.current.source.text).toBe('Passage 2')
  })

  it('still switches, ignores stale answers, retries, closes and resets', async () => {
    const calls = serve({ rejectOnAbort: false })
    const { result } = setup(12, strict)
    const trigger = makeTrigger()

    await run(() => result.current.open(A, trigger))
    await run(() => result.current.open(B, trigger))
    await act(async () => calls[0].resolve(body(2, 5)))
    expect(result.current.status).toBe('loading')

    await act(async () => calls[1].reject(new ApiError('x', 0, { kind: 'network' })))
    expect(result.current.status).toBe('error')

    await run(() => result.current.retry())
    expect(calls).toHaveLength(3)
    await act(async () => calls[2].resolve(body(1, 9)))
    expect(result.current.status).toBe('ready')

    await run(() => result.current.close())
    expect(result.current.status).toBe('idle')
    expect(trigger).toHaveFocus()

    await run(() => result.current.open(A))
    await run(() => result.current.reset())
    expect(result.current.status).toBe('idle')
  })

  it('cancels the request on unmount', async () => {
    const calls = serve()
    const { result, unmount } = setup(12, strict)

    await run(() => result.current.open(A))
    unmount()

    expect(calls[0].signal.aborted).toBe(true)
  })

  it('is not affected by the simulated unmount and remount at the start', async () => {
    const calls = serve()
    const { result } = setup(12, strict)

    expect(result.current.status).toBe('idle')
    await run(() => result.current.open(A))

    expect(calls[0].signal.aborted).toBe(false)
  })
})
