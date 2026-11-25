// askQuestion (POST /ask) in api.js: what it sends, and how every kind of answer comes back.
import { afterEach, describe, expect, it, vi } from 'vitest'

import { TIMEOUT_MESSAGE } from './apiErrors'

// Every test gets its own copy of both modules (api.js first, so they share one registry).
async function loadApiAndSession() {
  vi.resetModules()
  const api = await import('./api.js')
  const session = await import('./session.js')
  return { api, session }
}

function stubFetch(response) {
  const fetchStub = vi.fn().mockResolvedValue(response)
  vi.stubGlobal('fetch', fetchStub)
  return fetchStub
}

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

async function rejection(promise) {
  try {
    await promise
  } catch (error) {
    return error
  }
  throw new Error('Expected the promise to reject, but it resolved')
}

const ANSWERED = {
  status: 'answered',
  replayed: false,
  conversation_id: 12,
  user_message: { id: 1, seq: 1, role: 'user', content: 'q', created_at: 'x', citations: [] },
  assistant_message: {
    id: 2,
    seq: 2,
    role: 'assistant',
    content: 'a [1]',
    created_at: 'x',
    citations: [{ ordinal: 1, marker: 1 }],
  },
}

describe('askQuestion', () => {
  it('sends POST /ask with the bearer token, the Idempotency-Key and the JSON body', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(jsonResponse(ANSWERED))

    await api.askQuestion('What is X?', 12, 'key-1')

    const [url, init] = fetchStub.mock.calls[0]
    expect(url).toBe(`${api.API_BASE_URL}/ask`)
    expect(init.method).toBe('POST')
    expect(init.headers).toEqual({
      Authorization: 'Bearer tok-A',
      'Content-Type': 'application/json',
      'Idempotency-Key': 'key-1',
    })
    expect(JSON.parse(init.body)).toEqual({ question: 'What is X?', conversation_id: 12 })
  })

  it('sends conversation_id null to start a new conversation', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(jsonResponse(ANSWERED))

    await api.askQuestion('First question', null, 'key-2')

    expect(JSON.parse(fetchStub.mock.calls[0][1].body)).toEqual({
      question: 'First question',
      conversation_id: null,
    })
  })

  it('returns an answered response untouched, citations included', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    stubFetch(jsonResponse(ANSWERED))

    expect(await api.askQuestion('q', 12, 'k')).toEqual(ANSWERED)
  })

  it('returns a no_answer response (HTTP 200) as data, not as an error', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const noAnswer = {
      status: 'no_answer',
      replayed: false,
      conversation_id: null,
      detail: 'No relevant information was found in your documents',
    }
    stubFetch(jsonResponse(noAnswer))

    expect(await api.askQuestion('q', null, 'k')).toEqual(noAnswer)
  })

  it('without a token it makes no request and ends the session as expired', async () => {
    const { api, session } = await loadApiAndSession()
    const fetchStub = stubFetch(jsonResponse(ANSWERED))
    const listener = vi.fn()
    session.onSessionEnd(listener)
    session.setSessionExpiredHandler(vi.fn()) // no real page navigation in a test

    const error = await rejection(api.askQuestion('q', 1, 'k'))

    expect(error.kind).toBe('unauthorized')
    expect(fetchStub).not.toHaveBeenCalled()
    expect(listener).toHaveBeenCalledWith('expired')
  })

  it('a 401 ends the session and rejects as unauthorized', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    stubFetch(jsonResponse({ detail: 'Invalid or expired token' }, 401))
    const listener = vi.fn()
    session.onSessionEnd(listener)
    session.setSessionExpiredHandler(vi.fn()) // no real page navigation in a test

    const error = await rejection(api.askQuestion('q', 1, 'k'))

    expect(error.kind).toBe('unauthorized')
    expect(listener).toHaveBeenCalledWith('expired')
  })

  it.each([
    [409, { detail: 'A request with this Idempotency-Key is still in progress' }, 'request_in_progress'],
    [
      409,
      { detail: 'This Idempotency-Key was already used with a different request' },
      'idempotency_key_reused',
    ],
    [429, { error: 'Rate limit exceeded: 5 per 1 minute' }, 'rate_limited'],
    [429, { detail: 'The daily usage limit has been reached' }, 'quota_exceeded'],
    [422, { detail: 'question must not be empty or only whitespace' }, 'validation'],
    [404, { detail: 'Not found' }, 'not_found'],
    [500, { detail: 'Internal server error' }, 'server_error'],
    [504, { detail: 'The answer service timed out' }, 'server_error'],
  ])('a %i answer %j is classified as %s and keeps the exact detail text', async (status, body, kind) => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    stubFetch(jsonResponse(body, status))

    const error = await rejection(api.askQuestion('q', 1, 'k'))

    expect(error.kind).toBe(kind)
    expect(error.status).toBe(status)
    expect(error.detail).toBe(body.detail ?? null)
  })

  it('a failure to reach the server is a network error', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))

    const error = await rejection(api.askQuestion('q', 1, 'k'))

    expect(error.kind).toBe('network')
    expect(error.status).toBe(0)
  })

  it('a logout while the request is in flight rejects it as aborted', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    vi.stubGlobal(
      'fetch',
      vi.fn(
        (url, init) =>
          new Promise((resolve, reject) => {
            init.signal.addEventListener('abort', () =>
              reject(new DOMException('The session ended.', 'AbortError')),
            )
          }),
      ),
    )

    const pending = api.askQuestion('q', 1, 'k')
    session.logout()

    expect((await rejection(pending)).kind).toBe('aborted')
  })
})

// ---- the 90-second limit on asking --------------------------------------------------------------
// Fake timers throughout: no test waits for real time. A "hanging" fetch never answers by itself and
// rejects with an AbortError when its signal is aborted, which is what a real fetch does.

function hangingFetch() {
  const fetchStub = vi.fn(
    (url, init) =>
      new Promise((resolve, reject) => {
        init.signal.addEventListener('abort', () =>
          reject(new DOMException('The operation was aborted.', 'AbortError')),
        )
      }),
  )
  vi.stubGlobal('fetch', fetchStub)
  return fetchStub
}

// A promise whose settlement can be observed without awaiting it.
function watch(promise) {
  const state = { settled: false, error: null, value: undefined }
  promise.then(
    (value) => {
      state.settled = true
      state.value = value
    },
    (error) => {
      state.settled = true
      state.error = error
    },
  )
  return state
}

// Watches the limit timers (the ones that wait 1 second or more) that api.js starts and clears. It
// does not count all timers: the test environment keeps a few short ones of its own.
function trackLimits() {
  const setSpy = vi.spyOn(globalThis, 'setTimeout')
  const clearSpy = vi.spyOn(globalThis, 'clearTimeout')

  return {
    started: () =>
      setSpy.mock.calls
        .map((call, index) => ({ delay: call[1], id: setSpy.mock.results[index].value }))
        .filter((entry) => entry.delay >= 1000),
    cleared: () => clearSpy.mock.calls.map((call) => call[0]),
  }
}

describe('the time limit of askQuestion', () => {
  afterEach(() => {
    vi.useRealTimers()
  })

  it('is 90 seconds', async () => {
    const { api } = await loadApiAndSession()

    expect(api.ASK_TIMEOUT_MS).toBe(90_000)
  })

  it('gives up at exactly 90 seconds, not before', async () => {
    vi.useFakeTimers()
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    hangingFetch()

    const state = watch(api.askQuestion('q', 1, 'k'))

    await vi.advanceTimersByTimeAsync(89_999)
    expect(state.settled).toBe(false)

    await vi.advanceTimersByTimeAsync(1)
    expect(state.settled).toBe(true)
    expect(state.error.kind).toBe('timeout')
  })

  it('rejects as a timeout (status 0, its own text), not as an abort', async () => {
    vi.useFakeTimers()
    const { api, session } = await loadApiAndSession()
    const { isAbortError } = await import('./apiErrors.js')
    session.setToken('tok-A')
    hangingFetch()

    const state = watch(api.askQuestion('q', 1, 'k'))
    await vi.advanceTimersByTimeAsync(90_000)

    expect(state.error.kind).toBe('timeout')
    expect(state.error.kind).not.toBe('aborted')
    expect(state.error.status).toBe(0)
    expect(state.error.message).toBe(TIMEOUT_MESSAGE)
    expect(isAbortError(state.error)).toBe(false)
  })

  it('a timeout does not end the session or touch the token, and the request is no longer in flight', async () => {
    vi.useFakeTimers()
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    hangingFetch()

    watch(api.askQuestion('q', 1, 'k'))
    expect(session.inFlightCountForTesting()).toBe(1)
    await vi.advanceTimersByTimeAsync(90_000)

    expect(session.getToken()).toBe('tok-A')
    expect(session.inFlightCountForTesting()).toBe(0)
  })

  it('a session abort stays an abort', async () => {
    vi.useFakeTimers()
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    hangingFetch()

    const state = watch(api.askQuestion('q', 1, 'k'))
    await vi.advanceTimersByTimeAsync(10_000)
    session.logout()
    await vi.advanceTimersByTimeAsync(0)

    expect(state.error.kind).toBe('aborted')
    expect(state.error.status).toBe(0)
  })

  it('an expired session aborts it as well (not a timeout)', async () => {
    vi.useFakeTimers()
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    hangingFetch()

    const state = watch(api.askQuestion('q', 1, 'k'))
    session.endSession('expired')
    await vi.advanceTimersByTimeAsync(0)

    expect(state.error.kind).toBe('aborted')
  })

  describe('the timer is always cleared', () => {
    // One limit timer of 90 seconds is started for the request, and it is cleared (or, for a
    // timeout, has fired) whichever way the request ends.
    function expectStartedAndCleared(limits) {
      const [only, ...rest] = limits.started()

      expect(rest).toHaveLength(0)
      expect(only.delay).toBe(90_000)
      expect(limits.cleared()).toContain(only.id)
    }

    it('after an answer', async () => {
      vi.useFakeTimers()
      const limits = trackLimits()
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      stubFetch(jsonResponse(ANSWERED))

      const pending = api.askQuestion('q', 1, 'k')
      expect(limits.started()).toHaveLength(1)
      expect(limits.cleared()).toHaveLength(0)
      await pending

      expectStartedAndCleared(limits)
    })

    it.each([
      ['a server error', () => jsonResponse({ detail: 'Internal server error' }, 500)],
      ['a conflict', () => jsonResponse({ detail: 'A request with this Idempotency-Key is still in progress' }, 409)],
      ['a rate limit', () => jsonResponse({ error: 'Rate limit exceeded: 5 per 1 minute' }, 429)],
      ['a response that is not JSON', () => new Response('<html>', { status: 502 })],
    ])('after %s', async (name, makeResponse) => {
      vi.useFakeTimers()
      const limits = trackLimits()
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      stubFetch(makeResponse())

      const pending = rejection(api.askQuestion('q', 1, 'k'))
      expect(limits.started()).toHaveLength(1)
      await pending

      expectStartedAndCleared(limits)
    })

    it('after a 401 (which ends the session)', async () => {
      vi.useFakeTimers()
      const limits = trackLimits()
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      session.setSessionExpiredHandler(vi.fn())
      stubFetch(jsonResponse({ detail: 'Invalid or expired token' }, 401))

      const error = await rejection(api.askQuestion('q', 1, 'k'))

      expect(error.kind).toBe('unauthorized')
      expectStartedAndCleared(limits)
    })

    it('after a network failure', async () => {
      vi.useFakeTimers()
      const limits = trackLimits()
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))

      const error = await rejection(api.askQuestion('q', 1, 'k'))

      expect(error.kind).toBe('network')
      expectStartedAndCleared(limits)
    })

    it('after a session abort, and the old limit never fires afterwards', async () => {
      vi.useFakeTimers()
      const limits = trackLimits()
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      hangingFetch()

      const state = watch(api.askQuestion('q', 1, 'k'))
      expect(limits.started()).toHaveLength(1)
      session.logout()
      await vi.advanceTimersByTimeAsync(0)

      expectStartedAndCleared(limits)
      await vi.advanceTimersByTimeAsync(200_000)
      expect(state.error.kind).toBe('aborted')
    })

    it('after the timeout itself it has fired and nothing is left to fire again', async () => {
      vi.useFakeTimers()
      const limits = trackLimits()
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      hangingFetch()

      const state = watch(api.askQuestion('q', 1, 'k'))
      await vi.advanceTimersByTimeAsync(90_000)
      expect(state.error.kind).toBe('timeout')

      // A fired timer is not cleared (there is nothing to clear), and a later wait finds nothing
      // new: still exactly one limit timer was ever started.
      await vi.advanceTimersByTimeAsync(300_000)
      expect(limits.started()).toHaveLength(1)
      expect(limits.cleared()).not.toContain(limits.started()[0].id)
    })

    it('and none is started when there is no token (nothing is sent)', async () => {
      vi.useFakeTimers()
      const limits = trackLimits()
      const { api, session } = await loadApiAndSession()
      session.setSessionExpiredHandler(vi.fn())
      const fetchStub = stubFetch(jsonResponse(ANSWERED))

      const error = await rejection(api.askQuestion('q', 1, 'k'))

      expect(error.kind).toBe('unauthorized')
      expect(fetchStub).not.toHaveBeenCalled()
      expect(limits.started()).toHaveLength(0)
    })
  })

  describe('a timeout and an abort close together give one consistent kind', () => {
    it('timeout first, then the session ends in the same instant: a timeout', async () => {
      vi.useFakeTimers()
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      hangingFetch()

      const state = watch(api.askQuestion('q', 1, 'k'))
      vi.advanceTimersByTime(90_000) // synchronous: the limit fires, nothing else has run yet
      session.logout() // the controller is already aborted
      await vi.advanceTimersByTimeAsync(0)

      expect(state.error.kind).toBe('timeout')
    })

    it('the session ends first, then the limit comes due in the same instant: an abort', async () => {
      vi.useFakeTimers()
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      hangingFetch()

      const state = watch(api.askQuestion('q', 1, 'k'))
      session.logout()
      vi.advanceTimersByTime(90_000) // synchronous: the limit fires with the request already aborted
      await vi.advanceTimersByTimeAsync(0)

      expect(state.error.kind).toBe('aborted')
    })

    it('the answer arrives just before the limit: an answer, no timeout later', async () => {
      vi.useFakeTimers()
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      let answer
      vi.stubGlobal(
        'fetch',
        vi.fn(
          (url, init) =>
            new Promise((resolve, reject) => {
              answer = () => resolve(jsonResponse(ANSWERED))
              init.signal.addEventListener('abort', () => reject(new DOMException('x', 'AbortError')))
            }),
        ),
      )

      const state = watch(api.askQuestion('q', 1, 'k'))
      await vi.advanceTimersByTimeAsync(89_999)
      answer()
      await vi.advanceTimersByTimeAsync(0)
      await vi.advanceTimersByTimeAsync(10_000)

      expect(state.error).toBeNull()
      expect(state.value).toEqual(ANSWERED)
    })
  })

  describe('only asking has the limit', () => {
    it.each([
      ['listing conversations', (api) => api.listConversations(0, 20)],
      ['reading one conversation', (api) => api.getConversation(12)],
      ['reading messages', (api) => api.listMessages(12, 0, 51)],
      ['listing documents', (api) => api.listDocuments()],
    ])('%s has no timer and is still waiting after ten minutes', async (name, call) => {
      vi.useFakeTimers()
      const limits = trackLimits()
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      hangingFetch()

      const state = watch(call(api))
      expect(limits.started()).toHaveLength(0)
      await vi.advanceTimersByTimeAsync(600_000)

      expect(state.settled).toBe(false)
    })

    it('login and registration have no timer either', async () => {
      vi.useFakeTimers()
      const limits = trackLimits()
      const { api } = await loadApiAndSession()
      vi.stubGlobal('fetch', vi.fn(() => new Promise(() => {})))

      const login = watch(api.login('a@example.com', 'pw'))
      const registration = watch(api.register('a@example.com', 'pw'))
      expect(limits.started()).toHaveLength(0)
      await vi.advanceTimersByTimeAsync(600_000)

      expect(login.settled).toBe(false)
      expect(registration.settled).toBe(false)
    })
  })

  describe('the Idempotency-Key is untouched', () => {
    it('is sent exactly as given, with the same headers as before the limit existed', async () => {
      vi.useFakeTimers()
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      const fetchStub = stubFetch(jsonResponse(ANSWERED))

      await api.askQuestion('What is X?', 12, 'Key_1.2:3-x')

      const [, init] = fetchStub.mock.calls[0]
      expect(init.headers).toEqual({
        Authorization: 'Bearer tok-A',
        'Content-Type': 'application/json',
        'Idempotency-Key': 'Key_1.2:3-x',
      })
      expect(Object.keys(init.headers).sort()).toEqual(['Authorization', 'Content-Type', 'Idempotency-Key'])
      expect(init.signal).toBeInstanceOf(AbortSignal)
    })

    it('goes out unchanged again when the same call is made after a timeout (no new key is made)', async () => {
      vi.useFakeTimers()
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      const fetchStub = hangingFetch()

      watch(api.askQuestion('q', 1, 'same-key'))
      await vi.advanceTimersByTimeAsync(90_000)
      watch(api.askQuestion('q', 1, 'same-key'))

      expect(fetchStub).toHaveBeenCalledTimes(2)
      expect(fetchStub.mock.calls[0][1].headers['Idempotency-Key']).toBe('same-key')
      expect(fetchStub.mock.calls[1][1].headers['Idempotency-Key']).toBe('same-key')
      expect(fetchStub.mock.calls[1][1].body).toBe(fetchStub.mock.calls[0][1].body)
    })
  })
})
