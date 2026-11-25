// requestDocumentIndexing (POST /documents/{id}/indexing) in api.js: what it sends, how the caller's
// AbortSignal cancels the waiting, and how each answer comes back. It changes server state, so it
// makes exactly one request per call: no retry, time limit, cache, polling or follow-up GET.
import { describe, expect, it, vi } from 'vitest'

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

function hangingFetch() {
  const fetchStub = vi.fn(
    (url, init) =>
      new Promise((resolve, reject) => {
        init.signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
      }),
  )
  vi.stubGlobal('fetch', fetchStub)
  return fetchStub
}

async function rejection(promise) {
  try {
    await promise
  } catch (error) {
    return error
  }
  throw new Error('Expected the promise to reject, but it resolved')
}

const ANSWER = {
  outcome: 'queued',
  indexing: {
    document_id: 7,
    indexing_status: 'pending',
    indexing_error: null,
    indexing_attempt: 0,
    indexed_at: null,
    index_current: false,
    published_chunks_present: false,
    in_progress: false,
  },
}

describe('requestDocumentIndexing: the request', () => {
  it('sends POST to the indexing URL of the document, with the bearer token and no body', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(jsonResponse(ANSWER, 202))

    await api.requestDocumentIndexing(7)

    expect(fetchStub).toHaveBeenCalledTimes(1)
    const [url, init] = fetchStub.mock.calls[0]
    expect(url).toBe(`${api.API_BASE_URL}/documents/7/indexing`)
    expect(init.method).toBe('POST')
    expect(init.headers).toEqual({ Authorization: 'Bearer tok-A' })
    expect(init.body).toBeUndefined()
  })

  it('encodes the id in the path', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(jsonResponse(ANSWER, 202))

    await api.requestDocumentIndexing('7/../x?y=1')

    expect(fetchStub.mock.calls[0][0]).toBe(`${api.API_BASE_URL}/documents/7%2F..%2Fx%3Fy%3D1/indexing`)
  })

  it('returns the parsed body unchanged for a 202 and for a 200', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')

    stubFetch(jsonResponse(ANSWER, 202))
    expect(await api.requestDocumentIndexing(7)).toEqual(ANSWER)

    const indexed = { ...ANSWER, outcome: 'already_indexed' }
    stubFetch(jsonResponse(indexed, 200))
    expect(await api.requestDocumentIndexing(7)).toEqual(indexed)
  })

  it('without a token sends nothing and ends the session', async () => {
    const { api, session } = await loadApiAndSession()
    const fetchStub = stubFetch(jsonResponse(ANSWER, 202))
    const expired = vi.fn()
    session.setSessionExpiredHandler(expired)

    const error = await rejection(api.requestDocumentIndexing(7))

    expect(error.kind).toBe('unauthorized')
    expect(fetchStub).not.toHaveBeenCalled()
    expect(expired).toHaveBeenCalledTimes(1)
  })

  it('makes one request per call: no retry after a failure, no timeout, no polling, no GET', async () => {
    vi.useFakeTimers()
    try {
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      const fetchStub = stubFetch(jsonResponse({ detail: 'Internal server error' }, 500))

      await rejection(api.requestDocumentIndexing(7))
      await vi.advanceTimersByTimeAsync(600_000)

      expect(fetchStub).toHaveBeenCalledTimes(1)
      expect(fetchStub.mock.calls[0][1].method).toBe('POST')
    } finally {
      vi.useRealTimers()
    }
  })

  it('has no time limit of its own: a pending request is still pending after ten minutes', async () => {
    vi.useFakeTimers()
    try {
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      hangingFetch()
      let settled = false
      const promise = api.requestDocumentIndexing(7).then(
        () => { settled = true },
        () => { settled = true },
      )

      await vi.advanceTimersByTimeAsync(600_000)

      expect(settled).toBe(false)
      void promise
    } finally {
      vi.useRealTimers()
    }
  })
})

describe('requestDocumentIndexing: the AbortSignal', () => {
  it('aborting the signal cancels the waiting: the call fails as aborted', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    hangingFetch()
    const controller = new AbortController()

    const pending = rejection(api.requestDocumentIndexing(7, { signal: controller.signal }))
    controller.abort()
    const error = await pending

    expect(error.kind).toBe('aborted')
  })

  it('a signal that is already aborted sends nothing', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(jsonResponse(ANSWER, 202))
    const controller = new AbortController()
    controller.abort()

    const error = await rejection(api.requestDocumentIndexing(7, { signal: controller.signal }))

    expect(error.kind).toBe('aborted')
    expect(fetchStub).not.toHaveBeenCalled()
  })

  it('aborting after the answer arrived changes nothing', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    stubFetch(jsonResponse(ANSWER, 202))
    const controller = new AbortController()

    const data = await api.requestDocumentIndexing(7, { signal: controller.signal })
    controller.abort()

    expect(data).toEqual(ANSWER)
  })

  it('ending the session aborts a pending request as aborted, once', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    hangingFetch()
    const expired = vi.fn()
    session.setSessionExpiredHandler(expired)

    const pending = rejection(api.requestDocumentIndexing(7))
    session.endSession('expired')
    const error = await pending

    expect(error.kind).toBe('aborted')
    expect(expired).toHaveBeenCalledTimes(1)
  })
})

describe('requestDocumentIndexing: failures come back as classified errors', () => {
  it.each([
    [404, { detail: 'Document not found' }, 'not_found'],
    [409, { detail: 'Indexing state changed; please retry' }, 'conflict'],
    [429, { error: 'Rate limit exceeded: 5 per 1 minute' }, 'rate_limited'],
    [500, { detail: 'Internal server error' }, 'server_error'],
  ])('HTTP %s is kind %s', async (status, body, kind) => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    stubFetch(jsonResponse(body, status))

    const error = await rejection(api.requestDocumentIndexing(7))

    expect(error.status).toBe(status)
    expect(error.kind).toBe(kind)
  })

  it('a 401 ends the session once and fails as unauthorized', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const expired = vi.fn()
    session.setSessionExpiredHandler(expired)
    stubFetch(jsonResponse({ detail: 'Invalid or expired token' }, 401))

    const error = await rejection(api.requestDocumentIndexing(7))

    expect(error.kind).toBe('unauthorized')
    expect(expired).toHaveBeenCalledTimes(1)
    expect(session.getToken()).toBeNull()
  })

  it('a network failure is kind network', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))

    const error = await rejection(api.requestDocumentIndexing(7))

    expect(error.kind).toBe('network')
  })

  it('a success whose body is not JSON fails with status 2xx and kind unknown (an unconfirmed outcome)', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    stubFetch(new Response('<html>ok</html>', { status: 202 }))

    const error = await rejection(api.requestDocumentIndexing(7))

    expect(error.status).toBe(202)
    expect(error.kind).toBe('unknown')
  })
})
