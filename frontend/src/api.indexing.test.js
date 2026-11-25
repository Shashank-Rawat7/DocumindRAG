// getIndexingStatus (GET /documents/{id}/indexing) in api.js: what it sends, how the caller's
// AbortSignal cancels it, and how each answer comes back. It is a read: one request per call, with
// no retry, cache, polling or time limit. The backend's texts are written out literally on purpose.
import { describe, expect, it, vi } from 'vitest'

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

// A fetch that never answers by itself and rejects the way the browser does when aborted.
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

const STATUS = {
  document_id: 7,
  indexing_status: 'indexed',
  indexing_error: null,
  indexing_attempt: 1,
  indexed_at: '2026-01-01T12:00:00Z',
  index_current: true,
  published_chunks_present: true,
  in_progress: false,
}

describe('getIndexingStatus: the request', () => {
  it('sends GET to the indexing URL of the document, with the bearer token and nothing else', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(jsonResponse(STATUS))

    await api.getIndexingStatus(7)

    expect(fetchStub).toHaveBeenCalledTimes(1)
    const [url, init] = fetchStub.mock.calls[0]
    expect(url).toBe(`${api.API_BASE_URL}/documents/7/indexing`)
    expect(init.method).toBe('GET')
    expect(init.headers).toEqual({ Authorization: 'Bearer tok-A' })
    expect(init.body).toBeUndefined()
  })

  it('encodes the id in the path', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(jsonResponse(STATUS))

    await api.getIndexingStatus('7/../x?y=1')

    expect(fetchStub.mock.calls[0][0]).toBe(`${api.API_BASE_URL}/documents/7%2F..%2Fx%3Fy%3D1/indexing`)
  })

  it('returns the parsed answer unchanged (checking it is documentReadiness.js\'s job)', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    stubFetch(jsonResponse(STATUS))

    expect(await api.getIndexingStatus(7)).toEqual(STATUS)
  })

  it('without a token sends nothing and ends the session', async () => {
    const { api, session } = await loadApiAndSession()
    const fetchStub = stubFetch(jsonResponse(STATUS))
    const expired = vi.fn()
    session.setSessionExpiredHandler(expired)

    const error = await rejection(api.getIndexingStatus(7))

    expect(error.kind).toBe('unauthorized')
    expect(fetchStub).not.toHaveBeenCalled()
    expect(expired).toHaveBeenCalledTimes(1)
  })

  it('makes one request per call: no retry after a failure, no polling, nothing fetched ahead', async () => {
    vi.useFakeTimers()
    try {
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      const fetchStub = stubFetch(jsonResponse({ detail: 'Internal server error' }, 500))

      await rejection(api.getIndexingStatus(7))
      await vi.advanceTimersByTimeAsync(600_000)

      expect(fetchStub).toHaveBeenCalledTimes(1)
    } finally {
      vi.useRealTimers()
    }
  })

  it('a success is not asked for again either', async () => {
    vi.useFakeTimers()
    try {
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      const fetchStub = stubFetch(jsonResponse(STATUS))

      await api.getIndexingStatus(7)
      await vi.advanceTimersByTimeAsync(600_000)

      expect(fetchStub).toHaveBeenCalledTimes(1)
    } finally {
      vi.useRealTimers()
    }
  })

  it('has no time limit of its own', async () => {
    vi.useFakeTimers()
    try {
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      hangingFetch()
      const settled = vi.fn()

      api.getIndexingStatus(7).then(settled, settled)
      await vi.advanceTimersByTimeAsync(600_000)

      expect(settled).not.toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
    }
  })

  it('never sends anything but GET: it cannot start indexing', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(jsonResponse(STATUS))

    await api.getIndexingStatus(7)
    await api.getIndexingStatus(7).catch(() => {})

    for (const [, init] of fetchStub.mock.calls) {
      expect(init.method).toBe('GET')
    }
  })
})

describe('getIndexingStatus: the caller\'s AbortSignal', () => {
  it('a signal that is already aborted sends nothing and fails as aborted', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = hangingFetch()
    const controller = new AbortController()
    controller.abort()

    const error = await rejection(api.getIndexingStatus(7, { signal: controller.signal }))

    expect(error.kind).toBe('aborted')
    expect(error.status).toBe(0)
    expect(fetchStub).not.toHaveBeenCalled()
    expect(session.inFlightCountForTesting()).toBe(0)
  })

  it('aborting while the request is out cancels it and it fails as aborted', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = hangingFetch()
    const controller = new AbortController()

    const settled = rejection(api.getIndexingStatus(7, { signal: controller.signal }))
    expect(session.inFlightCountForTesting()).toBe(1)

    controller.abort()
    const error = await settled

    expect(error.kind).toBe('aborted')
    expect(error.status).toBe(0)
    expect(fetchStub.mock.calls[0][1].signal.aborted).toBe(true)
    expect(session.inFlightCountForTesting()).toBe(0)
  })

  it('an abort after the answer arrived changes nothing and the listener is gone', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    stubFetch(jsonResponse(STATUS))
    const controller = new AbortController()
    const removed = vi.spyOn(controller.signal, 'removeEventListener')

    expect(await api.getIndexingStatus(7, { signal: controller.signal })).toEqual(STATUS)
    controller.abort()

    expect(removed).toHaveBeenCalledWith('abort', expect.any(Function))
    expect(session.inFlightCountForTesting()).toBe(0)
  })

  it('works without options and with an empty options object', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    vi.stubGlobal('fetch', vi.fn(async () => jsonResponse(STATUS)))

    expect(await api.getIndexingStatus(7)).toEqual(STATUS)
    expect(await api.getIndexingStatus(7, {})).toEqual(STATUS)
  })

  it('the session ending still cancels a request that has a signal', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    hangingFetch()
    const controller = new AbortController()

    const settled = rejection(api.getIndexingStatus(7, { signal: controller.signal }))
    session.logout()

    expect((await settled).kind).toBe('aborted')
  })

  it('one document\'s abort does not cancel the request for another (each fails on its own)', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    hangingFetch()
    const first = new AbortController()
    const second = new AbortController()

    const a = rejection(api.getIndexingStatus(1, { signal: first.signal }))
    const b = api.getIndexingStatus(2, { signal: second.signal })
    const bSettled = vi.fn()
    b.then(bSettled, bSettled)

    first.abort()
    expect((await a).kind).toBe('aborted')
    await Promise.resolve()

    expect(bSettled).not.toHaveBeenCalled()
    expect(session.inFlightCountForTesting()).toBe(1)

    second.abort()
  })

  it('one document failing does not stop another from succeeding', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url) =>
        url.endsWith('/documents/1/indexing')
          ? jsonResponse({ detail: 'Internal server error' }, 500)
          : jsonResponse({ ...STATUS, document_id: 2 }),
      ),
    )

    const results = await Promise.allSettled([api.getIndexingStatus(1), api.getIndexingStatus(2)])

    expect(results[0].status).toBe('rejected')
    expect(results[0].reason.kind).toBe('server_error')
    expect(results[1]).toMatchObject({ status: 'fulfilled', value: { document_id: 2 } })
  })
})

describe('getIndexingStatus: how each answer comes back', () => {
  // [name, status, body, kind, detail]
  it.each([
    ['404 Document not found', 404, { detail: 'Document not found' }, 'not_found', 'Document not found'],
    ['429 from the limiter', 429, { error: 'Rate limit exceeded: 30 per 1 minute' }, 'rate_limited', null],
    ['500', 500, { detail: 'Internal server error' }, 'server_error', 'Internal server error'],
    ['422', 422, { detail: [{ msg: 'bad' }] }, 'validation', null],
  ])('%s', async (name, status, body, kind) => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    stubFetch(jsonResponse(body, status))

    const error = await rejection(api.getIndexingStatus(7))

    expect(error.status).toBe(status)
    expect(error.kind).toBe(kind)
  })

  it('401 is unauthorized and ends the session of the request that sent it', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    stubFetch(jsonResponse({ detail: 'Invalid token' }, 401))
    const expired = vi.fn()
    session.setSessionExpiredHandler(expired)

    const error = await rejection(api.getIndexingStatus(7))

    expect(error.kind).toBe('unauthorized')
    expect(expired).toHaveBeenCalledTimes(1)
  })

  it('a network failure is a network error', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))

    const error = await rejection(api.getIndexingStatus(7))

    expect(error.kind).toBe('network')
    expect(error.status).toBe(0)
  })

  it('a 200 with a body that is not JSON is an error, never a status', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    stubFetch(new Response('<html>oops</html>', { status: 200, headers: { 'Content-Type': 'text/html' } }))

    const error = await rejection(api.getIndexingStatus(7))

    expect(error).toBeInstanceOf(Error)
  })
})
