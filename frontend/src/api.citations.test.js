// getCitationSpan (GET .../citations/{ordinal}/span) in api.js: what it sends, how the caller's
// AbortSignal cancels it, and how each answer of that endpoint comes back as an ApiError kind. The
// backend's texts are written out literally here on purpose: they are the contract.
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

const SPAN = {
  document_id: 7,
  filename: 'report.pdf',
  ordinal: 2,
  marker: 5,
  chunk_index: 3,
  start_offset: 10,
  end_offset: 42,
  page_start: 4,
  page_end: null,
  source_version: 1,
  span_sha256: 'a'.repeat(64),
  text: 'The cited passage.',
  verified: true,
}

describe('getCitationSpan: the request', () => {
  it('sends GET to the span URL of the ordinal, with the bearer token and nothing else', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(jsonResponse(SPAN))

    await api.getCitationSpan(12, 34, 2)

    expect(fetchStub).toHaveBeenCalledTimes(1)
    const [url, init] = fetchStub.mock.calls[0]
    expect(url).toBe(`${api.API_BASE_URL}/conversations/12/messages/34/citations/2/span`)
    expect(init.method).toBe('GET')
    expect(init.headers).toEqual({ Authorization: 'Bearer tok-A' })
    expect(init.body).toBeUndefined()
  })

  it('puts the third argument (the ordinal) in the URL, not a marker', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(jsonResponse(SPAN))

    // The citation whose marker is 5 has the ordinal 2: the caller passes the ordinal.
    await api.getCitationSpan(1, 2, SPAN.ordinal)

    expect(fetchStub.mock.calls[0][0]).toMatch(/\/citations\/2\/span$/)
    expect(fetchStub.mock.calls[0][0]).not.toMatch(/\/citations\/5\//)
  })

  it('encodes each part of the path', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(jsonResponse(SPAN))

    await api.getCitationSpan('1/../x', 'a b', '2?x=1')

    expect(fetchStub.mock.calls[0][0]).toBe(
      `${api.API_BASE_URL}/conversations/1%2F..%2Fx/messages/a%20b/citations/2%3Fx%3D1/span`,
    )
  })

  it('returns the parsed response unchanged', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    stubFetch(jsonResponse(SPAN))

    expect(await api.getCitationSpan(12, 34, 2)).toEqual(SPAN)
  })

  it('without a token sends nothing and ends the session', async () => {
    const { api, session } = await loadApiAndSession()
    const fetchStub = stubFetch(jsonResponse(SPAN))
    const expired = vi.fn()
    session.setSessionExpiredHandler(expired)

    const error = await rejection(api.getCitationSpan(12, 34, 2))

    expect(error.kind).toBe('unauthorized')
    expect(fetchStub).not.toHaveBeenCalled()
    expect(expired).toHaveBeenCalledTimes(1)
  })

  it('makes one request per call: no retry after a failure, nothing fetched ahead', async () => {
    vi.useFakeTimers()
    try {
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      const fetchStub = stubFetch(jsonResponse({ detail: 'citation_integrity_error' }, 500))

      await rejection(api.getCitationSpan(12, 34, 2))
      await vi.advanceTimersByTimeAsync(600_000)

      expect(fetchStub).toHaveBeenCalledTimes(1)
    } finally {
      vi.useRealTimers()
    }
  })

  it('has no time limit of its own (only asking does)', async () => {
    vi.useFakeTimers()
    try {
      const { api, session } = await loadApiAndSession()
      session.setToken('tok-A')
      hangingFetch()
      const settled = vi.fn()

      api.getCitationSpan(12, 34, 2).then(settled, settled)
      await vi.advanceTimersByTimeAsync(600_000)

      expect(settled).not.toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
    }
  })
})

describe('getCitationSpan: the caller\'s AbortSignal', () => {
  it('a signal that is already aborted sends nothing and fails as aborted', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = hangingFetch()
    const controller = new AbortController()
    controller.abort()

    const error = await rejection(api.getCitationSpan(12, 34, 2, { signal: controller.signal }))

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

    const promise = api.getCitationSpan(12, 34, 2, { signal: controller.signal })
    const settled = rejection(promise)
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
    stubFetch(jsonResponse(SPAN))
    const controller = new AbortController()
    const removed = vi.spyOn(controller.signal, 'removeEventListener')

    const data = await api.getCitationSpan(12, 34, 2, { signal: controller.signal })
    controller.abort()

    expect(data).toEqual(SPAN)
    expect(removed).toHaveBeenCalledWith('abort', expect.any(Function))
    expect(session.inFlightCountForTesting()).toBe(0)
  })

  it('the listener is removed after an HTTP error too', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    stubFetch(jsonResponse({ detail: 'Not found' }, 404))
    const controller = new AbortController()
    const removed = vi.spyOn(controller.signal, 'removeEventListener')

    await rejection(api.getCitationSpan(12, 34, 2, { signal: controller.signal }))

    expect(removed).toHaveBeenCalledTimes(1)
  })

  it('works without options and with an empty options object', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    // A new Response for each call (a body can be read only once).
    vi.stubGlobal('fetch', vi.fn(async () => jsonResponse(SPAN)))

    expect(await api.getCitationSpan(1, 2, 3)).toEqual(SPAN)
    expect(await api.getCitationSpan(1, 2, 3, {})).toEqual(SPAN)
  })

  it('the session ending still cancels a request that has a signal', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    hangingFetch()
    const controller = new AbortController()

    const settled = rejection(api.getCitationSpan(12, 34, 2, { signal: controller.signal }))
    session.logout()

    expect((await settled).kind).toBe('aborted')
  })

  it('one caller\'s abort does not cancel another request', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    hangingFetch()
    const first = new AbortController()
    const second = new AbortController()

    const a = rejection(api.getCitationSpan(1, 2, 1, { signal: first.signal }))
    const b = api.getCitationSpan(1, 2, 2, { signal: second.signal })
    const bSettled = vi.fn()
    b.then(bSettled, bSettled)

    first.abort()
    expect((await a).kind).toBe('aborted')
    await Promise.resolve()

    expect(bSettled).not.toHaveBeenCalled()
    expect(session.inFlightCountForTesting()).toBe(1)

    second.abort()
  })
})

describe('getCitationSpan: how each answer comes back', () => {
  // [name, status, body, kind, detail]
  it.each([
    ['404 Not found', 404, { detail: 'Not found' }, 'not_found', 'Not found'],
    [
      '409 source_unavailable',
      409,
      { detail: 'source_unavailable' },
      'source_unavailable',
      'source_unavailable',
    ],
    ['409 source_changed', 409, { detail: 'source_changed' }, 'source_changed', 'source_changed'],
    [
      '410 document_unavailable',
      410,
      { detail: 'document_unavailable' },
      'document_unavailable',
      'document_unavailable',
    ],
    [
      '500 citation_integrity_error',
      500,
      { detail: 'citation_integrity_error' },
      'citation_integrity_error',
      'citation_integrity_error',
    ],
    [
      '429 from the per-address limiter',
      429,
      { error: 'Rate limit exceeded: 30 per 1 minute' },
      'rate_limited',
      null,
    ],
  ])('%s', async (name, status, body, kind, detail) => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    stubFetch(jsonResponse(body, status))

    const error = await rejection(api.getCitationSpan(12, 34, 2))

    expect(error.kind).toBe(kind)
    expect(error.status).toBe(status)
    expect(error.detail).toBe(detail)
  })

  it('401 is unauthorized and ends the session of the request that sent it', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    stubFetch(jsonResponse({ detail: 'Invalid token' }, 401))
    const expired = vi.fn()
    session.setSessionExpiredHandler(expired)

    const error = await rejection(api.getCitationSpan(12, 34, 2))

    expect(error.kind).toBe('unauthorized')
    expect(expired).toHaveBeenCalledTimes(1)
  })

  it('a network failure is a network error', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))

    const error = await rejection(api.getCitationSpan(12, 34, 2))

    expect(error.kind).toBe('network')
    expect(error.status).toBe(0)
  })

  it('an unknown status and an unknown 5xx keep their ordinary kinds', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')

    stubFetch(jsonResponse({ detail: 'Gone for good' }, 410))
    expect((await rejection(api.getCitationSpan(1, 2, 3))).kind).toBe('unknown')

    stubFetch(jsonResponse({ detail: 'Internal server error' }, 500))
    expect((await rejection(api.getCitationSpan(1, 2, 3))).kind).toBe('server_error')

    stubFetch(jsonResponse({ detail: 'source_changed' }, 500))
    expect((await rejection(api.getCitationSpan(1, 2, 3))).kind).toBe('server_error')
  })
})
