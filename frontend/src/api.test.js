// Characterisation tests: they pin what api.js does TODAY, so that later checkpoints (F1.2 and on)
// change it on purpose and not by accident. They do not claim today's behaviour is ideal.
import { describe, expect, it, vi } from 'vitest'

// Every test loads its own copy of api.js. The module keeps state (for example its "already
// redirecting" flag), and a fresh copy means no test can be affected by another one.
async function loadApi() {
  vi.resetModules()
  return import('./api.js')
}

// Replaces fetch for the current test (put back automatically afterwards) and returns the stub.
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

// The error a promise rejects with, as a value that can be inspected field by field.
async function rejection(promise) {
  try {
    await promise
  } catch (error) {
    return error
  }
  throw new Error('Expected the promise to reject, but it resolved')
}

// api.js sends the user to /login when a protected request has no token or is rejected. Starting
// on /login makes it skip that redirect, which jsdom cannot perform. The redirect itself is
// tested in F1.2, once api.js has a seam for it.
function startOnLoginPage() {
  window.history.pushState({}, '', '/login')
}

describe('login', () => {
  it('posts the credentials as JSON without a bearer header, then stores the token', async () => {
    const api = await loadApi()
    const fetchStub = stubFetch(jsonResponse({ access_token: 'tok-123', token_type: 'bearer' }))

    const data = await api.login('user@example.com', 'correct-horse')

    expect(fetchStub).toHaveBeenCalledTimes(1)
    const [url, init] = fetchStub.mock.calls[0]
    expect(url).toBe(`${api.API_BASE_URL}/auth/login`)
    expect(init.method).toBe('POST')
    expect(init.headers).toEqual({ 'Content-Type': 'application/json' })
    expect(JSON.parse(init.body)).toEqual({ email: 'user@example.com', password: 'correct-horse' })
    expect(data).toEqual({ access_token: 'tok-123', token_type: 'bearer' })
    expect(localStorage.getItem('access_token')).toBe('tok-123')
  })
})

describe('protected requests', () => {
  it('send the stored token as a bearer header', async () => {
    const api = await loadApi()
    localStorage.setItem('access_token', 'tok-abc')
    const fetchStub = stubFetch(jsonResponse([{ id: 1, filename: 'a.txt' }]))

    const documents = await api.listDocuments()

    const [url, init] = fetchStub.mock.calls[0]
    expect(url).toBe(`${api.API_BASE_URL}/documents`)
    expect(init.method).toBe('GET')
    expect(init.headers).toEqual({ Authorization: 'Bearer tok-abc' })
    expect(documents).toEqual([{ id: 1, filename: 'a.txt' }])
  })

  it('without a token never call the server and reject with a 401 ApiError', async () => {
    const api = await loadApi()
    startOnLoginPage()
    const fetchStub = stubFetch(jsonResponse({}))

    const error = await rejection(api.listDocuments())

    expect(fetchStub).not.toHaveBeenCalled()
    expect(error).toBeInstanceOf(api.ApiError)
    expect(error.status).toBe(401)
    expect(error.message).toBe('Please log in to continue.')
  })

  it('clear the stored token when the server answers 401', async () => {
    const api = await loadApi()
    startOnLoginPage()
    localStorage.setItem('access_token', 'expired')
    stubFetch(jsonResponse({ detail: 'Invalid or expired token' }, 401))

    const error = await rejection(api.listDocuments())

    expect(error).toBeInstanceOf(api.ApiError)
    expect(error.status).toBe(401)
    expect(error.message).toBe('Invalid or expired token')
    expect(localStorage.getItem('access_token')).toBeNull()
  })
})

describe('uploadDocument', () => {
  it('sends the FormData untouched, with no Content-Type of its own', async () => {
    const api = await loadApi()
    localStorage.setItem('access_token', 'tok-up')
    const fetchStub = stubFetch(jsonResponse({ id: 7 }, 201))
    const file = new File(['hello'], 'notes.txt', { type: 'text/plain' })

    await api.uploadDocument(file, '  my notes  ')

    const [url, init] = fetchStub.mock.calls[0]
    expect(url).toBe(`${api.API_BASE_URL}/documents/upload`)
    expect(init.method).toBe('POST')
    // Only the bearer header: the browser must add the multipart type together with its boundary.
    expect(init.headers).toEqual({ Authorization: 'Bearer tok-up' })
    expect(init.body).toBeInstanceOf(FormData)
    expect(init.body.get('file').name).toBe('notes.txt')
    expect(init.body.get('description')).toBe('my notes')
  })
})

describe('response handling', () => {
  it('turns a failed connection into an ApiError with status 0', async () => {
    const api = await loadApi()
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))

    const error = await rejection(api.login('user@example.com', 'pw'))

    expect(error).toBeInstanceOf(api.ApiError)
    expect(error.status).toBe(0)
    expect(error.message).toBe('Unable to connect to the server.')
  })

  it('returns null for an empty 204 response', async () => {
    const api = await loadApi()
    localStorage.setItem('access_token', 'tok-del')
    const fetchStub = stubFetch(new Response(null, { status: 204 }))

    await expect(api.deleteDocument(5)).resolves.toBeNull()

    const [url, init] = fetchStub.mock.calls[0]
    expect(url).toBe(`${api.API_BASE_URL}/documents/5`)
    expect(init.method).toBe('DELETE')
  })

  it('rejects a successful response whose body is not JSON with the generic message', async () => {
    const api = await loadApi()
    stubFetch(new Response('<html>not json</html>', { status: 200 }))

    const error = await rejection(api.login('user@example.com', 'pw'))

    expect(error).toBeInstanceOf(api.ApiError)
    expect(error.status).toBe(200)
    expect(error.message).toBe('Something went wrong.')
  })
})

// ---------------------------------------------------------------------------------------------
// F1.2: the session lifecycle of the API layer. The tests above are unchanged.
// ---------------------------------------------------------------------------------------------

// api.js and session.js from the same fresh module registry, so a test can both call the API and
// look at (or listen to) the session it acts on.
async function loadApiAndSession() {
  vi.resetModules()
  const api = await import('./api.js')
  const session = await import('./session.js')
  return { api, session }
}

// A fetch whose answers the test hands out one by one: calls[n].resolve(response) answers the nth
// call. honourAbort mirrors a real fetch, which rejects when its signal aborts; without it the
// stub ignores the signal, like a response that was already fully received.
function deferredFetch({ honourAbort }) {
  const calls = []
  const fetchStub = vi.fn(
    (url, init) =>
      new Promise((resolve, reject) => {
        calls.push({ url, init, resolve, reject })

        if (honourAbort && init?.signal) {
          init.signal.addEventListener('abort', () => reject(init.signal.reason))
        }
      }),
  )
  vi.stubGlobal('fetch', fetchStub)
  return { fetchStub, calls }
}

// A recording expiry handler and session-end listener.
function watchSession(session) {
  const handler = vi.fn()
  const listener = vi.fn()
  session.setSessionExpiredHandler(handler)
  session.onSessionEnd(listener)
  return { handler, listener }
}

const TOKEN_EXPIRED_BODY = { detail: 'Invalid or expired token' }

describe('public and protected requests', () => {
  const HELPERS = [
    ['login', (api) => api.login('user@example.com', 'pw'), false],
    ['register', (api) => api.register('user@example.com', 'pw'), false],
    ['listDocuments', (api) => api.listDocuments(), true],
    ['getDocument', (api) => api.getDocument(1), true],
    ['updateDocument', (api) => api.updateDocument(1, 'a.txt', 'd'), true],
    ['deleteDocument', (api) => api.deleteDocument(1), true],
    ['downloadDocument', (api) => api.downloadDocument(1), true],
    ['deleteConversation', (api) => api.deleteConversation(1), true],
    ['uploadDocument', (api) => api.uploadDocument(new File(['x'], 'x.txt'), 'd'), true],
  ]

  it.each(HELPERS)('%s: a 401 is handled according to the request class', async (_name, call, isProtected) => {
    const { api, session } = await loadApiAndSession()
    const { handler, listener } = watchSession(session)
    localStorage.setItem('access_token', 'tok-seeded')
    stubFetch(jsonResponse({ detail: 'nope' }, 401))

    const error = await rejection(call(api))

    expect(error).toBeInstanceOf(api.ApiError)
    expect(error.status).toBe(401)
    expect(error.kind).toBe('unauthorized')
    expect(error.message).toBe('nope')

    if (isProtected) {
      expect(handler).toHaveBeenCalledTimes(1)
      expect(listener).toHaveBeenCalledWith('expired')
      expect(localStorage.getItem('access_token')).toBeNull()
    } else {
      expect(handler).not.toHaveBeenCalled()
      expect(listener).not.toHaveBeenCalled()
      expect(localStorage.getItem('access_token')).toBe('tok-seeded')
    }
  })

  it('a 429 on login is a rate limit and does not touch the session', async () => {
    const { api, session } = await loadApiAndSession()
    const { handler, listener } = watchSession(session)
    localStorage.setItem('access_token', 'tok-seeded')
    stubFetch(jsonResponse({ error: 'Rate limit exceeded: 5 per 1 minute' }, 429))

    const error = await rejection(api.login('user@example.com', 'pw'))

    expect(error.kind).toBe('rate_limited')
    expect(error.message).toBe('Too many requests. Please wait a minute and try again.')
    expect(handler).not.toHaveBeenCalled()
    expect(listener).not.toHaveBeenCalled()
    expect(localStorage.getItem('access_token')).toBe('tok-seeded')
  })

  it('a login in progress is not aborted when an older protected request gets a 401', async () => {
    const { api, session } = await loadApiAndSession()
    const { handler } = watchSession(session)
    const { calls } = deferredFetch({ honourAbort: true })
    localStorage.setItem('access_token', 'tok-old')

    const protectedRequest = rejection(api.listDocuments())
    const loginRequest = api.login('user@example.com', 'pw')
    expect(calls).toHaveLength(2)
    expect(calls[1].init).not.toHaveProperty('signal')

    calls[0].resolve(jsonResponse(TOKEN_EXPIRED_BODY, 401))
    const error = await protectedRequest
    expect(error.kind).toBe('unauthorized')
    expect(handler).toHaveBeenCalledTimes(1)

    calls[1].resolve(jsonResponse({ access_token: 'tok-new', token_type: 'bearer' }))
    await expect(loginRequest).resolves.toMatchObject({ access_token: 'tok-new' })
    expect(localStorage.getItem('access_token')).toBe('tok-new')
  })
})

describe('a 401 on a protected request', () => {
  it('ends the session: token cleared, listeners told, handler called once with the login URL', async () => {
    const { api, session } = await loadApiAndSession()
    const { handler, listener } = watchSession(session)
    window.history.pushState({}, '', '/documents?a=1')
    localStorage.setItem('access_token', 'tok-1')
    stubFetch(jsonResponse(TOKEN_EXPIRED_BODY, 401))

    const error = await rejection(api.listDocuments())

    expect(error.kind).toBe('unauthorized')
    expect(error.message).toBe('Invalid or expired token')
    expect(localStorage.getItem('access_token')).toBeNull()
    expect(listener.mock.calls).toEqual([['expired']])
    expect(handler).toHaveBeenCalledTimes(1)
    expect(handler).toHaveBeenCalledWith({ loginUrl: '/login?next=%2Fdocuments%3Fa%3D1' })
  })

  it('from an older token leaves a newer token alone', async () => {
    const { api, session } = await loadApiAndSession()
    const { handler, listener } = watchSession(session)
    const { calls } = deferredFetch({ honourAbort: true })
    localStorage.setItem('access_token', 'tok-1')

    const request = rejection(api.listDocuments())
    localStorage.setItem('access_token', 'tok-2')
    calls[0].resolve(jsonResponse(TOKEN_EXPIRED_BODY, 401))
    const error = await request

    expect(error.kind).toBe('unauthorized')
    expect(localStorage.getItem('access_token')).toBe('tok-2')
    expect(handler).not.toHaveBeenCalled()
    expect(listener).not.toHaveBeenCalled()
  })

  it('from several requests at once ends the session once', async () => {
    const { api, session } = await loadApiAndSession()
    const { handler, listener } = watchSession(session)
    const { calls } = deferredFetch({ honourAbort: false })
    localStorage.setItem('access_token', 'tok-1')

    const first = rejection(api.listDocuments())
    const second = rejection(api.getDocument(1))
    calls[0].resolve(jsonResponse(TOKEN_EXPIRED_BODY, 401))
    calls[1].resolve(jsonResponse(TOKEN_EXPIRED_BODY, 401))
    const errors = await Promise.all([first, second])

    expect(errors.map((error) => error.kind)).toEqual(['unauthorized', 'unauthorized'])
    expect(handler).toHaveBeenCalledTimes(1)
    expect(listener).toHaveBeenCalledTimes(1)
  })

  it('aborts the other protected requests, but the request that got the 401 is "unauthorized"', async () => {
    const { api, session } = await loadApiAndSession()
    const { handler } = watchSession(session)
    // What a listener sees in the registry: the request that got the 401 has already left it.
    let seenByListener = null
    session.onSessionEnd(() => {
      seenByListener = session.inFlightCountForTesting()
    })
    const { calls } = deferredFetch({ honourAbort: true })
    localStorage.setItem('access_token', 'tok-1')

    const trigger = rejection(api.listDocuments())
    const sibling = rejection(api.getDocument(1))
    calls[0].resolve(jsonResponse(TOKEN_EXPIRED_BODY, 401))

    const triggerError = await trigger
    const siblingError = await sibling

    expect(triggerError.kind).toBe('unauthorized')
    expect(siblingError.kind).toBe('aborted')
    expect(siblingError.status).toBe(0)
    expect(siblingError.message).toBe('Request cancelled.')
    expect(handler).toHaveBeenCalledTimes(1)
    expect(seenByListener).toBe(1)
  })

  it('with no token at all never calls the server and ends the session once', async () => {
    const { api, session } = await loadApiAndSession()
    const { handler } = watchSession(session)
    const fetchStub = stubFetch(jsonResponse({}))

    const error = await rejection(api.listDocuments())

    expect(fetchStub).not.toHaveBeenCalled()
    expect(error.kind).toBe('unauthorized')
    expect(error.status).toBe(401)
    expect(error.message).toBe('Please log in to continue.')
    expect(handler).toHaveBeenCalledTimes(1)
  })

  it('from an old request cannot end a newer session that was issued the same token string', async () => {
    const { api, session } = await loadApiAndSession()
    // The stub ignores the abort signal, like a response that was already fully received.
    const { calls } = deferredFetch({ honourAbort: false })

    const firstLogin = api.login('user@example.com', 'pw')
    calls[0].resolve(jsonResponse({ access_token: 'tok-same', token_type: 'bearer' }))
    await firstLogin

    const oldRequest = rejection(api.listDocuments())
    session.logout()
    expect(calls[1].init.signal.aborted).toBe(true)

    // The newer session is issued the very same token string.
    const secondLogin = api.login('user@example.com', 'pw')
    calls[2].resolve(jsonResponse({ access_token: 'tok-same', token_type: 'bearer' }))
    await secondLogin
    const { handler, listener } = watchSession(session)

    calls[1].resolve(jsonResponse(TOKEN_EXPIRED_BODY, 401))
    const error = await oldRequest

    expect(error.kind).toBe('unauthorized')
    expect(localStorage.getItem('access_token')).toBe('tok-same')
    expect(handler).not.toHaveBeenCalled()
    expect(listener).not.toHaveBeenCalled()
    expect(session.isSessionEndedForTesting()).toBe(false)

    // The newer session still works.
    const newRequest = api.listDocuments()
    expect(calls[3].init.headers.Authorization).toBe('Bearer tok-same')
    calls[3].resolve(jsonResponse([]))
    await expect(newRequest).resolves.toEqual([])
  })
})

describe('error shapes end to end', () => {
  it.each([
    [
      '429 from the per-IP limiter',
      429,
      { error: 'Rate limit exceeded: 5 per 1 minute' },
      'rate_limited',
      'Too many requests. Please wait a minute and try again.',
      null,
    ],
    [
      '429 daily quota',
      429,
      { detail: 'The daily usage limit has been reached' },
      'quota_exceeded',
      'The daily usage limit has been reached',
      'The daily usage limit has been reached',
    ],
    [
      '409 key reused',
      409,
      { detail: 'This Idempotency-Key was already used with a different request' },
      'idempotency_key_reused',
      'This Idempotency-Key was already used with a different request',
      'This Idempotency-Key was already used with a different request',
    ],
    [
      '409 in progress',
      409,
      { detail: 'A request with this Idempotency-Key is still in progress' },
      'request_in_progress',
      'A request with this Idempotency-Key is still in progress',
      'A request with this Idempotency-Key is still in progress',
    ],
  ])('%s', async (_name, status, body, kind, message, detail) => {
    const { api, session } = await loadApiAndSession()
    const { handler, listener } = watchSession(session)
    localStorage.setItem('access_token', 'tok-1')
    stubFetch(jsonResponse(body, status))

    const error = await rejection(api.listDocuments())

    expect(error).toBeInstanceOf(api.ApiError)
    expect(error.status).toBe(status)
    expect(error.kind).toBe(kind)
    expect(error.message).toBe(message)
    expect(error.detail).toBe(detail)
    expect(handler).not.toHaveBeenCalled()
    expect(listener).not.toHaveBeenCalled()
    expect(localStorage.getItem('access_token')).toBe('tok-1')
  })
})

describe('the in-flight request registry', () => {
  it.each([
    ['a success', () => stubFetch(jsonResponse([]))],
    ['an HTTP failure (500)', () => stubFetch(jsonResponse({ detail: 'Internal server error' }, 500))],
    [
      'a network failure',
      () => vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch'))),
    ],
    [
      'a response body that cannot be read',
      () =>
        stubFetch({
          ok: true,
          status: 200,
          text: () => Promise.reject(new Error('stream broke')),
        }),
    ],
    ['a 401', () => stubFetch(jsonResponse(TOKEN_EXPIRED_BODY, 401))],
  ])('is empty again after %s', async (_name, arrangeFetch) => {
    const { api, session } = await loadApiAndSession()
    watchSession(session)
    localStorage.setItem('access_token', 'tok-1')
    arrangeFetch()

    const request = api.listDocuments()
    expect(session.inFlightCountForTesting()).toBe(1)
    await request.catch(() => {})

    expect(session.inFlightCountForTesting()).toBe(0)
  })

  it('is empty again after an abort caused by logout', async () => {
    const { api, session } = await loadApiAndSession()
    const { calls } = deferredFetch({ honourAbort: true })
    localStorage.setItem('access_token', 'tok-1')

    const request = rejection(api.listDocuments())
    expect(session.inFlightCountForTesting()).toBe(1)
    session.logout()
    const error = await request

    expect(calls[0].init.signal.aborted).toBe(true)
    expect(error.kind).toBe('aborted')
    expect(session.inFlightCountForTesting()).toBe(0)
  })

  it('never has an entry for a request that is refused for lack of a token', async () => {
    const { api, session } = await loadApiAndSession()
    watchSession(session)
    const fetchStub = stubFetch(jsonResponse({}))

    const request = rejection(api.listDocuments())
    expect(session.inFlightCountForTesting()).toBe(0)
    await request

    expect(fetchStub).not.toHaveBeenCalled()
    expect(session.inFlightCountForTesting()).toBe(0)
  })

  it('is cleaned up by the request itself, not by the abort', async () => {
    const { api, session } = await loadApiAndSession()
    deferredFetch({ honourAbort: true })
    localStorage.setItem('access_token', 'tok-1')

    const request = rejection(api.listDocuments())
    expect(session.inFlightCountForTesting()).toBe(1)

    session.logout()
    // The signal is aborted, but the request has not run its own cleanup yet.
    expect(session.inFlightCountForTesting()).toBe(1)

    await request
    expect(session.inFlightCountForTesting()).toBe(0)
  })
})

describe('public requests and a new login', () => {
  it('a public request carries no abort signal and is never counted', async () => {
    const { api, session } = await loadApiAndSession()
    const { calls } = deferredFetch({ honourAbort: true })

    const request = api.login('user@example.com', 'pw')
    expect(calls[0].init).not.toHaveProperty('signal')
    expect(session.inFlightCountForTesting()).toBe(0)

    calls[0].resolve(jsonResponse({ access_token: 'tok-1', token_type: 'bearer' }))
    await request

    expect(session.inFlightCountForTesting()).toBe(0)
  })

  it('a valid login re-arms the session, so a later 401 ends it again', async () => {
    const { api, session } = await loadApiAndSession()
    const { handler } = watchSession(session)
    localStorage.setItem('access_token', 'tok-1')
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValueOnce(jsonResponse(TOKEN_EXPIRED_BODY, 401))
        .mockResolvedValueOnce(jsonResponse({ access_token: 'tok-2', token_type: 'bearer' }))
        .mockResolvedValueOnce(jsonResponse(TOKEN_EXPIRED_BODY, 401)),
    )

    await rejection(api.listDocuments())
    expect(handler).toHaveBeenCalledTimes(1)

    await api.login('user@example.com', 'pw')
    const listener = vi.fn()
    session.onSessionEnd(listener)

    await rejection(api.listDocuments())

    expect(handler).toHaveBeenCalledTimes(2)
    expect(listener.mock.calls).toEqual([['expired']])
    expect(localStorage.getItem('access_token')).toBeNull()
  })
})

describe('a login response without a valid token', () => {
  it.each([
    ['an empty access_token', { access_token: '', token_type: 'bearer' }],
    ['no access_token', {}],
    ['a null access_token', { access_token: null }],
  ])('is rejected, not treated as a login: %s', async (_name, body) => {
    const { api, session } = await loadApiAndSession()
    const { handler, listener } = watchSession(session)
    localStorage.setItem('access_token', 'old-token')
    const generationBefore = session.captureSession().generation
    stubFetch(jsonResponse(body))

    const error = await rejection(api.login('user@example.com', 'pw'))

    expect(error).toBeInstanceOf(api.ApiError)
    expect(error.status).toBe(200)
    expect(error.kind).toBe('unknown')
    expect(error.message).toBe('Something went wrong.')
    expect(localStorage.getItem('access_token')).toBe('old-token')
    expect(session.captureSession().generation).toBe(generationBefore)
    expect(session.isSessionEndedForTesting()).toBe(false)
    expect(handler).not.toHaveBeenCalled()
    expect(listener).not.toHaveBeenCalled()
  })
})

describe('listDocuments paging', () => {
  async function requestedUrl(...args) {
    const api = await loadApi()
    localStorage.setItem('access_token', 'tok-abc')
    const fetchStub = stubFetch(jsonResponse([]))

    await api.listDocuments(...args)

    expect(fetchStub).toHaveBeenCalledTimes(1)
    return fetchStub.mock.calls[0][0].replace(api.API_BASE_URL, '')
  }

  it.each([
    ['both, first page', { skip: 0, limit: 100 }, '/documents?skip=0&limit=100'],
    ['both, a later page', { skip: 900, limit: 100 }, '/documents?skip=900&limit=100'],
    ['skip only', { skip: 10 }, '/documents?skip=10'],
    ['limit only', { limit: 100 }, '/documents?limit=100'],
    ['an empty object', {}, '/documents'],
  ])('sends %s as the query string', async (_name, page, expected) => {
    expect(await requestedUrl(page)).toBe(expected)
  })
})

// ---------------------------------------------------------------------------------------------
// FI-3.3: downloading a document. A successful body is a Blob; everything else is as before.
// ---------------------------------------------------------------------------------------------

describe('downloadDocument', () => {
  // Bytes that are not valid UTF-8: reading them as text would damage them.
  const BYTES = [0, 255, 128, 10, 13, 65]

  async function signedIn() {
    const modules = await loadApiAndSession()
    const watch = watchSession(modules.session)
    localStorage.setItem('access_token', 'tok-dl')
    return { ...modules, ...watch }
  }

  // A response that records which way its body was read.
  const recorded = ({ ok, status, text = '' }) => ({
    ok,
    status,
    text: vi.fn(() => Promise.resolve(text)),
    blob: vi.fn(() => Promise.resolve(new Blob([text]))),
  })

  it('asks for the file with the bearer token and returns its exact bytes as a Blob', async () => {
    const { api, session } = await signedIn()
    const fetchStub = stubFetch(new Response(new Uint8Array(BYTES), { status: 200 }))

    const blob = await api.downloadDocument(5)

    const [url, init] = fetchStub.mock.calls[0]
    expect(url).toBe(`${api.API_BASE_URL}/documents/5/download`)
    expect(init.method).toBe('GET')
    expect(init.headers).toEqual({ Authorization: 'Bearer tok-dl' })
    expect(init.body).toBeUndefined()
    expect([...new Uint8Array(await blob.arrayBuffer())]).toEqual(BYTES)
    expect(session.inFlightCountForTesting()).toBe(0)
  })

  it('encodes the id, so it cannot change the path', async () => {
    const { api } = await signedIn()
    const fetchStub = stubFetch(new Response('x'))

    await api.downloadDocument('1/2?x=3')

    expect(fetchStub.mock.calls[0][0]).toBe(`${api.API_BASE_URL}/documents/1%2F2%3Fx%3D3/download`)
  })

  it.each([
    ['a JSON file', '{"detail":"this is the file"}'],
    ['an empty file', ''],
    ['text that is not JSON', 'plain words'],
  ])('returns %s as it is, never parsed', async (_name, content) => {
    const { api } = await signedIn()
    const response = recorded({ ok: true, status: 200, text: content })
    stubFetch(response)

    const blob = await api.downloadDocument(1)

    expect(blob).toBeInstanceOf(Blob)
    expect(await blob.text()).toBe(content)
    expect(response.text).not.toHaveBeenCalled()
  })

  it.each([
    [404, '{"detail":"File not found"}', 'not_found', 'File not found'],
    [500, '{"detail":"Internal server error"}', 'server_error', 'Internal server error'],
    [502, '<html>bad gateway</html>', 'server_error', 'Something went wrong.'],
    [404, '', 'not_found', 'Something went wrong.'],
  ])('a %i with body %j is an ApiError, never a file', async (status, text, kind, message) => {
    const { api, session, handler } = await signedIn()
    const response = recorded({ ok: false, status, text })
    stubFetch(response)

    const error = await rejection(api.downloadDocument(1))

    expect(error).toBeInstanceOf(api.ApiError)
    expect([error.status, error.kind, error.message]).toEqual([status, kind, message])
    expect(response.blob).not.toHaveBeenCalled()
    expect(handler).not.toHaveBeenCalled()
    expect(session.inFlightCountForTesting()).toBe(0)
  })

  it.each([
    ['the connection fails', () => vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('x')))],
    [
      'the body cannot be read',
      () => stubFetch({ ok: true, status: 200, blob: () => Promise.reject(new Error('broke')) }),
    ],
  ])('is a "network" error when %s', async (_name, arrange) => {
    const { api, session } = await signedIn()
    arrange()

    const error = await rejection(api.downloadDocument(1))

    expect([error.kind, error.status]).toEqual(['network', 0])
    expect(session.inFlightCountForTesting()).toBe(0)
  })

  it('is "aborted" when the session ends while the file is on its way', async () => {
    const { api, session } = await signedIn()
    deferredFetch({ honourAbort: true })

    const pending = rejection(api.downloadDocument(1))
    session.logout()

    expect((await pending).kind).toBe('aborted')
    expect(session.inFlightCountForTesting()).toBe(0)
  })

  it('other requests still read their body as text, never as a Blob', async () => {
    const { api } = await signedIn()
    const response = recorded({ ok: true, status: 200, text: '[{"id":1}]' })
    stubFetch(response)

    await expect(api.listDocuments()).resolves.toEqual([{ id: 1 }])

    expect(response.blob).not.toHaveBeenCalled()
  })
})
