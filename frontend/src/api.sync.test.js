// Tests of how api.js behaves when the session changes underneath it: a logout or a sign-in in
// another tab, two logins in the same tab, and responses that arrive after the session moved on.
import { afterEach, describe, expect, it, vi } from 'vitest'

// Every test gets its own copy of both modules. api.js is imported first, then session.js, so they
// share one registry and api.js talks to the session module the test controls.
async function loadApiAndSession() {
  vi.resetModules()
  const api = await import('./api.js')
  const session = await import('./session.js')
  return { api, session }
}

// A fetch whose answers the test decides, one request at a time. With honourAbort the request
// rejects when its signal is aborted (what a real fetch does); without it the request carries on
// and can still be answered, which is how a late response is simulated.
function deferredFetch({ honourAbort = true } = {}) {
  const calls = []

  const stub = vi.fn(
    (url, init) =>
      new Promise((resolve, reject) => {
        calls.push({ url, init, resolve, reject })

        if (honourAbort && init?.signal) {
          init.signal.addEventListener(
            'abort',
            () => reject(new DOMException('The operation was aborted.', 'AbortError')),
            { once: true },
          )
        }
      }),
  )

  vi.stubGlobal('fetch', stub)
  return { stub, calls }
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

// Records what the session tells the app. The expiry handler is replaced so jsdom is never asked
// to navigate.
function watchSession(session) {
  const expired = vi.fn()
  const ended = vi.fn()
  session.setSessionExpiredHandler(expired)
  session.onSessionEnd(ended)
  return { expired, ended }
}

// jsdom does not deliver `storage` events itself, so a test makes what another tab's write causes.
function remoteChange(newValue) {
  const oldValue = localStorage.getItem('access_token')

  if (newValue === null) {
    localStorage.removeItem('access_token')
  } else {
    localStorage.setItem('access_token', newValue)
  }

  window.dispatchEvent(
    new StorageEvent('storage', { key: 'access_token', oldValue, newValue, storageArea: localStorage }),
  )
}

const stops = []

function startSync(session) {
  stops.push(session.startStorageSync())
}

afterEach(() => {
  while (stops.length > 0) {
    stops.pop()()
  }
})

describe('a login that races with a change of session', () => {
  it('is rejected as "session_changed" when the user logs out after submitting it', async () => {
    const { api, session } = await loadApiAndSession()
    watchSession(session)
    const { calls } = deferredFetch()

    const attempt = api.login('user@example.com', 'pw')
    session.logout()
    calls[0].resolve(jsonResponse({ access_token: 'tok-NEW', token_type: 'bearer' }))
    const error = await rejection(attempt)

    expect(error).toBeInstanceOf(api.ApiError)
    expect(error.kind).toBe('session_changed')
    expect(error.message).toBe('Your session changed in another tab. Please log in again.')
    expect(localStorage.getItem('access_token')).toBeNull()
    expect(session.isSessionEndedForTesting()).toBe(true)
  })

  it('establishes the session when the logout happened before it was submitted', async () => {
    const { api, session } = await loadApiAndSession()
    watchSession(session)
    session.setToken('tok-A')
    session.logout()
    const { calls } = deferredFetch()

    const attempt = api.login('user@example.com', 'pw')
    calls[0].resolve(jsonResponse({ access_token: 'tok-NEW', token_type: 'bearer' }))
    const data = await attempt

    expect(data).toEqual({ access_token: 'tok-NEW', token_type: 'bearer' })
    expect(localStorage.getItem('access_token')).toBe('tok-NEW')
    expect(session.isSessionEndedForTesting()).toBe(false)
  })

  it('is rejected as "session_changed" when another tab logs out after it was submitted', async () => {
    const { api, session } = await loadApiAndSession()
    watchSession(session)
    session.setToken('tok-A')
    startSync(session)
    const { calls } = deferredFetch()

    const attempt = api.login('user@example.com', 'pw')
    remoteChange(null)
    calls[0].resolve(jsonResponse({ access_token: 'tok-NEW', token_type: 'bearer' }))
    const error = await rejection(attempt)

    expect(error.kind).toBe('session_changed')
    expect(localStorage.getItem('access_token')).toBeNull()
  })

  it('is not blocked by an older protected request whose 401 arrives first', async () => {
    const { api, session } = await loadApiAndSession()
    watchSession(session)
    session.setToken('tok-A')
    const { calls } = deferredFetch()

    const protectedRequest = api.listDocuments()
    const attempt = api.login('user@example.com', 'pw')
    // The old token is rejected: that expires the session, but it is not an explicit session action.
    calls[0].resolve(jsonResponse({ detail: 'Invalid token' }, 401))
    const protectedError = await rejection(protectedRequest)
    calls[1].resolve(jsonResponse({ access_token: 'tok-NEW', token_type: 'bearer' }))
    const data = await attempt

    expect(protectedError.status).toBe(401)
    expect(data.access_token).toBe('tok-NEW')
    expect(localStorage.getItem('access_token')).toBe('tok-NEW')
    expect(session.isSessionEndedForTesting()).toBe(false)
  })
})

describe('requests that outlive their session', () => {
  it('a late 401 for the old token leaves the new session alone', async () => {
    const { api, session } = await loadApiAndSession()
    const { expired } = watchSession(session)
    session.setToken('tok-A')
    startSync(session)
    const { calls } = deferredFetch({ honourAbort: false })

    const oldRequest = api.listDocuments()
    remoteChange('tok-B') // another tab signed in as someone else
    calls[0].resolve(jsonResponse({ detail: 'Invalid token' }, 401))
    const error = await rejection(oldRequest)

    expect(error.status).toBe(401)
    expect(expired).not.toHaveBeenCalled()
    expect(session.isSessionEndedForTesting()).toBe(false)
    expect(localStorage.getItem('access_token')).toBe('tok-B')
  })

  it('a late 401 is ignored even when the new session has the same token string', async () => {
    const { api, session } = await loadApiAndSession()
    const { expired } = watchSession(session)
    session.setToken('tok-A')
    startSync(session)
    const { calls } = deferredFetch({ honourAbort: false })

    const oldRequest = api.listDocuments()
    remoteChange(null) // logged out in another tab ...
    remoteChange('tok-A') // ... and logged in again, with the same token string
    calls[0].resolve(jsonResponse({ detail: 'Invalid token' }, 401))
    await rejection(oldRequest)

    expect(expired).not.toHaveBeenCalled()
    expect(session.isSessionEndedForTesting()).toBe(false)
    expect(localStorage.getItem('access_token')).toBe('tok-A')
  })

  it('a logout in another tab aborts the in-flight request and empties the registry', async () => {
    const { api, session } = await loadApiAndSession()
    watchSession(session)
    session.setToken('tok-A')
    startSync(session)
    deferredFetch()

    const request = api.listDocuments()
    expect(session.inFlightCountForTesting()).toBe(1)
    remoteChange(null)
    const error = await rejection(request)

    expect(error.kind).toBe('aborted')
    expect(session.inFlightCountForTesting()).toBe(0)
  })

  it('a replacement in another tab aborts the old request, and the next one uses the new token', async () => {
    const { api, session } = await loadApiAndSession()
    watchSession(session)
    session.setToken('tok-A')
    startSync(session)
    const { calls } = deferredFetch()

    const oldRequest = api.listDocuments()
    remoteChange('tok-B')
    const error = await rejection(oldRequest)
    const nextRequest = api.listDocuments()
    calls[1].resolve(jsonResponse([]))
    await nextRequest

    expect(error.kind).toBe('aborted')
    expect(calls[0].init.headers.Authorization).toBe('Bearer tok-A')
    expect(calls[1].init.headers.Authorization).toBe('Bearer tok-B')
    expect(session.inFlightCountForTesting()).toBe(0)
  })
})

describe('two logins in the same tab: the latest submitted one wins', () => {
  it('the newer attempt answers first, then the older one is ignored', async () => {
    const { api, session } = await loadApiAndSession()
    watchSession(session)
    const { calls } = deferredFetch()

    const older = api.login('a@example.com', 'pw-a')
    const newer = api.login('b@example.com', 'pw-b')
    calls[1].resolve(jsonResponse({ access_token: 'tok-B', token_type: 'bearer' }))
    await newer
    calls[0].resolve(jsonResponse({ access_token: 'tok-A', token_type: 'bearer' }))
    const error = await rejection(older)

    expect(error.kind).toBe('aborted')
    expect(localStorage.getItem('access_token')).toBe('tok-B')
    expect(session.isSessionEndedForTesting()).toBe(false)
  })

  it('the older attempt answers first, but is already out of date and stores nothing', async () => {
    const { api, session } = await loadApiAndSession()
    watchSession(session)
    const { calls } = deferredFetch()

    const older = api.login('a@example.com', 'pw-a')
    const newer = api.login('b@example.com', 'pw-b')
    calls[0].resolve(jsonResponse({ access_token: 'tok-A', token_type: 'bearer' }))
    const error = await rejection(older)
    expect(localStorage.getItem('access_token')).toBeNull()

    calls[1].resolve(jsonResponse({ access_token: 'tok-B', token_type: 'bearer' }))
    await newer

    expect(error.kind).toBe('aborted')
    expect(localStorage.getItem('access_token')).toBe('tok-B')
  })

  it('an older attempt that fails still shows its real error', async () => {
    const { api, session } = await loadApiAndSession()
    watchSession(session)
    const { calls } = deferredFetch()

    const older = api.login('a@example.com', 'wrong')
    const newer = api.login('b@example.com', 'pw-b')
    calls[0].resolve(jsonResponse({ detail: 'Incorrect email or password' }, 401))
    const error = await rejection(older)
    calls[1].resolve(jsonResponse({ access_token: 'tok-B', token_type: 'bearer' }))
    await newer

    expect(error.status).toBe(401)
    expect(error.kind).not.toBe('aborted')
    expect(localStorage.getItem('access_token')).toBe('tok-B')
  })

  it('two attempts one after the other both establish a session', async () => {
    const { api, session } = await loadApiAndSession()
    watchSession(session)
    const { calls } = deferredFetch()

    const first = api.login('a@example.com', 'pw-a')
    calls[0].resolve(jsonResponse({ access_token: 'tok-A', token_type: 'bearer' }))
    await first
    expect(localStorage.getItem('access_token')).toBe('tok-A')

    const second = api.login('b@example.com', 'pw-b')
    calls[1].resolve(jsonResponse({ access_token: 'tok-B', token_type: 'bearer' }))
    await second

    expect(localStorage.getItem('access_token')).toBe('tok-B')
    expect(session.isSessionEndedForTesting()).toBe(false)
  })
})
