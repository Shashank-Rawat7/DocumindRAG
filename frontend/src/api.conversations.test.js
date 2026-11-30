// The conversation calls of api.js (three reads and the deletion): what they send, and how failures
// come back.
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

async function rejection(promise) {
  try {
    await promise
  } catch (error) {
    return error
  }
  throw new Error('Expected the promise to reject, but it resolved')
}

describe('conversation requests', () => {
  it('listConversations asks for the given page with the bearer token', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(jsonResponse([{ id: 1 }]))

    const data = await api.listConversations(0, 21)

    const [url, init] = fetchStub.mock.calls[0]
    expect(url).toBe(`${api.API_BASE_URL}/conversations?skip=0&limit=21`)
    expect(init.method).toBe('GET')
    expect(init.headers).toEqual({ Authorization: 'Bearer tok-A' })
    expect(data).toEqual([{ id: 1 }])
  })

  it('listConversations passes skip and limit through as given', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(jsonResponse([]))

    await api.listConversations(20, 21)

    expect(fetchStub.mock.calls[0][0]).toBe(`${api.API_BASE_URL}/conversations?skip=20&limit=21`)
  })

  it('getConversation asks for that conversation', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(jsonResponse({ id: 12 }))

    const data = await api.getConversation(12)

    const [url, init] = fetchStub.mock.calls[0]
    expect(url).toBe(`${api.API_BASE_URL}/conversations/12`)
    expect(init.headers).toEqual({ Authorization: 'Bearer tok-A' })
    expect(data).toEqual({ id: 12 })
  })

  it('getConversation encodes the id, so it cannot change the path', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(jsonResponse({}))

    await api.getConversation('1/2?x=3')

    expect(fetchStub.mock.calls[0][0]).toBe(`${api.API_BASE_URL}/conversations/1%2F2%3Fx%3D3`)
  })

  it('listMessages asks for the given page of that conversation', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(jsonResponse([]))

    await api.listMessages(12, 50, 51)

    expect(fetchStub.mock.calls[0][0]).toBe(
      `${api.API_BASE_URL}/conversations/12/messages?skip=50&limit=51`,
    )
  })

  it('listMessages encodes the id, so it cannot change the path', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(jsonResponse([]))

    await api.listMessages('1/2', 0, 51)

    expect(fetchStub.mock.calls[0][0]).toBe(
      `${api.API_BASE_URL}/conversations/1%2F2/messages?skip=0&limit=51`,
    )
  })

  it('a 404 is "not_found" with the backend text, and does not end the session', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    stubFetch(jsonResponse({ detail: 'Conversation not found' }, 404))

    const error = await rejection(api.getConversation(99))

    expect(error).toBeInstanceOf(api.ApiError)
    expect(error.kind).toBe('not_found')
    expect(error.status).toBe(404)
    expect(error.message).toBe('Conversation not found')
    expect(localStorage.getItem('access_token')).toBe('tok-A')
    expect(session.isSessionEndedForTesting()).toBe(false)
  })

  it('a 401 ends the session', async () => {
    const { api, session } = await loadApiAndSession()
    const expired = vi.fn()
    session.setSessionExpiredHandler(expired)
    session.setToken('tok-A')
    stubFetch(jsonResponse({ detail: 'Invalid token' }, 401))

    const error = await rejection(api.listConversations(0, 21))

    expect(error.kind).toBe('unauthorized')
    expect(expired).toHaveBeenCalledTimes(1)
    expect(localStorage.getItem('access_token')).toBeNull()
  })

  it('a network failure is a "network" error', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))

    const error = await rejection(api.listMessages(12, 0, 51))

    expect(error.kind).toBe('network')
    expect(error.status).toBe(0)
  })

  it('a request cancelled because the session ended is an "aborted" error', async () => {
    const { api, session } = await loadApiAndSession()
    session.setSessionExpiredHandler(() => {})
    session.setToken('tok-A')
    vi.stubGlobal(
      'fetch',
      vi.fn(
        (url, init) =>
          new Promise((resolve, reject) => {
            init.signal.addEventListener('abort', () => reject(new DOMException('x', 'AbortError')))
          }),
      ),
    )

    const pending = api.listConversations(0, 21)
    session.logout()
    const error = await rejection(pending)

    expect(error.kind).toBe('aborted')
    expect(session.inFlightCountForTesting()).toBe(0)
  })
})

describe('deleteConversation', () => {
  it('sends an authenticated DELETE with no body, and an empty 204 is null', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(new Response(null, { status: 204 }))

    await expect(api.deleteConversation(12)).resolves.toBeNull()

    expect(fetchStub).toHaveBeenCalledTimes(1)
    const [url, init] = fetchStub.mock.calls[0]
    expect(url).toBe(`${api.API_BASE_URL}/conversations/12`)
    expect(init.method).toBe('DELETE')
    expect(init.headers).toEqual({ Authorization: 'Bearer tok-A' })
    expect(init.body).toBeUndefined()
  })

  it('encodes the id, so it cannot change the path', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    const fetchStub = stubFetch(new Response(null, { status: 204 }))

    await api.deleteConversation('1/2')

    expect(fetchStub.mock.calls[0][0]).toBe(`${api.API_BASE_URL}/conversations/1%2F2`)
  })

  it('a 404 is "not_found" and keeps the session', async () => {
    const { api, session } = await loadApiAndSession()
    session.setToken('tok-A')
    stubFetch(jsonResponse({ detail: 'Conversation not found' }, 404))

    const error = await rejection(api.deleteConversation(99))

    expect([error.kind, error.status]).toEqual(['not_found', 404])
    expect(localStorage.getItem('access_token')).toBe('tok-A')
  })
})
