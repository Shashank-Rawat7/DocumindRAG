// The conversation pages inside the whole app (routes, guard, header, session bridge and the real
// api.js), with only fetch replaced. These tests use the shared session instance the components
// import, so each one starts from a known session and puts it back afterwards.
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, useLocation, useNavigationType } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { API_BASE_URL } from './api'
import AppRoutes from './AppRoutes'
import { DRAFT_PREFIX, readDraft, saveDraft } from './askDraft'
import { RESTORED_WITH_KEY_NOTICE } from './conversationData'
import { logout, setSessionExpiredHandler, setToken } from './session'

const AT = '2026-01-01T12:00:00Z'

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

// Replaces fetch with a function that is told about every request (path without the API base,
// method and bearer header) and answers it. Returns the list of requests made so far.
function routedFetch(answer) {
  const calls = []

  vi.stubGlobal(
    'fetch',
    vi.fn(async (url, init = {}) => {
      const call = {
        path: String(url).slice(API_BASE_URL.length),
        method: init.method ?? 'GET',
        token: init.headers?.Authorization?.replace('Bearer ', '') ?? null,
      }
      calls.push(call)
      return answer(call)
    }),
  )

  return calls
}

const conversationMeta = (id) => ({ id, title: null, created_at: AT, updated_at: AT })
const chatMessage = (id, content) => ({
  id,
  seq: id,
  role: 'user',
  content,
  created_at: AT,
  citations: [],
})

// A server with one account per token. `users[token]` has `list` (its conversations) and
// `conversations[id]` = { messages }. Any other token is refused; any other id is a 404.
function server(users, { hold } = {}) {
  return (call) => {
    const user = users[call.token]

    if (!user) {
      return jsonResponse({ detail: 'Invalid token' }, 401)
    }

    if (call.path.startsWith('/documents')) {
      return jsonResponse([])
    }

    const held = hold?.(call)
    if (held) {
      return held
    }

    if (call.path.startsWith('/conversations?')) {
      return jsonResponse((user.list ?? []).map((id) => conversationMeta(id)))
    }

    const match = call.path.match(/^\/conversations\/(\d+)(\/messages)?(\?.*)?$/)
    const conversation = match && user.conversations?.[Number(match[1])]

    if (!conversation) {
      return jsonResponse({ detail: 'Conversation not found' }, 404)
    }

    return jsonResponse(match[2] ? conversation.messages : conversationMeta(Number(match[1])))
  }
}

function deferred() {
  let resolve
  const promise = new Promise((promiseResolve) => {
    resolve = promiseResolve
  })
  return { promise, resolve }
}

function LocationProbe() {
  const location = useLocation()
  return <p data-testid="location">{`${location.pathname}${location.search}`}</p>
}

function renderApp(initialEntry) {
  return render(
    <MemoryRouter initialEntries={[initialEntry]}>
      <LocationProbe />
      <AppRoutes />
    </MemoryRouter>,
  )
}

const where = () => screen.getByTestId('location').textContent

// What another tab's write looks like to this tab.
function remoteChange(newValue) {
  const oldValue = localStorage.getItem('access_token')

  if (newValue === null) {
    localStorage.removeItem('access_token')
  } else {
    localStorage.setItem('access_token', newValue)
  }

  act(() => {
    window.dispatchEvent(
      new StorageEvent('storage', { key: 'access_token', oldValue, newValue, storageArea: localStorage }),
    )
  })
}

afterEach(() => {
  // The test file's own afterEach runs before the setup file's cleanup, so unmount first.
  cleanup()
  setSessionExpiredHandler(null)
  logout()
})

const A = { list: [12], conversations: { 12: { messages: [chatMessage(1, 'A private message')] } } }
const B = { list: [2], conversations: { 20: { messages: [chatMessage(1, 'B message')] } } }

describe('the conversation routes and the guard', () => {
  it('sends a visitor without a session from /conversations to login, remembering the page', async () => {
    routedFetch(server({}))

    renderApp('/conversations')

    expect(await screen.findByRole('heading', { name: 'Login to DocuMind' })).toBeInTheDocument()
    expect(where()).toBe('/login?next=%2Fconversations')
  })

  it('sends a visitor without a session from a conversation to login, remembering that page', async () => {
    routedFetch(server({}))

    renderApp('/conversations/12')

    expect(await screen.findByRole('heading', { name: 'Login to DocuMind' })).toBeInTheDocument()
    expect(where()).toBe('/login?next=%2Fconversations%2F12')
  })

  it('shows the list to a signed-in user, and a conversation opens from it', async () => {
    setToken('tok-A')
    const calls = routedFetch(server({ 'tok-A': A }))
    renderApp('/conversations')

    fireEvent.click(await screen.findByRole('link', { name: 'Conversation #12' }))

    expect(where()).toBe('/conversations/12')
    expect(await screen.findByText('A private message')).toBeInTheDocument()
    expect(calls.every((call) => call.token === 'tok-A')).toBe(true)
  })

  it('has a Conversations link in the header only while signed in, and it leads to the list', async () => {
    setToken('tok-A')
    routedFetch(server({ 'tok-A': A }))
    renderApp('/documents')

    fireEvent.click(await screen.findByRole('link', { name: 'Conversations' }))

    expect(where()).toBe('/conversations')
    expect(await screen.findByRole('heading', { name: 'My Conversations' })).toBeInTheDocument()
  })

  it('has no Conversations link without a session', async () => {
    routedFetch(server({}))

    renderApp('/login')

    expect(screen.queryByRole('link', { name: 'Conversations' })).not.toBeInTheDocument()
  })

  it('an id that cannot exist shows "not found" and sends no conversation request', async () => {
    setToken('tok-A')
    const calls = routedFetch(server({ 'tok-A': A }))

    renderApp('/conversations/abc')

    expect(await screen.findByRole('heading', { name: 'Conversation not found' })).toBeInTheDocument()
    expect(calls.filter((call) => call.path.startsWith('/conversations'))).toEqual([])
  })
})

describe('switching user', () => {
  // A new identity in this tab (for example a new login) changes the session generation, which
  // remounts the protected page. The page stays where it is, so this shows the remount itself.
  it('on the list: the old user\'s conversations are gone at once, the new user\'s are shown, and the old token is not used again', async () => {
    setToken('tok-A')
    const calls = routedFetch(server({ 'tok-A': A, 'tok-B': B }))
    renderApp('/conversations')
    expect(await screen.findByRole('link', { name: 'Conversation #12' })).toBeInTheDocument()
    const oldTokenRequests = calls.filter((call) => call.token === 'tok-A').length

    act(() => {
      setToken('tok-B')
    })

    expect(screen.queryByRole('link', { name: 'Conversation #12' })).not.toBeInTheDocument()
    expect(await screen.findByRole('link', { name: 'Conversation #2' })).toBeInTheDocument()
    expect(calls.filter((call) => call.token === 'tok-A')).toHaveLength(oldTokenRequests)
  })

  it('on a conversation: the old user\'s messages are gone at once, and the new user gets the neutral "not found"', async () => {
    setToken('tok-A')
    const calls = routedFetch(server({ 'tok-A': A, 'tok-B': B }))
    renderApp('/conversations/12')
    expect(await screen.findByText('A private message')).toBeInTheDocument()
    const oldTokenRequests = calls.filter((call) => call.token === 'tok-A').length

    act(() => {
      setToken('tok-B')
    })

    expect(screen.queryByText('A private message')).not.toBeInTheDocument()
    expect(await screen.findByRole('heading', { name: 'Conversation not found' })).toBeInTheDocument()
    expect(screen.queryByText('A private message')).not.toBeInTheDocument()
    expect(calls.filter((call) => call.token === 'tok-A')).toHaveLength(oldTokenRequests)
  })

  // Another tab signing in as someone else ends this session as "replaced" and the app goes to
  // "/" and on to /documents (approved in F1.3). The page may mount more than once on the way,
  // so the request count is not pinned; what matters is whose data is shown and whose token is used.
  it('another tab signing in: the list answer that arrives late is never shown, and only the new token is used afterwards', async () => {
    setToken('tok-A')
    const late = deferred()
    const calls = routedFetch(
      server({ 'tok-A': A, 'tok-B': B }, { hold: (call) => call.token === 'tok-A' && late.promise }),
    )
    renderApp('/conversations')
    await waitFor(() => expect(calls).toHaveLength(1))

    remoteChange('tok-B')
    await waitFor(() => expect(where()).toBe('/documents'))
    await act(async () => {
      late.resolve(jsonResponse([conversationMeta(12)]))
    })

    expect(screen.queryByText('Conversation #12')).not.toBeInTheDocument()
    expect(calls.slice(1).every((call) => call.token === 'tok-B')).toBe(true)
  })

  it('another tab signing in: a late answer to the old user\'s conversation is never shown', async () => {
    setToken('tok-A')
    const late = deferred()
    const calls = routedFetch(
      server(
        { 'tok-A': A, 'tok-B': B },
        { hold: (call) => call.token === 'tok-A' && call.path.includes('/messages') && late.promise },
      ),
    )
    renderApp('/conversations/12')
    await waitFor(() => expect(calls.some((call) => call.path.includes('/messages'))).toBe(true))

    remoteChange('tok-B')
    await waitFor(() => expect(where()).toBe('/documents'))
    await act(async () => {
      late.resolve(jsonResponse([chatMessage(1, 'A private message')]))
    })

    expect(screen.queryByText('A private message')).not.toBeInTheDocument()
    expect(calls.slice(2).every((call) => call.token === 'tok-B')).toBe(true)
  })
})

describe('ending the session on a conversation page', () => {
  it('logging out goes to plain /login', async () => {
    setToken('tok-A')
    routedFetch(server({ 'tok-A': A }))
    renderApp('/conversations/12')
    await screen.findByText('A private message')

    fireEvent.click(screen.getByRole('button', { name: 'Logout' }))

    expect(await screen.findByRole('heading', { name: 'Login to DocuMind' })).toBeInTheDocument()
    expect(where()).toBe('/login')
  })

  it('an expired token goes to login, remembering the conversation', async () => {
    setToken('tok-stale')
    routedFetch(server({}))

    renderApp('/conversations/12')

    expect(await screen.findByRole('heading', { name: 'Login to DocuMind' })).toBeInTheDocument()
    expect(where()).toBe('/login?next=%2Fconversations%2F12')
    expect(localStorage.getItem('access_token')).toBeNull()
  })
})

// ---- asking a question, inside the whole app --------------------------------------------------

function tokenFor(email, tag = '') {
  const base64url = (text) => btoa(text).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
  return `${base64url('{"alg":"HS256"}')}.${base64url(JSON.stringify({ sub: email }))}.sig${tag}`
}

function NavigationProbe() {
  const location = useLocation()
  const type = useNavigationType()

  return <p data-testid="nav">{`${type} ${location.pathname}${location.search}`}</p>
}

function renderAppWithNavigation(initialEntry) {
  return render(
    <MemoryRouter initialEntries={[initialEntry]}>
      <NavigationProbe />
      <AppRoutes />
    </MemoryRouter>,
  )
}

// A server for the ask tests: every request is recorded with its body and Idempotency-Key, and
// `answer(call)` decides about POST /ask. Conversation reads and login are answered as in `routes`.
function askServer({ tokens, answer, messagesOf = () => [], loginTo = () => null }) {
  const calls = []

  vi.stubGlobal(
    'fetch',
    vi.fn(async (url, init = {}) => {
      const call = {
        path: String(url).slice(API_BASE_URL.length),
        method: init.method ?? 'GET',
        token: init.headers?.Authorization?.replace('Bearer ', '') ?? null,
        key: init.headers?.['Idempotency-Key'] ?? null,
        body: init.body ? JSON.parse(init.body) : null,
      }
      calls.push(call)

      if (call.path === '/auth/login') {
        return jsonResponse({ access_token: loginTo(call), token_type: 'bearer' })
      }

      if (call.path.startsWith('/documents')) {
        return jsonResponse([])
      }

      if (!tokens().includes(call.token)) {
        return jsonResponse({ detail: 'Invalid or expired token' }, 401)
      }

      if (call.path === '/ask') {
        return answer(call)
      }

      const match = call.path.match(/^\/conversations\/(\d+)(\/messages)?(\?.*)?$/)

      if (!match) {
        return jsonResponse([])
      }

      return jsonResponse(match[2] ? messagesOf(Number(match[1])) : conversationMeta(Number(match[1])))
    }),
  )

  return calls
}

const pair = (conversationId, question) => ({
  status: 'answered',
  replayed: false,
  conversation_id: conversationId,
  user_message: { id: 1, seq: 1, role: 'user', content: question, created_at: AT, citations: [] },
  assistant_message: { id: 2, seq: 2, role: 'assistant', content: 'The answer', created_at: AT, citations: [] },
})

describe('asking a question in the whole app', () => {
  it('sends a visitor without a session from /conversations/new to login, remembering the page', async () => {
    askServer({ tokens: () => [], answer: () => jsonResponse({}) })

    renderApp('/conversations/new')

    expect(await screen.findByRole('heading', { name: 'Login to DocuMind' })).toBeInTheDocument()
    expect(where()).toBe('/login?next=%2Fconversations%2Fnew')
  })

  it('"New conversation" on the list leads to the question page', async () => {
    const token = tokenFor('a@example.com')
    setToken(token)
    askServer({ tokens: () => [token], answer: () => jsonResponse({}) })
    renderApp('/conversations')

    fireEvent.click(await screen.findByRole('link', { name: 'New conversation' }))

    expect(where()).toBe('/conversations/new')
    expect(await screen.findByRole('heading', { name: 'New conversation' })).toBeInTheDocument()
  })

  it('the first question creates a conversation: the page goes to it (replacing the entry) and shows what was stored', async () => {
    const token = tokenFor('a@example.com')
    setToken(token)
    const calls = askServer({
      tokens: () => [token],
      answer: () => jsonResponse(pair(31, 'My first question')),
      messagesOf: () => [
        { id: 1, seq: 1, role: 'user', content: 'My first question', created_at: AT, citations: [] },
        { id: 2, seq: 2, role: 'assistant', content: 'The answer', created_at: AT, citations: [] },
      ],
    })
    renderAppWithNavigation('/conversations/new')

    fireEvent.change(await screen.findByLabelText('Your question'), {
      target: { value: 'My first question' },
    })
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }))

    expect(await screen.findByText('The answer')).toBeInTheDocument()
    expect(screen.getByTestId('nav').textContent).toBe('REPLACE /conversations/31')
    expect(screen.getByText('My first question')).toBeInTheDocument()

    const ask = calls.find((call) => call.path === '/ask')
    expect(ask.body).toEqual({ question: 'My first question', conversation_id: null })
    expect(ask.key).toEqual(expect.any(String))
    expect(ask.token).toBe(token)
  })

  it('an expired session during a question: login, return, and the question and its key come back', async () => {
    const first = tokenFor('a@example.com', '1')
    const second = tokenFor('a@example.com', '2')
    setToken(first)
    let valid = [first]
    const calls = askServer({
      tokens: () => valid,
      // The first token expires while the user types: the server then refuses it for everything.
      answer: (call) => jsonResponse(pair(12, call.body.question)),
      messagesOf: () => [],
      loginTo: () => {
        valid = [second]
        return second
      },
    })
    renderApp('/conversations/12')

    fireEvent.change(await screen.findByLabelText('Your question'), {
      target: { value: 'Why is the sky blue?' },
    })
    valid = [] // the token expires while the user is typing
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }))

    expect(await screen.findByRole('heading', { name: 'Login to DocuMind' })).toBeInTheDocument()
    expect(where()).toBe('/login?next=%2Fconversations%2F12')

    fireEvent.change(screen.getByLabelText('Email'), { target: { value: 'a@example.com' } })
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'pw-12345' } })
    fireEvent.click(screen.getByRole('button', { name: 'Login' }))

    expect(await screen.findByDisplayValue('Why is the sky blue?')).toBeInTheDocument()
    expect(where()).toBe('/conversations/12')
    expect(screen.getByText(RESTORED_WITH_KEY_NOTICE)).toBeInTheDocument()

    // The box is hidden until the conversation has loaded again.
    fireEvent.click(await screen.findByRole('button', { name: 'Ask' }))
    expect(await screen.findByText('The answer')).toBeInTheDocument()

    // The refused request and the retried one carry the same key and the same question.
    const asked = calls.filter((call) => call.path === '/ask')
    expect(asked).toHaveLength(2)
    expect(asked[1].key).toBe(asked[0].key)
    expect(asked[1].body).toEqual(asked[0].body)
    expect(asked[1].token).toBe(second)
  })

  it('a different user who logs in after the expiry never gets the question back', async () => {
    const first = tokenFor('a@example.com', '1')
    const second = tokenFor('b@example.com', '2')
    setToken(first)
    let valid = [first]
    askServer({
      tokens: () => valid,
      answer: () => jsonResponse({ detail: 'Invalid or expired token' }, 401),
      loginTo: () => {
        valid = [second]
        return second
      },
    })
    renderApp('/conversations/12')

    fireEvent.change(await screen.findByLabelText('Your question'), {
      target: { value: 'Private question' },
    })
    valid = []
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
    expect(await screen.findByRole('heading', { name: 'Login to DocuMind' })).toBeInTheDocument()

    fireEvent.change(screen.getByLabelText('Email'), { target: { value: 'b@example.com' } })
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'pw-12345' } })
    fireEvent.click(screen.getByRole('button', { name: 'Login' }))

    expect(await screen.findByLabelText('Your question')).toHaveValue('')
    expect(screen.queryByText('Your unsent question was restored.')).not.toBeInTheDocument()
    expect(screen.queryByDisplayValue('Private question')).not.toBeInTheDocument()
    expect(sessionStorage.getItem(`${DRAFT_PREFIX}12`)).toBeNull()
  })

  it('a restored question survives a refresh, and a logout then removes it', async () => {
    const token = tokenFor('a@example.com')
    setToken(token)
    askServer({ tokens: () => [token], answer: () => jsonResponse({}), messagesOf: () => [] })
    saveDraft(12, 'a@example.com', {
      question: 'Kept across refreshes',
      key: 'stored-key',
      keyQuestion: 'Kept across refreshes',
      keyConversationId: 12,
    })

    const first = renderApp('/conversations/12')
    expect(await screen.findByDisplayValue('Kept across refreshes')).toBeInTheDocument()
    expect(sessionStorage.getItem(`${DRAFT_PREFIX}12`)).not.toBeNull()

    // A refresh: the whole app is mounted again.
    first.unmount()
    renderApp('/conversations/12')
    expect(await screen.findByDisplayValue('Kept across refreshes')).toBeInTheDocument()
    expect(readDraft(12, 'a@example.com').key).toBe('stored-key')

    act(() => logout())

    expect(sessionStorage.getItem(`${DRAFT_PREFIX}12`)).toBeNull()
  })

  it('an explicit logout removes a saved question', async () => {
    const token = tokenFor('a@example.com')
    setToken(token)
    askServer({ tokens: () => [token], answer: () => jsonResponse({}) })
    saveDraft(12, 'a@example.com', {
      question: 'Left over',
      key: null,
      keyQuestion: null,
      keyConversationId: null,
    })
    renderApp('/documents')

    fireEvent.click(await screen.findByRole('button', { name: 'Logout' }))

    expect(where()).toBe('/login')
    expect(sessionStorage.getItem(`${DRAFT_PREFIX}12`)).toBeNull()
  })
})
