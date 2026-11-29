// The whole app (routes, guard, header, session bridge, real pages and the real api.js) inside a
// MemoryRouter, with only fetch replaced. These tests use the shared session instance the
// components import, so each test starts from a known session and puts it back afterwards.
import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, useLocation } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { API_BASE_URL } from './api'
import AppRoutes from './AppRoutes'
import { endSession, logout, setSessionExpiredHandler, setToken } from './session'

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
        auth: init.headers?.Authorization ?? null,
      }
      calls.push(call)
      return answer(call)
    }),
  )

  return calls
}

const doc = (id, filename) => ({
  id,
  filename,
  description: '',
  processing_status: null,
})

// A request for the document list, whichever page it asks for.
const isListRequest = (call) => call.method === 'GET' && call.path.split('?')[0] === '/documents'

// The page of the list that a request asks for. The defaults are the server's own.
function pageOf(documents, path) {
  const query = new URLSearchParams(path.split('?')[1])
  const skip = Number(query.get('skip') ?? 0)
  const limit = Number(query.get('limit') ?? 10)

  return documents.slice(skip, skip + limit)
}

// Lists the documents of whoever's token is sent.
function documentsFor(byToken) {
  return (call) => {
    if (isListRequest(call)) {
      const documents = byToken[call.auth?.replace('Bearer ', '')]
      return documents
        ? jsonResponse(pageOf(documents, call.path))
        : jsonResponse({ detail: 'Invalid token' }, 401)
    }

    return jsonResponse({ detail: 'Not found' }, 404)
  }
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
const listRequests = (calls) => calls.filter(isListRequest)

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

// Waits until the page has asked for its documents and the answer has been handled.
async function pageLoaded(calls, count = 1) {
  await waitFor(() => expect(listRequests(calls)).toHaveLength(count))
  await act(async () => {})
}

afterEach(() => {
  // The test file's own afterEach runs before the setup file's cleanup, so unmount first.
  cleanup()
  setSessionExpiredHandler(null)
  logout()
})

describe('routes and the guard', () => {
  it('sends a visitor without a session from /documents to the login page, remembering the page', async () => {
    routedFetch(documentsFor({}))

    renderApp('/documents')

    expect(await screen.findByRole('heading', { name: 'Login to DocuMind' })).toBeInTheDocument()
    expect(where()).toBe('/login?next=%2Fdocuments')
  })

  it('shows the documents page to a visitor with a session, sending the bearer token', async () => {
    setToken('tok-A')
    const calls = routedFetch(documentsFor({ 'tok-A': [doc(1, 'a-report.txt')] }))

    renderApp('/documents')

    expect(await screen.findByRole('heading', { name: 'My Documents' })).toBeInTheDocument()
    expect(await screen.findByText('a-report.txt')).toBeInTheDocument()
    expect(listRequests(calls)[0].auth).toBe('Bearer tok-A')
  })

  it('"/" goes to the documents page for a visitor with a session', async () => {
    setToken('tok-A')
    routedFetch(documentsFor({ 'tok-A': [] }))

    renderApp('/')

    expect(await screen.findByRole('heading', { name: 'My Documents' })).toBeInTheDocument()
    expect(where()).toBe('/documents')
  })

  it('"/" goes on to the login page for a visitor without one', async () => {
    routedFetch(documentsFor({}))

    renderApp('/')

    expect(await screen.findByRole('heading', { name: 'Login to DocuMind' })).toBeInTheDocument()
    expect(where()).toBe('/login?next=%2Fdocuments')
  })

  it('shows an unknown page to everyone, without redirecting', async () => {
    routedFetch(documentsFor({}))

    renderApp('/no/such/page')

    expect(await screen.findByRole('heading', { name: 'Page not found' })).toBeInTheDocument()
    expect(where()).toBe('/no/such/page')
  })

  it('shows the register page without a session', async () => {
    routedFetch(documentsFor({}))

    renderApp('/register')

    expect(
      await screen.findByRole('heading', { name: 'Create your DocuMind account' }),
    ).toBeInTheDocument()
    expect(where()).toBe('/register')
  })
})

describe('the header and logout', () => {
  it('shows only the name of the app without a session', async () => {
    routedFetch(documentsFor({}))

    renderApp('/login')

    expect(screen.getByText('DocuMind')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Logout' })).not.toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'Documents' })).not.toBeInTheDocument()
  })

  it('shows the Documents link and the Logout button with a session', async () => {
    setToken('tok-A')
    const calls = routedFetch(documentsFor({ 'tok-A': [] }))

    renderApp('/documents')
    await pageLoaded(calls)

    expect(screen.getByRole('link', { name: 'Documents' })).toHaveAttribute('href', '/documents')
    expect(screen.getByRole('button', { name: 'Logout' })).toBeInTheDocument()
  })

  it('Logout clears the session, goes to the login page and hides the Logout button', async () => {
    setToken('tok-A')
    const calls = routedFetch(documentsFor({ 'tok-A': [] }))
    const user = userEvent.setup()
    renderApp('/documents')
    await pageLoaded(calls)

    await user.click(screen.getByRole('button', { name: 'Logout' }))

    expect(await screen.findByRole('heading', { name: 'Login to DocuMind' })).toBeInTheDocument()
    expect(where()).toBe('/login') // a deliberate logout does not remember the page
    expect(localStorage.getItem('access_token')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Logout' })).not.toBeInTheDocument()
  })

  it('Logout makes no network request (it must never reach DELETE /auth/me)', async () => {
    setToken('tok-A')
    const calls = routedFetch(documentsFor({ 'tok-A': [] }))
    const user = userEvent.setup()
    renderApp('/documents')
    await pageLoaded(calls)
    const requestsBefore = calls.length

    await user.click(screen.getByRole('button', { name: 'Logout' }))
    await screen.findByRole('heading', { name: 'Login to DocuMind' })

    expect(calls).toHaveLength(requestsBefore)
    expect(calls.some((call) => call.method === 'DELETE' || call.path.startsWith('/auth'))).toBe(false)
  })
})

describe('the session ending while the app is open', () => {
  it('a 401 from the server sends the user to the login page and clears the token', async () => {
    setToken('tok-stale')
    routedFetch(documentsFor({})) // every token is refused

    renderApp('/documents')

    expect(await screen.findByRole('heading', { name: 'Login to DocuMind' })).toBeInTheDocument()
    expect(where()).toBe('/login?next=%2Fdocuments')
    expect(localStorage.getItem('access_token')).toBeNull()
  })

  it('a logout in another tab sends the user to the login page', async () => {
    setToken('tok-A')
    const calls = routedFetch(documentsFor({ 'tok-A': [] }))
    renderApp('/documents')
    await pageLoaded(calls)

    remoteChange(null)

    expect(await screen.findByRole('heading', { name: 'Login to DocuMind' })).toBeInTheDocument()
    expect(where()).toBe('/login') // a deliberate logout does not remember the page
  })

  it('another tab signing in as someone else shows the new user\'s page, using the new token', async () => {
    setToken('tok-A')
    const calls = routedFetch(
      documentsFor({ 'tok-A': [doc(1, 'a-only.txt')], 'tok-B': [doc(2, 'b-only.txt')] }),
    )
    renderApp('/documents')
    await pageLoaded(calls)

    remoteChange('tok-B')

    expect(await screen.findByText('b-only.txt')).toBeInTheDocument()
    expect(where()).toBe('/documents')
    expect(localStorage.getItem('access_token')).toBe('tok-B')
  })

  it('logging in after an expiry returns to the page the user was on', async () => {
    const calls = routedFetch((call) => {
      if (call.path === '/auth/login') {
        return jsonResponse({ access_token: 'tok-N', token_type: 'bearer' })
      }
      return documentsFor({ 'tok-N': [doc(7, 'welcome-back.txt')] })(call)
    })
    const user = userEvent.setup()
    renderApp('/documents')
    await screen.findByRole('heading', { name: 'Login to DocuMind' })

    await user.type(screen.getByLabelText('Email'), 'user@example.com')
    await user.type(screen.getByLabelText('Password'), 'pw-12345')
    await user.click(screen.getByRole('button', { name: 'Login' }))

    expect(await screen.findByText('welcome-back.txt')).toBeInTheDocument()
    expect(where()).toBe('/documents')
    expect(listRequests(calls).at(-1).auth).toBe('Bearer tok-N')
  })

  it('a wrong password on the login page is an ordinary error: no redirect, no session change', async () => {
    routedFetch((call) =>
      call.path === '/auth/login'
        ? jsonResponse({ detail: 'Incorrect email or password' }, 401)
        : jsonResponse({}, 404),
    )
    const user = userEvent.setup()
    renderApp('/login')

    await user.type(screen.getByLabelText('Email'), 'user@example.com')
    await user.type(screen.getByLabelText('Password'), 'wrong')
    await user.click(screen.getByRole('button', { name: 'Login' }))

    expect(await screen.findByText('Incorrect email or password')).toBeInTheDocument()
    expect(where()).toBe('/login')
  })
})

describe('the login URL after the session ends: `next` only when the user did not choose to leave', () => {
  it('a first visit to a protected page without a session keeps `next`', async () => {
    routedFetch(documentsFor({}))

    renderApp('/documents?x=1')

    expect(await screen.findByRole('heading', { name: 'Login to DocuMind' })).toBeInTheDocument()
    expect(where()).toBe('/login?next=%2Fdocuments%3Fx%3D1')
  })

  it('an expired session keeps `next`', async () => {
    setToken('tok-A')
    const calls = routedFetch(documentsFor({ 'tok-A': [] }))
    renderApp('/documents?x=1')
    await pageLoaded(calls)

    act(() => {
      endSession('expired')
    })

    expect(await screen.findByRole('heading', { name: 'Login to DocuMind' })).toBeInTheDocument()
    expect(where()).toBe('/login?next=%2Fdocuments%3Fx%3D1')
  })

  it('an explicit logout in this tab goes to plain /login', async () => {
    setToken('tok-A')
    const calls = routedFetch(documentsFor({ 'tok-A': [] }))
    renderApp('/documents?x=1')
    await pageLoaded(calls)

    act(() => {
      logout()
    })

    expect(await screen.findByRole('heading', { name: 'Login to DocuMind' })).toBeInTheDocument()
    expect(where()).toBe('/login')
  })

  it('a logout in another tab goes to plain /login', async () => {
    setToken('tok-A')
    const calls = routedFetch(documentsFor({ 'tok-A': [] }))
    renderApp('/documents?x=1')
    await pageLoaded(calls)

    remoteChange(null)

    expect(await screen.findByRole('heading', { name: 'Login to DocuMind' })).toBeInTheDocument()
    expect(where()).toBe('/login')
  })
})

describe('switching user in another tab', () => {
  it('removes the old user\'s data at once and never asks with the old token again', async () => {
    setToken('tok-A')
    const calls = routedFetch(
      documentsFor({ 'tok-A': [doc(1, 'a-secret.txt')], 'tok-B': [doc(2, 'b-notes.txt')] }),
    )
    renderApp('/documents')
    expect(await screen.findByText('a-secret.txt')).toBeInTheDocument()
    const requestsWithOldToken = calls.filter((call) => call.auth === 'Bearer tok-A').length

    remoteChange('tok-B')

    // Right after the switch, before anything new has been fetched.
    expect(screen.queryByText('a-secret.txt')).not.toBeInTheDocument()
    expect(await screen.findByText('b-notes.txt')).toBeInTheDocument()
    expect(calls.filter((call) => call.auth === 'Bearer tok-A')).toHaveLength(requestsWithOldToken)
  })

  it('never shows an answer to the old user\'s request that arrives after the switch', async () => {
    setToken('tok-A')
    let answerOldRequest
    const oldAnswer = new Promise((resolve) => {
      answerOldRequest = resolve
    })
    const calls = routedFetch((call) =>
      call.auth === 'Bearer tok-A'
        ? oldAnswer
        : documentsFor({ 'tok-B': [doc(2, 'b-notes.txt')] })(call),
    )
    renderApp('/documents')
    await waitFor(() => expect(calls).toHaveLength(1))

    remoteChange('tok-B')
    expect(await screen.findByText('b-notes.txt')).toBeInTheDocument()
    await act(async () => {
      answerOldRequest(jsonResponse([doc(1, 'a-secret.txt')]))
    })

    expect(screen.queryByText('a-secret.txt')).not.toBeInTheDocument()
    expect(screen.getByText('b-notes.txt')).toBeInTheDocument()
  })
})

describe('the protected page is remounted exactly when the identity changes', () => {
  // The list request is the mount counter: the page asks for its documents once per mount.

  it('a new valid token in this tab starts the page afresh (typed text is gone, new token used)', async () => {
    setToken('tok-A')
    const calls = routedFetch(documentsFor({ 'tok-A': [], 'tok-B': [] }))
    const user = userEvent.setup()
    renderApp('/documents')
    await pageLoaded(calls)
    await user.type(screen.getByLabelText('Description'), 'half-typed')
    expect(screen.getByLabelText('Description')).toHaveValue('half-typed')

    act(() => {
      setToken('tok-B')
    })
    await pageLoaded(calls, 2)

    expect(screen.getByLabelText('Description')).toHaveValue('')
    expect(listRequests(calls)[1].auth).toBe('Bearer tok-B')
  })

  it('a replacement from another tab starts the page afresh and only the new token is used', async () => {
    setToken('tok-A')
    const calls = routedFetch(documentsFor({ 'tok-A': [], 'tok-B': [] }))
    const user = userEvent.setup()
    renderApp('/documents')
    await pageLoaded(calls)
    await user.type(screen.getByLabelText('Description'), 'half-typed')

    remoteChange('tok-B')
    await waitFor(() => expect(listRequests(calls).length).toBeGreaterThanOrEqual(2))
    await act(async () => {})

    expect(screen.getByLabelText('Description')).toHaveValue('')
    // The page may be mounted more than once while the redirect to "/" settles (a known
    // inefficiency, accepted in the F1.3 review), so the count is not pinned; what matters is whose token is used.
    const afterSwitch = listRequests(calls).slice(1)
    expect(afterSwitch.length).toBeGreaterThanOrEqual(1)
    expect(afterSwitch.every((call) => call.auth === 'Bearer tok-B')).toBe(true)
  })

  it('an event about another key keeps the page as it is', async () => {
    setToken('tok-A')
    const calls = routedFetch(documentsFor({ 'tok-A': [] }))
    const user = userEvent.setup()
    renderApp('/documents')
    await pageLoaded(calls)
    await user.type(screen.getByLabelText('Description'), 'half-typed')

    act(() => {
      window.dispatchEvent(
        new StorageEvent('storage', {
          key: 'theme',
          oldValue: null,
          newValue: 'dark',
          storageArea: localStorage,
        }),
      )
    })

    expect(screen.getByLabelText('Description')).toHaveValue('half-typed')
    expect(listRequests(calls)).toHaveLength(1)
  })

  it('following the Documents link to the page the user is on keeps the page as it is', async () => {
    setToken('tok-A')
    const calls = routedFetch(documentsFor({ 'tok-A': [] }))
    const user = userEvent.setup()
    renderApp('/documents')
    await pageLoaded(calls)
    await user.type(screen.getByLabelText('Description'), 'half-typed')

    await user.click(screen.getByRole('link', { name: 'Documents' }))

    expect(screen.getByLabelText('Description')).toHaveValue('half-typed')
    expect(listRequests(calls)).toHaveLength(1)
  })

  it('an invalid token and an event that changes nothing keep the page as it is', async () => {
    setToken('tok-A')
    const calls = routedFetch(documentsFor({ 'tok-A': [] }))
    const user = userEvent.setup()
    renderApp('/documents')
    await pageLoaded(calls)
    await user.type(screen.getByLabelText('Description'), 'half-typed')

    act(() => {
      setToken('has space') // refused: not a token, so not a new identity
      window.dispatchEvent(
        new StorageEvent('storage', {
          key: 'access_token',
          oldValue: 'tok-A',
          newValue: 'tok-A',
          storageArea: localStorage,
        }),
      )
    })

    expect(screen.getByLabelText('Description')).toHaveValue('half-typed')
    expect(listRequests(calls)).toHaveLength(1)
    expect(localStorage.getItem('access_token')).toBe('tok-A')
  })
})
