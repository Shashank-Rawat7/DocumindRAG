// The real Login page with the real api.js and session.js. Only fetch is replaced, so these tests
// check that the pieces work together: what the page shows for a given server answer, and that a
// public request (login) never touches the session.
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'

import Login from './Login'
import { onSessionEnd, setSessionExpiredHandler } from './session'

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function LocationProbe() {
  const location = useLocation()

  return <p>{`LOCATION: ${location.pathname}${location.search}`}</p>
}

function renderLogin(initialEntry = '/login') {
  render(
    <MemoryRouter initialEntries={[initialEntry]}>
      <Routes>
        <Route path="/login" element={<Login />} />
        <Route path="/documents" element={<LocationProbe />} />
      </Routes>
    </MemoryRouter>,
  )
}

async function fillAndSubmit(user) {
  await user.type(screen.getByLabelText('Email'), 'user@example.com')
  await user.type(screen.getByLabelText('Password'), 'pw-12345')
  await user.click(screen.getByRole('button', { name: 'Login' }))
}

// Watches the session for the length of one test and puts everything back afterwards, because
// session.js is shared by every test in this file.
const cleanups = []

function watchSession() {
  const handler = vi.fn()
  const listener = vi.fn()
  setSessionExpiredHandler(handler)
  cleanups.push(onSessionEnd(listener), () => setSessionExpiredHandler(null))
  return { handler, listener }
}

afterEach(() => {
  while (cleanups.length > 0) {
    cleanups.pop()()
  }
})

describe('Login page with the real API layer', () => {
  it('shows the normal error for a failed login (401) and never ends or expires a session', async () => {
    const { handler, listener } = watchSession()
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(jsonResponse({ detail: 'Incorrect email or password' }, 401)),
    )
    const user = userEvent.setup()
    renderLogin()

    await fillAndSubmit(user)

    expect(await screen.findByText('Incorrect email or password')).toBeInTheDocument()
    expect(screen.getByRole('heading', { level: 1, name: 'Login to DocuMind' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Login' })).toBeEnabled()
    expect(localStorage.getItem('access_token')).toBeNull()
    expect(handler).not.toHaveBeenCalled()
    expect(listener).not.toHaveBeenCalled()
  })

  it('stores the token and follows a safe "next" after a successful login', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(jsonResponse({ access_token: 'tok-int', token_type: 'bearer' })),
    )
    const user = userEvent.setup()
    renderLogin('/login?next=%2Fdocuments%3Fpage%3D2')

    await fillAndSubmit(user)

    expect(await screen.findByText('LOCATION: /documents?page=2')).toBeInTheDocument()
    expect(localStorage.getItem('access_token')).toBe('tok-int')
  })

  it('shows the friendly rate-limit message for a 429 and leaves the session alone', async () => {
    const { handler, listener } = watchSession()
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValue(jsonResponse({ error: 'Rate limit exceeded: 5 per 1 minute' }, 429)),
    )
    const user = userEvent.setup()
    renderLogin()

    await fillAndSubmit(user)

    expect(
      await screen.findByText('Too many requests. Please wait a minute and try again.'),
    ).toBeInTheDocument()
    expect(handler).not.toHaveBeenCalled()
    expect(listener).not.toHaveBeenCalled()
    expect(localStorage.getItem('access_token')).toBeNull()
  })
})
