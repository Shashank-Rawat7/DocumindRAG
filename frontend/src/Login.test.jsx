import { act, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes, useNavigationType } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { login } from './api'
import { ApiError } from './apiErrors'
import Login from './Login'

// Login talks to the server only through api.js, so api.js is replaced here. vi.mock is lifted
// above the imports by Vitest, which is why the import of './api' above gets the replacement.
vi.mock('./api', () => ({ login: vi.fn() }))

// A MemoryRouter keeps the "URL" in memory, and the two extra routes stand in for the pages
// Login links or navigates to, so the test can see where the user ended up.
function renderLogin(initialEntry = '/login') {
  render(
    <MemoryRouter initialEntries={[initialEntry]}>
      <Routes>
        <Route path="/login" element={<Login />} />
        <Route path="/register" element={<p>REGISTER PAGE</p>} />
        <Route path="/documents" element={<p>DOCUMENTS PAGE</p>} />
        <Route path="/documents/:id" element={<p>DOCUMENT DETAIL PAGE</p>} />
      </Routes>
    </MemoryRouter>,
  )
}

async function fillAndSubmit(user) {
  await user.type(screen.getByLabelText('Email'), 'user@example.com')
  await user.type(screen.getByLabelText('Password'), 'pw-12345')
  await user.click(screen.getByRole('button', { name: 'Login' }))
}

describe('Login page', () => {
  beforeEach(() => {
    // Each test starts from a mock with no implementation and no recorded calls.
    vi.mocked(login).mockReset()
  })

  it('shows the form, and a successful login goes to the documents page', async () => {
    login.mockResolvedValue({ access_token: 'tok', token_type: 'bearer' })
    const user = userEvent.setup()
    renderLogin()

    expect(screen.getByRole('heading', { level: 1, name: 'Login to DocuMind' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Register' })).toHaveAttribute('href', '/register')

    await fillAndSubmit(user)

    expect(await screen.findByText('DOCUMENTS PAGE')).toBeInTheDocument()
    expect(login).toHaveBeenCalledTimes(1)
    expect(login).toHaveBeenCalledWith('user@example.com', 'pw-12345')
  })

  it('shows the error message and stays on the page when the login fails', async () => {
    login.mockRejectedValue(new Error('Incorrect email or password'))
    const user = userEvent.setup()
    renderLogin()

    await fillAndSubmit(user)

    expect(await screen.findByText('Incorrect email or password')).toBeInTheDocument()
    expect(screen.queryByText('DOCUMENTS PAGE')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Login' })).toBeEnabled()
  })

  it('disables the button and says "Logging in..." while the request is pending', async () => {
    let finishLogin
    login.mockReturnValue(
      new Promise((resolve) => {
        finishLogin = resolve
      }),
    )
    const user = userEvent.setup()
    renderLogin()

    await fillAndSubmit(user)

    const pendingButton = await screen.findByRole('button', { name: 'Logging in...' })
    expect(pendingButton).toBeDisabled()

    // Let the request finish so the test leaves nothing running behind it.
    finishLogin({ access_token: 'tok', token_type: 'bearer' })
    expect(await screen.findByText('DOCUMENTS PAGE')).toBeInTheDocument()
  })

  it('goes back to the page named by a safe "next" after a successful login', async () => {
    login.mockResolvedValue({ access_token: 'tok', token_type: 'bearer' })
    const user = userEvent.setup()
    renderLogin('/login?next=%2Fdocuments%2F5')

    await fillAndSubmit(user)

    expect(await screen.findByText('DOCUMENT DETAIL PAGE')).toBeInTheDocument()
  })

  it('ignores a "next" that points to another site and goes to the documents page', async () => {
    login.mockResolvedValue({ access_token: 'tok', token_type: 'bearer' })
    const user = userEvent.setup()
    renderLogin('/login?next=%2F%2Fevil.com')

    await fillAndSubmit(user)

    expect(await screen.findByText('DOCUMENTS PAGE')).toBeInTheDocument()
  })

  it('ignores a "next" that points back to the login page and goes to the documents page', async () => {
    login.mockResolvedValue({ access_token: 'tok', token_type: 'bearer' })
    const user = userEvent.setup()
    renderLogin('/login?next=%2Flogin')

    await fillAndSubmit(user)

    expect(await screen.findByText('DOCUMENTS PAGE')).toBeInTheDocument()
  })

  it('replaces the login page in the history instead of adding to it', async () => {
    login.mockResolvedValue({ access_token: 'tok', token_type: 'bearer' })
    const user = userEvent.setup()

    function NavigationTypeProbe() {
      return <p>NAVIGATION: {useNavigationType()}</p>
    }

    render(
      <MemoryRouter initialEntries={['/login']}>
        <Routes>
          <Route path="/login" element={<Login />} />
          <Route path="/documents" element={<NavigationTypeProbe />} />
        </Routes>
      </MemoryRouter>,
    )

    await fillAndSubmit(user)

    expect(await screen.findByText('NAVIGATION: REPLACE')).toBeInTheDocument()
  })

  it('ignores a replaced (aborted) login attempt: no error, and the button stays busy', async () => {
    // api.js rejects an attempt that a newer one replaced with kind "aborted". The newer attempt
    // decides what the page shows and owns the busy state, so this one must change nothing.
    login.mockRejectedValue(new ApiError('Request cancelled.', 0, { kind: 'aborted' }))
    const user = userEvent.setup()
    renderLogin()

    await fillAndSubmit(user)
    await act(async () => {}) // let the rejection be handled

    expect(login).toHaveBeenCalledTimes(1)
    expect(screen.queryByText('Request cancelled.')).not.toBeInTheDocument()
    expect(screen.queryByText('DOCUMENTS PAGE')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Logging in...' })).toBeDisabled()
  })
})
