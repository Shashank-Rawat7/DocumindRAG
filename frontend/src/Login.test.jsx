import { act, cleanup, render, screen } from '@testing-library/react'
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

  it('says the account was created when the registration page sent the user here', () => {
    renderLogin({ pathname: '/login', state: { registered: true } })

    expect(screen.getByRole('status')).toHaveTextContent('Account created. Please log in.')
    expect(login).not.toHaveBeenCalled()
  })

  it('shows no such notice otherwise, and drops it when a login fails', async () => {
    renderLogin()
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
    cleanup()

    login.mockRejectedValue(new ApiError('Incorrect email or password', 401, { kind: 'unauthorized' }))
    const user = userEvent.setup()
    renderLogin({ pathname: '/login', state: { registered: true } })

    await fillAndSubmit(user)

    expect(await screen.findByRole('alert')).toHaveTextContent('Incorrect email or password')
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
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

// FI-3.2: required fields, clearing the old error, autocomplete and the error's role. Tests marked
// "guard" describe behaviour that already holds and must keep holding.
describe('Login page: form behaviour', () => {
  beforeEach(() => {
    vi.mocked(login).mockReset()
  })

  const email = () => screen.getByLabelText('Email')
  const password = () => screen.getByLabelText('Password')
  const submitButton = () => screen.getByRole('button', { name: 'Login' })

  it.each([
    ['both fields are empty', '', ''],
    ['the email is empty', '', 'pw-12345'],
    ['the password is empty', 'user@example.com', ''],
  ])('L1: sends no request when %s', async (_, emailText, passwordText) => {
    login.mockReturnValue(new Promise(() => {}))
    const user = userEvent.setup()
    renderLogin()
    if (emailText) await user.type(email(), emailText)
    if (passwordText) await user.type(password(), passwordText)

    await user.click(submitButton())

    expect(login).not.toHaveBeenCalled()
    expect(submitButton()).toBeEnabled()
  })

  it('L1: pressing Enter with an empty password sends no request', async () => {
    login.mockReturnValue(new Promise(() => {}))
    const user = userEvent.setup()
    renderLogin()

    await user.type(email(), 'user@example.com{Enter}')

    expect(login).not.toHaveBeenCalled()
  })

  it('guard: pressing Enter with both fields filled sends one request', async () => {
    login.mockReturnValue(new Promise(() => {}))
    const user = userEvent.setup()
    renderLogin()

    await user.type(email(), 'user@example.com')
    await user.type(password(), 'pw-12345{Enter}')

    expect(login).toHaveBeenCalledTimes(1)
  })

  it('L2: submitting again removes the old error before the answer arrives', async () => {
    login
      .mockRejectedValueOnce(new Error('Incorrect email or password'))
      .mockReturnValue(new Promise(() => {}))
    const user = userEvent.setup()
    renderLogin()
    await fillAndSubmit(user)
    expect(await screen.findByText('Incorrect email or password')).toBeInTheDocument()

    await user.click(submitButton())

    expect(login).toHaveBeenCalledTimes(2)
    expect(screen.getByRole('button', { name: 'Logging in...' })).toBeDisabled()
    expect(screen.queryByText('Incorrect email or password')).not.toBeInTheDocument()
  })

  it('L2: a failed login is announced as an alert', async () => {
    login.mockRejectedValue(new Error('Incorrect email or password'))
    const user = userEvent.setup()
    renderLogin()

    await fillAndSubmit(user)

    expect(await screen.findByRole('alert')).toHaveTextContent('Incorrect email or password')
  })

  it('guard: there is no alert before anything has failed', () => {
    renderLogin()

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('autocomplete: the email field is marked as the email address', () => {
    renderLogin()

    expect(email()).toHaveAttribute('autocomplete', 'email')
  })

  it('autocomplete: the password field asks for the current password', () => {
    renderLogin()

    expect(password()).toHaveAttribute('autocomplete', 'current-password')
  })
})
