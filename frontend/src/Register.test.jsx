import { act, fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { register } from './api'
import { ApiError } from './apiErrors'
import Register from './Register'

// Register talks to the server only through api.js, so api.js is replaced here (vi.mock is lifted
// above the imports by Vitest). The page's own behaviour is what is tested; how register() maps
// HTTP failures to messages is covered in api.test.js and apiErrors.test.js.
vi.mock('./api', () => ({ register: vi.fn() }))

// Stand-in routes for the pages Register links to or might wrongly navigate to.
function renderRegister() {
  render(
    <MemoryRouter initialEntries={['/register']}>
      <Routes>
        <Route path="/register" element={<Register />} />
        <Route path="/login" element={<p>LOGIN PAGE</p>} />
        <Route path="/documents" element={<p>DOCUMENTS PAGE</p>} />
      </Routes>
    </MemoryRouter>,
  )
}

async function fillIn(user) {
  await user.type(screen.getByLabelText('Email'), 'new@example.com')
  await user.type(screen.getByLabelText('Password'), 'pw-12345')
}

async function fillAndSubmit(user) {
  await fillIn(user)
  await user.click(screen.getByRole('button', { name: 'Register' }))
}

// A request that stays pending until the test finishes it.
function deferredRegister() {
  let resolve
  let reject
  register.mockReturnValue(
    new Promise((res, rej) => {
      resolve = res
      reject = rej
    }),
  )
  return { resolve, reject }
}

describe('Register page', () => {
  beforeEach(() => {
    vi.mocked(register).mockReset()
  })

  it('shows the heading, the labelled fields, the button and the login link', () => {
    renderRegister()

    expect(
      screen.getByRole('heading', { level: 1, name: 'Create your DocuMind account' }),
    ).toBeInTheDocument()
    expect(screen.getByLabelText('Email')).toHaveValue('')
    expect(screen.getByLabelText('Password')).toHaveValue('')
    expect(screen.getByRole('button', { name: 'Register' })).toBeEnabled()
    expect(screen.getByRole('link', { name: 'Login' })).toHaveAttribute('href', '/login')
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
  })

  it('has the right input types, required flags, autocomplete values and password minimum', () => {
    renderRegister()

    const email = screen.getByLabelText('Email')
    expect(email).toHaveAttribute('type', 'email')
    expect(email).toBeRequired()
    expect(email).toHaveAttribute('autocomplete', 'email')

    // The backend contract (UserCreate.password) is 8 to 72 characters.
    const password = screen.getByLabelText('Password')
    expect(password).toHaveAttribute('type', 'password')
    expect(password).toBeRequired()
    expect(password).toHaveAttribute('autocomplete', 'new-password')
    expect(password).toHaveAttribute('minlength', '8')
    expect(password).toHaveAccessibleDescription('At least 8 characters.')
  })

  it('creates the account: calls the API once, says so, clears the fields, and stays on the page', async () => {
    register.mockResolvedValue({ id: 1, email: 'new@example.com' })
    const user = userEvent.setup()
    renderRegister()

    await fillAndSubmit(user)

    expect(await screen.findByText('Account created successfully!')).toBeInTheDocument()
    expect(register).toHaveBeenCalledTimes(1)
    expect(register).toHaveBeenCalledWith('new@example.com', 'pw-12345')
    expect(screen.getByLabelText('Email')).toHaveValue('')
    expect(screen.getByLabelText('Password')).toHaveValue('')
    expect(screen.getByRole('button', { name: 'Register' })).toBeEnabled()

    // No session is created and nobody is sent anywhere.
    expect(screen.queryByText('LOGIN PAGE')).not.toBeInTheDocument()
    expect(screen.queryByText('DOCUMENTS PAGE')).not.toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Create your DocuMind account' })).toBeInTheDocument()
  })

  it.each([
    ['an existing email (400)', new ApiError('Email already registered', 400, { kind: 'unknown' })],
    [
      'a validation error (422)',
      new ApiError('value is not a valid email address', 422, { kind: 'validation' }),
    ],
    [
      'the rate limit (429)',
      new ApiError('Too many requests. Please wait a minute and try again.', 429, {
        kind: 'rate_limited',
      }),
    ],
    [
      'a network failure',
      new ApiError('Unable to connect to the server.', 0, { kind: 'network' }),
    ],
    ['a server error (500)', new ApiError('Internal server error', 500, { kind: 'server_error' })],
    ['a server error (503) with no text', new ApiError('Something went wrong.', 503, { kind: 'server_error' })],
  ])('shows the message and keeps the typed values after %s', async (_name, failure) => {
    register.mockRejectedValue(failure)
    const user = userEvent.setup()
    renderRegister()

    await fillAndSubmit(user)

    expect(await screen.findByRole('alert')).toHaveTextContent(failure.message)
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
    expect(screen.getByLabelText('Email')).toHaveValue('new@example.com')
    expect(screen.getByLabelText('Password')).toHaveValue('pw-12345')
    expect(screen.getByRole('button', { name: 'Register' })).toBeEnabled()
  })

  it('disables the button, says "Creating account..." and marks the form busy while pending', async () => {
    const request = deferredRegister()
    const user = userEvent.setup()
    renderRegister()

    await fillAndSubmit(user)

    const pendingButton = await screen.findByRole('button', { name: 'Creating account...' })
    expect(pendingButton).toBeDisabled()
    expect(pendingButton.closest('form')).toHaveAttribute('aria-busy', 'true')

    await act(async () => {
      request.resolve({ id: 1, email: 'new@example.com' })
    })

    const button = await screen.findByRole('button', { name: 'Register' })
    expect(button).toBeEnabled()
    expect(button.closest('form')).toHaveAttribute('aria-busy', 'false')
  })

  it('leaves the loading state after a failure', async () => {
    const request = deferredRegister()
    const user = userEvent.setup()
    renderRegister()

    await fillAndSubmit(user)
    expect(await screen.findByRole('button', { name: 'Creating account...' })).toBeDisabled()

    await act(async () => {
      request.reject(new ApiError('Email already registered', 400, { kind: 'unknown' }))
    })

    expect(await screen.findByRole('alert')).toHaveTextContent('Email already registered')
    const button = screen.getByRole('button', { name: 'Register' })
    expect(button).toBeEnabled()
    expect(button.closest('form')).toHaveAttribute('aria-busy', 'false')
  })

  it('sends only one request when submit fires twice before the first one finishes', async () => {
    const request = deferredRegister()
    const user = userEvent.setup()
    renderRegister()
    await fillIn(user)
    const form = screen.getByRole('button', { name: 'Register' }).closest('form')

    // Both events run in the same act(), so React has not re-rendered the disabled button between
    // them: only the synchronous guard in the handler can stop the second one.
    act(() => {
      fireEvent.submit(form)
      fireEvent.submit(form)
    })

    expect(register).toHaveBeenCalledTimes(1)

    await act(async () => {
      request.resolve({ id: 1, email: 'new@example.com' })
    })
    expect(await screen.findByText('Account created successfully!')).toBeInTheDocument()
    expect(register).toHaveBeenCalledTimes(1)
  })

  it('accepts a new submission once the previous one has finished', async () => {
    register.mockRejectedValueOnce(new ApiError('Email already registered', 400, { kind: 'unknown' }))
    register.mockResolvedValueOnce({ id: 1, email: 'new@example.com' })
    const user = userEvent.setup()
    renderRegister()

    await fillAndSubmit(user)
    expect(await screen.findByRole('alert')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Register' }))

    expect(await screen.findByText('Account created successfully!')).toBeInTheDocument()
    expect(register).toHaveBeenCalledTimes(2)
  })

  it('submits with the Enter key', async () => {
    register.mockResolvedValue({ id: 1, email: 'new@example.com' })
    const user = userEvent.setup()
    renderRegister()

    await user.type(screen.getByLabelText('Email'), 'new@example.com')
    await user.type(screen.getByLabelText('Password'), 'pw-12345{Enter}')

    expect(await screen.findByText('Account created successfully!')).toBeInTheDocument()
    expect(register).toHaveBeenCalledTimes(1)
    expect(register).toHaveBeenCalledWith('new@example.com', 'pw-12345')
  })

  it('does not send an empty form (browser validation)', async () => {
    const user = userEvent.setup()
    renderRegister()

    await user.click(screen.getByRole('button', { name: 'Register' }))

    expect(register).not.toHaveBeenCalled()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    // jsdom does not apply the minlength rule to typed values, so the 8-character minimum is
    // checked as an attribute in the input-attributes test above, not by submitting a short value.
  })

  it('clears the previous error as soon as a retry begins', async () => {
    register.mockRejectedValueOnce(new ApiError('Email already registered', 400, { kind: 'unknown' }))
    const user = userEvent.setup()
    renderRegister()

    await fillAndSubmit(user)
    expect(await screen.findByRole('alert')).toHaveTextContent('Email already registered')

    const retry = deferredRegister()
    await user.click(screen.getByRole('button', { name: 'Register' }))

    // The retry is still pending, and the old error is already gone.
    expect(await screen.findByRole('button', { name: 'Creating account...' })).toBeDisabled()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()

    await act(async () => {
      retry.resolve({ id: 1, email: 'new@example.com' })
    })
    expect(await screen.findByRole('status')).toHaveTextContent('Account created successfully!')
  })

  it('never shows the error and the success message together', async () => {
    register.mockResolvedValueOnce({ id: 1, email: 'new@example.com' })
    register.mockRejectedValueOnce(new ApiError('Email already registered', 400, { kind: 'unknown' }))
    register.mockResolvedValueOnce({ id: 2, email: 'other@example.com' })
    const user = userEvent.setup()
    renderRegister()

    // Success clears the fields, so the next submit needs them filled in again; a failure keeps
    // them, so the submit after a failure only needs the button.
    await fillAndSubmit(user)
    expect(await screen.findByRole('status')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()

    await fillAndSubmit(user)
    expect(await screen.findByRole('alert')).toBeInTheDocument()
    expect(screen.queryByRole('status')).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Register' }))
    expect(await screen.findByRole('status')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('announces errors with role "alert" and success with role "status"', async () => {
    register.mockRejectedValueOnce(new ApiError('Email already registered', 400, { kind: 'unknown' }))
    register.mockResolvedValueOnce({ id: 1, email: 'new@example.com' })
    const user = userEvent.setup()
    renderRegister()

    await fillAndSubmit(user)
    expect(await screen.findByRole('alert')).toHaveTextContent('Email already registered')

    await user.click(screen.getByRole('button', { name: 'Register' }))
    expect(await screen.findByRole('status')).toHaveTextContent('Account created successfully!')
  })

  it('goes to the login page from the login link', async () => {
    const user = userEvent.setup()
    renderRegister()

    await user.click(screen.getByRole('link', { name: 'Login' }))

    expect(await screen.findByText('LOGIN PAGE')).toBeInTheDocument()
    expect(register).not.toHaveBeenCalled()
  })
})
