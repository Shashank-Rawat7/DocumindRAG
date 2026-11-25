// The new-conversation page: asking the first question, going to the conversation that the answer
// created, and staying put (with the question kept) for everything else.
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { askQuestion } from './api'
import { ApiError } from './apiErrors'
import { DRAFT_PREFIX } from './askDraft'
import NewConversation from './NewConversation'
import { endSession, logout, setSessionExpiredHandler, setToken } from './session'

vi.mock('./api', () => ({ askQuestion: vi.fn() }))

// The real navigation is covered with the whole app (Conversations.routes.test.jsx); here the page
// only has to ask for it correctly, and to cope with it not happening.
const navigate = vi.fn()

vi.mock('react-router-dom', async (importOriginal) => ({
  ...(await importOriginal()),
  useNavigate: () => navigate,
}))

const AT = '2026-01-01T12:00:00Z'

function tokenFor(email) {
  const base64url = (text) => btoa(text).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
  return `${base64url('{"alg":"HS256"}')}.${base64url(JSON.stringify({ sub: email }))}.sig`
}

const ANSWERED = {
  status: 'answered',
  replayed: false,
  conversation_id: 31,
  user_message: { id: 1, seq: 1, role: 'user', content: 'Q', created_at: AT, citations: [] },
  assistant_message: { id: 2, seq: 2, role: 'assistant', content: 'A', created_at: AT, citations: [] },
}

const settle = () => act(async () => {})
const box = () => screen.getByLabelText('Your question')

function renderPage() {
  return render(
    <MemoryRouter>
      <NewConversation />
    </MemoryRouter>,
  )
}

async function ask(text) {
  fireEvent.change(box(), { target: { value: text } })
  fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
  await settle()
}

beforeEach(() => {
  setSessionExpiredHandler(vi.fn())
  setToken(tokenFor('a@example.com'))
  navigate.mockReset()
  vi.mocked(askQuestion).mockReset()
  vi.mocked(askQuestion).mockResolvedValue(ANSWERED)
})

afterEach(() => {
  cleanup()
  setSessionExpiredHandler(null)
  logout()
})

describe('the new-conversation page', () => {
  it('has a heading, the question box and a way back', () => {
    renderPage()

    expect(screen.getByRole('heading', { name: 'New conversation' })).toBeInTheDocument()
    expect(box()).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Back to conversations' })).toHaveAttribute(
      'href',
      '/conversations',
    )
  })

  it('asks without a conversation id', async () => {
    renderPage()

    await ask('First question')

    expect(askQuestion).toHaveBeenCalledWith('First question', null, expect.any(String))
  })

  it('goes to the conversation the answer created, replacing this page in the history', async () => {
    renderPage()

    await ask('Q')

    expect(navigate).toHaveBeenCalledTimes(1)
    expect(navigate).toHaveBeenCalledWith('/conversations/31', { replace: true })
  })

  it('leaves a link to the conversation in case the navigation does not take place', async () => {
    renderPage()

    await ask('Q')

    expect(screen.getByRole('link', { name: 'Open conversation #31' })).toHaveAttribute(
      'href',
      '/conversations/31',
    )
  })

  it('stays on the page when nothing relevant was found, with the question kept and nothing created', async () => {
    vi.mocked(askQuestion).mockResolvedValue({
      status: 'no_answer',
      replayed: false,
      conversation_id: null,
      detail: 'No relevant information was found in your documents',
    })
    renderPage()

    await ask('Q')

    expect(navigate).not.toHaveBeenCalled()
    expect(box()).toHaveValue('Q')
    expect(screen.getByRole('status')).toHaveTextContent('No relevant information')
    expect(screen.queryByRole('link', { name: /Open conversation/ })).not.toBeInTheDocument()
  })

  it('stays on the page on a failure, keeps the question, and points to the conversations list', async () => {
    vi.mocked(askQuestion).mockRejectedValue(
      new ApiError('Unable to connect to the server.', 0, { kind: 'network' }),
    )
    renderPage()

    await ask('Q')

    expect(navigate).not.toHaveBeenCalled()
    expect(box()).toHaveValue('Q')
    expect(screen.getByRole('alert')).toHaveTextContent('Open your conversations list')
  })

  it('does not navigate on an answer without a usable conversation id', async () => {
    vi.mocked(askQuestion).mockResolvedValue({ ...ANSWERED, conversation_id: 0 })
    renderPage()

    await ask('Q')

    expect(navigate).not.toHaveBeenCalled()
    expect(screen.getByRole('alert')).toHaveTextContent(/did not expect/)
  })

  it('keeps an unsent question across a session expiry, for the same user', () => {
    renderPage()
    fireEvent.change(box(), { target: { value: 'Unsent question' } })

    act(() => endSession('expired'))
    cleanup()
    setToken(tokenFor('a@example.com'))
    renderPage()

    expect(box()).toHaveValue('Unsent question')
    // Restoring does not delete the entry: a refresh restores it again.
    expect(sessionStorage.getItem(`${DRAFT_PREFIX}new`)).not.toBeNull()
  })
})
