// A result that has arrived while its page cannot show it yet: it is held, handed over once when
// the page is ready, and an expiring session does not bring a finished request identifier back.
import { act, cleanup, render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { askQuestion, getConversation, listMessages } from './api'
import { ApiError } from './apiErrors'
import AskForm from './AskForm'
import { readDraft, saveDraft } from './askDraft'
import ConversationDetail from './ConversationDetail'
import { clearPendingAsks, readPendingAsk, startPendingAsk } from './pendingAsks'
import { endSession, logout, setSessionExpiredHandler, setToken } from './session'

vi.mock('./api', () => ({
  askQuestion: vi.fn(),
  getConversation: vi.fn(),
  listMessages: vi.fn(),
  getCitationSpan: vi.fn(),
}))

const OWNER = 'a@example.com'
const AT = '2026-01-01T12:00:00Z'

function tokenFor(email) {
  const base64url = (text) => btoa(text).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
  return `${base64url('{"alg":"HS256"}')}.${base64url(JSON.stringify({ sub: email }))}.sig`
}

const message = (seq, content = `message ${seq}`) => ({
  id: seq,
  seq,
  role: seq % 2 === 1 ? 'user' : 'assistant',
  content,
  created_at: AT,
  citations: [],
})
const ANSWERED = {
  status: 'answered',
  replayed: false,
  conversation_id: 12,
  user_message: message(2001, 'Q'),
  assistant_message: message(2002, 'A'),
}
const error = (status, detail, kind) => new ApiError(detail, status, { kind, detail })
const settle = () => act(async () => {})

let request

beforeEach(() => {
  setSessionExpiredHandler(vi.fn())
  setToken(tokenFor(OWNER))
  clearPendingAsks()
  vi.mocked(askQuestion).mockReset()
  vi.mocked(askQuestion).mockImplementation(
    () =>
      new Promise((resolve, reject) => {
        request = { resolve, reject }
      }),
  )
})

afterEach(() => {
  cleanup()
  clearPendingAsks()
  setSessionExpiredHandler(null)
  logout()
})

function track() {
  saveDraft(12, OWNER, { question: 'Q', key: 'key-1', keyQuestion: 'Q', keyConversationId: 12 })
  startPendingAsk({
    scope: 12,
    owner: OWNER,
    binding: { key: 'key-1', question: 'Q', conversationId: 12 },
    text: 'Q',
    question: 'Q',
    afterSeq: 0,
    serverErrorCount: 0,
  })
}

describe('a form that is not ready', () => {
  it('holds the result, and hands it over once when it becomes ready', async () => {
    const onAnswered = vi.fn()
    const form = (ready) => <AskForm conversationId={12} onAnswered={onAnswered} ready={ready} />
    track()
    const view = render(form(false))

    await act(async () => request.resolve(ANSWERED))

    expect(onAnswered).not.toHaveBeenCalled()
    expect(readPendingAsk(12, OWNER)).not.toBeNull()
    expect(screen.getByRole('button', { name: 'Asking...' })).toBeDisabled()

    view.rerender(form(true))
    view.rerender(form(false))
    view.rerender(form(true))
    await settle()

    expect(onAnswered).toHaveBeenCalledTimes(1)
    expect(readPendingAsk(12, OWNER)).toBeNull()
    expect(screen.getByLabelText('Your question')).toHaveValue('')
  })

  it.each([
    ['an answer', () => request.resolve(ANSWERED), null],
    [
      'a recorded failure',
      () => request.reject(error(502, 'The answer service could not provide an answer', 'server_error')),
      { question: 'Q', key: null },
    ],
    [
      '"no answer"',
      () => request.resolve({ status: 'no_answer', conversation_id: 12 }),
      { question: 'Q', key: null },
    ],
    [
      'a network failure',
      () => request.reject(error(0, 'Unable to connect', 'network')),
      { question: 'Q', key: 'key-1', newAttemptOffer: false },
    ],
    [
      'a generic 500',
      () => request.reject(error(500, 'Internal server error', 'server_error')),
      { question: 'Q', key: 'key-1', newAttemptOffer: true },
    ],
  ])('then an expiry after %s saves no finished request identifier', async (_, finish, saved) => {
    track()
    render(<AskForm conversationId={12} ready={false} />)
    await act(async () => finish())

    act(() => endSession('expired'))

    if (saved === null) {
      expect(readDraft(12, OWNER)).toBeNull()
    } else {
      expect(readDraft(12, OWNER)).toMatchObject(saved)
    }
  })
})

describe('an answer held for a conversation too long to show to its end', () => {
  it('is taken once and reloads the history once, without repeating', async () => {
    const all = Array.from({ length: 1200 }, (_, index) => message(index + 1))
    vi.mocked(getConversation).mockResolvedValue({ id: 12, created_at: AT, updated_at: AT })
    vi.mocked(listMessages).mockReset()
    vi.mocked(listMessages).mockImplementation(async (id, skip, limit) => all.slice(skip, skip + limit))
    track()
    await act(async () => request.resolve(ANSWERED))

    render(
      <MemoryRouter initialEntries={['/conversations/12']}>
        <Routes>
          <Route path="/conversations/:conversationId" element={<ConversationDetail />} />
        </Routes>
      </MemoryRouter>,
    )
    for (let turn = 0; turn < 5; turn += 1) {
      await settle()
    }

    expect(readPendingAsk(12, OWNER)).toBeNull()
    expect(listMessages).toHaveBeenCalledTimes(20) // the first load and one reload, 10 pages each
    expect(screen.getByText(/Newer messages are not loaded yet/)).toBeInTheDocument()
    expect(screen.getByLabelText('Your question')).toHaveValue('')
    expect(screen.getByRole('button', { name: 'Ask' })).toBeInTheDocument()
    expect(document.querySelector('[data-pending-question]')).toBeNull()
  })
})
