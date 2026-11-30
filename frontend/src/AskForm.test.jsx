// The question box: validation, one request at a time, which idempotency key is sent when, what
// each kind of failure shows, and what happens to an unsent question when the session ends. The
// form talks to the server only through api.js (replaced here); the session is the real one.
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Component, StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { askQuestion } from './api'
import { ApiError } from './apiErrors'
import AskForm from './AskForm'
import { DRAFT_PREFIX, readDraft, saveDraft } from './askDraft'
import {
  DIFFERENT_QUESTION_WARNING,
  NO_ANSWER_FALLBACK,
  NO_KEY_MESSAGE,
  PERSIST_FAILED_MESSAGE,
  RESTORED_NOTICE,
  RESTORED_WITH_KEY_NOTICE,
  describeFailure,
  newAttemptWarning,
} from './conversationData'
import { clearPendingAsks } from './pendingAsks'
import { endSession, logout, setSessionExpiredHandler, setToken } from './session'

vi.mock('./api', () => ({ askQuestion: vi.fn() }))

const AT = '2026-01-01T12:00:00Z'

// An unsigned access token with the given email as its subject (the form only reads the label).
function tokenFor(email) {
  const base64url = (text) => btoa(text).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
  return `${base64url('{"alg":"HS256"}')}.${base64url(JSON.stringify({ sub: email }))}.sig`
}

const ANSWERED = {
  status: 'answered',
  replayed: false,
  conversation_id: 12,
  user_message: { id: 3, seq: 3, role: 'user', content: 'Q', created_at: AT, citations: [] },
  assistant_message: { id: 4, seq: 4, role: 'assistant', content: 'A', created_at: AT, citations: [] },
}

const NO_ANSWER = {
  status: 'no_answer',
  replayed: false,
  conversation_id: 12,
  detail: 'No relevant information was found in your documents',
}

const failure = (status, detail, kind) => new ApiError(detail ?? 'Something went wrong.', status, { kind, detail })
const networkError = () => failure(0, null, 'network')
const abortedError = () => new ApiError('Request cancelled.', 0, { kind: 'aborted' })
const generic500 = () => failure(500, 'Internal server error', 'server_error')
const inProgress = () =>
  failure(409, 'A request with this Idempotency-Key is still in progress', 'request_in_progress')

function deferred() {
  let resolve
  let reject
  const promise = new Promise((promiseResolve, promiseReject) => {
    resolve = promiseResolve
    reject = promiseReject
  })
  return { promise, resolve, reject }
}

const settle = () => act(async () => {})

function renderForm(props = {}, { strict = false } = {}) {
  const onAnswered = vi.fn()
  const onNotFound = vi.fn()
  const tree = (
    <AskForm conversationId={12} onAnswered={onAnswered} onNotFound={onNotFound} {...props} />
  )
  const utils = render(strict ? <StrictMode>{tree}</StrictMode> : tree)

  return { ...utils, onAnswered, onNotFound }
}

const box = () => screen.getByLabelText('Your question')
const askButton = () => screen.getByRole('button', { name: /^(Ask|Asking\.\.\.)$/ })
const type = (text) => fireEvent.change(box(), { target: { value: text } })

// Types the text and presses the button; returns when the answer has been handled.
async function ask(text) {
  if (text !== undefined) {
    type(text)
  }
  fireEvent.click(askButton())
  await settle()
}

// The text the form shows for an error, from the same helper it uses.
const shown = (error, count = 1) => describeFailure(error, 12, count).message
const newAttemptButton = () => screen.queryByRole('button', { name: 'Start a new attempt anyway' })

const sentKeys = () => askQuestion.mock.calls.map((call) => call[2])

beforeEach(() => {
  setSessionExpiredHandler(vi.fn()) // an expiry must not try to navigate the test page
  setToken(tokenFor('a@example.com'))
  vi.mocked(askQuestion).mockReset()
  vi.mocked(askQuestion).mockResolvedValue(ANSWERED)
})

afterEach(() => {
  // The test file's own afterEach runs before the setup file's cleanup: unmount first.
  cleanup()
  setSessionExpiredHandler(null)
  logout()
})

describe('asking', () => {
  it('has a disabled button while the question is empty or only whitespace', () => {
    renderForm()
    expect(askButton()).toBeDisabled()

    type('   \n ')
    expect(askButton()).toBeDisabled()

    type('What is X?')
    expect(askButton()).toBeEnabled()
  })

  it('sends the trimmed question, the conversation id and a key', async () => {
    renderForm()

    await ask('  What is X?  ')

    expect(askQuestion).toHaveBeenCalledTimes(1)
    expect(askQuestion).toHaveBeenCalledWith('What is X?', 12, expect.stringMatching(/^[A-Za-z0-9._:-]{1,128}$/))
  })

  it('on the new-conversation form sends a null conversation id', async () => {
    renderForm({ conversationId: null })

    await ask('First question')

    expect(askQuestion).toHaveBeenCalledWith('First question', null, expect.any(String))
  })

  it('Enter writes a new line and does not send', async () => {
    const user = userEvent.setup()
    renderForm()

    await user.type(box(), 'line one{Enter}line two')

    expect(box()).toHaveValue('line one\nline two')
    expect(askQuestion).not.toHaveBeenCalled()
  })

  it.each([
    ['Ctrl', '{Control>}{Enter}{/Control}'],
    ['Cmd', '{Meta>}{Enter}{/Meta}'],
  ])('%s+Enter sends the question', async (name, keys) => {
    const user = userEvent.setup()
    renderForm()

    await user.type(box(), 'What is X?')
    await user.keyboard(keys)
    await settle()

    expect(askQuestion).toHaveBeenCalledTimes(1)
  })

  it('does not send a blank question with Ctrl+Enter either', async () => {
    const user = userEvent.setup()
    renderForm()

    await user.click(box())
    await user.keyboard('{Control>}{Enter}{/Control}')

    expect(askQuestion).not.toHaveBeenCalled()
  })

  it('refuses a question over 2000 characters, shows the count, and sends nothing', async () => {
    renderForm()

    type('a'.repeat(2001))

    expect(screen.getByRole('alert')).toHaveTextContent('2001 of 2000')
    expect(askButton()).toBeDisabled()
    fireEvent.click(askButton())
    expect(askQuestion).not.toHaveBeenCalled()
  })

  it('accepts exactly 2000 characters, and counts an emoji once', async () => {
    renderForm()

    await ask('😀'.repeat(2000))

    expect(askQuestion).toHaveBeenCalledTimes(1)
  })

  it('shows no key problem message and sends nothing when no random source exists', async () => {
    vi.stubGlobal('crypto', undefined)
    renderForm()

    await ask('What is X?')

    expect(askQuestion).not.toHaveBeenCalled()
    expect(screen.getByRole('alert')).toHaveTextContent(NO_KEY_MESSAGE)
  })
})

describe('while a question is being asked', () => {
  it('shows it, locks the box and the button, and sends one request for repeated attempts', async () => {
    const pending = deferred()
    vi.mocked(askQuestion).mockReturnValue(pending.promise)
    const user = userEvent.setup()
    renderForm()

    type('What is X?')
    fireEvent.click(askButton())
    fireEvent.click(askButton())
    await user.click(box())
    await user.keyboard('{Control>}{Enter}{/Control}{Control>}{Enter}{/Control}')

    expect(askQuestion).toHaveBeenCalledTimes(1)
    expect(askButton()).toBeDisabled()
    expect(askButton()).toHaveTextContent('Asking...')
    expect(box()).toHaveAttribute('readonly')
    expect(screen.getByText('Waiting for the answer...')).toBeInTheDocument()

    await act(async () => pending.resolve(ANSWERED))
  })

  it('after an answer: clears the box, tells the page, and the next question gets a new key', async () => {
    const { onAnswered } = renderForm()

    await ask('Q')

    expect(onAnswered).toHaveBeenCalledWith(ANSWERED, 'Q')
    expect(box()).toHaveValue('')
    expect(askButton()).toBeDisabled()

    await ask('Q')

    const [first, second] = sentKeys()
    expect(first).not.toBe(second)
  })

  it('a no_answer is not an error: the question stays, nothing is added, the next ask uses a new key', async () => {
    vi.mocked(askQuestion).mockResolvedValue(NO_ANSWER)
    const { onAnswered } = renderForm()

    await ask('Q')

    expect(onAnswered).not.toHaveBeenCalled()
    expect(box()).toHaveValue('Q')
    expect(screen.getByRole('status')).toHaveTextContent(NO_ANSWER.detail)

    await ask()

    const [first, second] = sentKeys()
    expect(first).not.toBe(second)
  })

  it('a no_answer without a text shows the standard text', async () => {
    vi.mocked(askQuestion).mockResolvedValue({ status: 'no_answer', conversation_id: null })
    renderForm({ conversationId: null })

    await ask('Q')

    expect(screen.getByRole('status')).toHaveTextContent(NO_ANSWER_FALLBACK)
  })

  it.each([
    ['an unknown status', { status: 'weird' }],
    ['no body', null],
    ['an answer without a usable conversation id', { ...ANSWERED, conversation_id: null }],
  ])('%s is reported as unexpected, keeps the question, and keeps the key', async (name, response) => {
    vi.mocked(askQuestion).mockResolvedValue(response)
    const { onAnswered } = renderForm()

    await ask('Q')

    expect(onAnswered).not.toHaveBeenCalled()
    expect(box()).toHaveValue('Q')
    expect(screen.getByRole('alert')).toHaveTextContent(/did not expect/)

    await ask()

    const [first, second] = sentKeys()
    expect(first).toBe(second)
  })
})

describe('when the page does not allow sending', () => {
  const storedDrafts = () =>
    Object.keys(sessionStorage)
      .filter((key) => key.startsWith(DRAFT_PREFIX))
      .map((key) => sessionStorage.getItem(key))

  // Ways into the submit handler (a new attempt has its own test below). Nothing here is disabled
  // and no event is intercepted, so only the handler's own check can stop the request.
  const ways = [
    ['submitting the form', () => fireEvent.submit(box().closest('form'))],
    ['the Ask button', () => fireEvent.click(askButton())],
    ['Ctrl+Enter', () => fireEvent.keyDown(box(), { key: 'Enter', ctrlKey: true })],
    ['Cmd+Enter', () => fireEvent.keyDown(box(), { key: 'Enter', metaKey: true })],
  ]

  it.each(ways)('%s sends nothing, saves nothing and tells the page nothing', async (_name, send) => {
    const onPendingChange = vi.fn()
    const getAfterSeq = vi.fn(() => 0)
    const canSubmit = vi.fn(() => false)
    renderForm({ canSubmit, onPendingChange, getAfterSeq })
    type('What is X?')

    send()
    await settle()

    expect(canSubmit).toHaveBeenCalledTimes(1)
    expect(askQuestion).not.toHaveBeenCalled()
    expect(storedDrafts()).toEqual([])
    expect(onPendingChange).not.toHaveBeenCalled()
    expect(getAfterSeq).not.toHaveBeenCalled()
    expect(box()).toHaveValue('What is X?')
    expect(askButton()).toBeEnabled()
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('"Start a new attempt anyway" sends nothing and leaves the failure as it was', async () => {
    askQuestion.mockRejectedValueOnce(generic500())
    let allowed = true
    renderForm({ canSubmit: () => allowed })
    await ask('What is X?')
    const draftBefore = storedDrafts()
    const messageBefore = screen.getByRole('alert').textContent
    allowed = false

    fireEvent.click(newAttemptButton())
    await settle()

    expect(askQuestion).toHaveBeenCalledTimes(1)
    expect(storedDrafts()).toEqual(draftBefore)
    expect(screen.getByRole('alert').textContent).toBe(messageBefore)
    expect(newAttemptButton()).toBeInTheDocument()
  })

  it('asks each time, so the same form sends once the page allows it', async () => {
    let allowed = false
    renderForm({ canSubmit: () => allowed })
    await ask('What is X?')
    expect(askQuestion).not.toHaveBeenCalled()

    // No new render: the answer is read at the moment of sending.
    allowed = true
    await ask()

    expect(askQuestion).toHaveBeenCalledTimes(1)
  })
})

describe('failures and the idempotency key', () => {
  it('a network failure keeps the question and the key, and says it may have been received', async () => {
    vi.mocked(askQuestion).mockRejectedValueOnce(networkError())
    renderForm()

    await ask('Q')

    expect(screen.getByRole('alert')).toHaveTextContent(shown(networkError()))
    expect(screen.getByRole('alert')).toHaveTextContent('may already have been received')
    expect(box()).toHaveValue('Q')
    expect(box()).not.toHaveAttribute('readonly')
    expect(askButton()).toBeEnabled()
    expect(newAttemptButton()).not.toBeInTheDocument()

    await ask()

    const [first, second] = sentKeys()
    expect(first).toBe(second)
  })

  it('a timeout of this page keeps the key and says the server may still be working', async () => {
    const timeout = new ApiError('timed out', 0, { kind: 'timeout' })
    vi.mocked(askQuestion).mockRejectedValue(timeout)
    renderForm()

    await ask('Q')

    expect(screen.getByRole('alert')).toHaveTextContent('stopped waiting for the answer')
    expect(newAttemptButton()).not.toBeInTheDocument()

    await ask()

    expect(sentKeys()[0]).toBe(sentKeys()[1])
    expect(box()).toHaveValue('Q')
  })

  it('on the new-conversation form the advice is to open the conversations list', async () => {
    vi.mocked(askQuestion).mockRejectedValueOnce(networkError())
    renderForm({ conversationId: null })

    await ask('Q')

    expect(screen.getByRole('alert')).toHaveTextContent('Open your conversations list')
  })

  it('on an existing conversation the advice is to reload the conversation', async () => {
    vi.mocked(askQuestion).mockRejectedValueOnce(networkError())
    renderForm()

    await ask('Q')

    expect(screen.getByRole('alert')).toHaveTextContent('Reload the conversation')
    expect(screen.getByRole('alert')).not.toHaveTextContent('conversations list')
  })

  it('a generic 500 keeps the key, shows the unresolved text and offers the new-attempt action', async () => {
    vi.mocked(askQuestion).mockRejectedValue(generic500())
    renderForm()

    await ask('Q')

    expect(screen.getByRole('alert')).toHaveTextContent(shown(generic500()))
    expect(screen.getByRole('alert')).toHaveTextContent('may or may not have been processed')
    expect(box()).toHaveValue('Q')
    expect(askButton()).toBeEnabled()
    expect(newAttemptButton()).toBeInTheDocument()

    await ask()

    expect(sentKeys()[0]).toBe(sentKeys()[1])
  })

  it('repeated generic 500s change only the text: the same key is sent every time', async () => {
    vi.mocked(askQuestion).mockRejectedValue(generic500())
    renderForm()

    await ask('Q')
    expect(screen.getByRole('alert')).toHaveTextContent(shown(generic500(), 1))

    await ask()
    expect(screen.getByRole('alert')).toHaveTextContent(shown(generic500(), 2))
    expect(screen.getByRole('alert')).toHaveTextContent('again for this same request')

    await ask()
    await ask()
    await ask()

    const keys = sentKeys()
    expect(keys).toHaveLength(5)
    expect(new Set(keys).size).toBe(1)
    expect(askButton()).toBeEnabled()
    expect(newAttemptButton()).toBeInTheDocument()
  })

  it('a different question after 500s starts again with the first text and a new key', async () => {
    vi.mocked(askQuestion).mockRejectedValue(generic500())
    renderForm()

    await ask('Q')
    await ask()
    expect(screen.getByRole('alert')).toHaveTextContent('again for this same request')

    await ask('Another question')

    expect(screen.getByRole('alert')).toHaveTextContent(shown(generic500(), 1))
    expect(screen.getByRole('alert')).not.toHaveTextContent('again for this same request')
    const keys = sentKeys()
    expect(keys[2]).not.toBe(keys[0])
  })

  it.each([
    ['a 502 with no backend text (a proxy)', failure(502, null, 'server_error')],
    ['a 504 with another text', failure(504, 'upstream request timeout', 'server_error')],
    ['a 500 with no text', failure(500, null, 'server_error')],
  ])('%s is treated as unresolved: the key is kept', async (name, error) => {
    vi.mocked(askQuestion).mockRejectedValue(error)
    renderForm()

    await ask('Q')
    await ask()

    expect(screen.getByRole('alert')).toHaveTextContent(/may or may not|may already have been/)
    expect(sentKeys()[0]).toBe(sentKeys()[1])
  })

  it('only a generic 500 offers the new-attempt action', async () => {
    for (const error of [
      failure(502, null, 'server_error'),
      failure(504, 'upstream request timeout', 'server_error'),
      failure(503, 'Chat is currently unavailable', 'server_error'),
      inProgress(),
      networkError(),
    ]) {
      vi.mocked(askQuestion).mockReset()
      vi.mocked(askQuestion).mockRejectedValue(error)
      const { unmount } = renderForm()

      await ask('Q')

      expect(newAttemptButton()).not.toBeInTheDocument()
      unmount()
    }
  })

  it.each([
    ['502', failure(502, 'The answer service could not provide an answer', 'server_error')],
    ['503 busy', failure(503, 'The answer service is busy; try again later', 'server_error')],
    ['504', failure(504, 'The answer service timed out', 'server_error')],
    ['the daily limit', failure(429, 'The daily usage limit has been reached', 'quota_exceeded')],
  ])('the stored %s says it was recorded as failed and drops the key', async (name, error) => {
    vi.mocked(askQuestion).mockRejectedValue(error)
    renderForm()

    await ask('Q')

    expect(screen.getByRole('alert')).toHaveTextContent(shown(error))
    expect(screen.getByRole('alert')).toHaveTextContent('recorded as failed')
    expect(screen.getByRole('alert')).not.toHaveTextContent(/midnight|UTC|resets/i)
    expect(box()).toHaveValue('Q')
    expect(newAttemptButton()).not.toBeInTheDocument()
    expect(screen.queryByRole('note')).not.toBeInTheDocument()

    await ask()

    expect(sentKeys()[0]).not.toBe(sentKeys()[1])
  })

  it('"Chat is currently unavailable" says so and keeps the key', async () => {
    vi.mocked(askQuestion).mockRejectedValue(
      failure(503, 'Chat is currently unavailable', 'server_error'),
    )
    renderForm()

    await ask('Q')
    await ask()

    expect(screen.getByRole('alert')).toHaveTextContent('chat is currently unavailable')
    expect(sentKeys()[0]).toBe(sentKeys()[1])
  })

  it('the per-address rate limit keeps the key, gives approximate guidance and no countdown', async () => {
    vi.useFakeTimers()
    vi.mocked(askQuestion).mockRejectedValue(
      new ApiError('Too many requests. Please wait a minute and try again.', 429, { kind: 'rate_limited' }),
    )
    renderForm()

    await ask('Q')

    expect(screen.getByRole('alert')).toHaveTextContent('about a minute')
    expect(screen.getByRole('alert')).not.toHaveTextContent(/\d+\s*(s|sec|seconds)\b/)
    expect(askButton()).toBeEnabled()

    // Nothing is counted down and nothing is sent by itself.
    await act(async () => {
      vi.advanceTimersByTime(120_000)
    })
    expect(askQuestion).toHaveBeenCalledTimes(1)
    expect(askButton()).toBeEnabled()

    await ask()

    expect(sentKeys()[0]).toBe(sentKeys()[1])
    vi.useRealTimers()
  })

  it('a refused question (422) asks for a correction and drops the key', async () => {
    vi.mocked(askQuestion).mockRejectedValue(
      failure(422, 'question must not contain a NUL character', 'validation'),
    )
    renderForm()

    await ask('Q')

    expect(screen.getByRole('alert')).toHaveTextContent('NUL character')
    expect(screen.getByRole('alert')).toHaveTextContent('needs to be corrected')
    expect(newAttemptButton()).not.toBeInTheDocument()

    await ask('Q fixed')

    expect(sentKeys()[0]).not.toBe(sentKeys()[1])
  })

  it('a key the server says was used for another request is dropped, with no same-key advice', async () => {
    vi.mocked(askQuestion).mockRejectedValue(
      failure(409, 'This Idempotency-Key was already used with a different request', 'idempotency_key_reused'),
    )
    renderForm()

    await ask('Q')

    const text = screen.getByRole('alert').textContent
    expect(text).toContain('already used with a different question')
    expect(text).not.toContain('same request identifier')
    expect(newAttemptButton()).not.toBeInTheDocument()

    await ask()

    expect(sentKeys()[0]).not.toBe(sentKeys()[1])
  })

  it('a missing conversation (404) tells the page and drops the key', async () => {
    vi.mocked(askQuestion).mockRejectedValue(failure(404, 'Not found', 'not_found'))
    const { onNotFound } = renderForm()

    await ask('Q')

    expect(onNotFound).toHaveBeenCalledTimes(1)
  })

  it('a 404 on the new-conversation form has no page to tell: it shows the text', async () => {
    vi.mocked(askQuestion).mockRejectedValue(failure(404, 'Not found', 'not_found'))
    const { onNotFound } = renderForm({ conversationId: null })

    await ask('Q')

    expect(onNotFound).not.toHaveBeenCalled()
    expect(screen.getByRole('alert')).toHaveTextContent('Not found')
  })

  it.each([
    ['an abort', abortedError()],
    ['a 401', failure(401, 'Not authenticated', 'unauthorized')],
  ])('%s is silent: no message, the question stays', async (name, error) => {
    vi.mocked(askQuestion).mockRejectedValue(error)
    renderForm()

    await ask('Q')

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(box()).toHaveValue('Q')
    expect(askButton()).toBeEnabled()
    expect(newAttemptButton()).not.toBeInTheDocument()

    await ask()

    expect(sentKeys()[0]).toBe(sentKeys()[1])
  })

  it('an unfamiliar 409 keeps the key and says the request may have been received', async () => {
    vi.mocked(askQuestion).mockRejectedValue(failure(409, 'Something else', 'conflict'))
    renderForm()

    await ask('Q')
    await ask()

    expect(screen.getByRole('alert')).toHaveTextContent('may already have been received')
    expect(sentKeys()[0]).toBe(sentKeys()[1])
    expect(newAttemptButton()).not.toBeInTheDocument()
  })

  it('an unknown error that is not an ApiError is unresolved: the key stays, its text is not shown', async () => {
    vi.mocked(askQuestion).mockRejectedValue(new Error('boom'))
    renderForm()

    await ask('Q')

    expect(screen.getByRole('alert')).toHaveTextContent('outcome of your question is unknown')
    expect(screen.getByRole('alert')).not.toHaveTextContent('boom')
    expect(box()).toHaveValue('Q')

    await ask()

    expect(sentKeys()[0]).toBe(sentKeys()[1])
  })

  it('never retries by itself: one request per press, however long it waits', async () => {
    vi.useFakeTimers()
    vi.mocked(askQuestion).mockRejectedValue(generic500())
    renderForm()

    await ask('Q')
    await act(async () => {
      vi.advanceTimersByTime(600_000)
    })

    expect(askQuestion).toHaveBeenCalledTimes(1)
    vi.useRealTimers()
  })
})

describe('the new-attempt action after a generic 500', () => {
  it('is separate from the normal action, warns about duplicates, and makes no key until clicked', async () => {
    vi.mocked(askQuestion).mockRejectedValue(generic500())
    renderForm()

    await ask('Q')

    const button = newAttemptButton()
    expect(button).toHaveAccessibleDescription(/may already have been processed/)
    expect(screen.getByText(newAttemptWarning(12))).toHaveTextContent('duplicate answer')
    expect(screen.getByText(newAttemptWarning(12))).toHaveTextContent('new request identifier')
    expect(askQuestion).toHaveBeenCalledTimes(1)
    expect(askButton()).toBeEnabled()
  })

  it('names the conversations list on the new-conversation form', async () => {
    vi.mocked(askQuestion).mockRejectedValue(generic500())
    renderForm({ conversationId: null })

    await ask('Q')

    expect(screen.getByText(newAttemptWarning(null))).toHaveTextContent('conversations list')
  })

  it('creates no key when it is not clicked: key generation happens once per binding', async () => {
    vi.mocked(askQuestion).mockRejectedValue(generic500())
    const spy = vi.spyOn(globalThis.crypto, 'randomUUID')
    renderForm()

    await ask('Q')
    await ask()
    await ask()

    expect(spy).toHaveBeenCalledTimes(1)
    expect(new Set(sentKeys()).size).toBe(1)
  })

  it('on click sends the same question and conversation under a different key', async () => {
    vi.mocked(askQuestion).mockRejectedValueOnce(generic500())
    const spy = vi.spyOn(globalThis.crypto, 'randomUUID')
    renderForm()

    await ask('Q')
    expect(spy).toHaveBeenCalledTimes(1)

    vi.mocked(askQuestion).mockResolvedValueOnce(ANSWERED)
    fireEvent.click(newAttemptButton())
    await settle()

    expect(spy).toHaveBeenCalledTimes(2)
    expect(askQuestion).toHaveBeenCalledTimes(2)
    const [first, second] = askQuestion.mock.calls
    expect(second[0]).toBe(first[0])
    expect(second[1]).toBe(first[1])
    expect(second[2]).not.toBe(first[2])
  })

  it('goes through the in-flight protection: the action disappears while sending and a double click sends once', async () => {
    vi.mocked(askQuestion).mockRejectedValueOnce(generic500())
    const { onAnswered } = renderForm()

    await ask('Q')

    const gate = deferred()
    vi.mocked(askQuestion).mockReturnValueOnce(gate.promise)
    const button = newAttemptButton()
    fireEvent.click(button)
    fireEvent.click(button)

    expect(askQuestion).toHaveBeenCalledTimes(2)
    expect(newAttemptButton()).not.toBeInTheDocument()
    expect(box()).toHaveAttribute('readonly')

    await act(async () => {
      gate.resolve(ANSWERED)
    })

    expect(onAnswered).toHaveBeenCalledTimes(1)
  })

  it('after it a further failure keeps the new key, and the next normal submit reuses it', async () => {
    vi.mocked(askQuestion).mockRejectedValue(generic500())
    renderForm()

    await ask('Q')
    fireEvent.click(newAttemptButton())
    await settle()
    await ask()

    const keys = sentKeys()
    expect(keys).toHaveLength(3)
    expect(keys[1]).not.toBe(keys[0])
    expect(keys[2]).toBe(keys[1])
    // The count restarts with the new binding.
    expect(screen.getByRole('alert')).toHaveTextContent('again for this same request')
  })

  it('does not send when no secure key can be made, and keeps the old binding', async () => {
    vi.mocked(askQuestion).mockRejectedValue(generic500())
    renderForm()

    await ask('Q')
    // randomUUID exists but yields nothing usable: no key can be made.
    const spy = vi.spyOn(globalThis.crypto, 'randomUUID').mockReturnValue('')
    fireEvent.click(newAttemptButton())
    await settle()

    expect(spy).toHaveBeenCalledTimes(1)
    expect(askQuestion).toHaveBeenCalledTimes(1)
    expect(screen.getByRole('alert')).toHaveTextContent(NO_KEY_MESSAGE)

    // The old binding is still held: a normal submit still reuses the first key.
    spy.mockRestore()
    await ask()
    expect(sentKeys()[1]).toBe(sentKeys()[0])
  })

  it('is hidden once the question is edited, and the different-question warning shows', async () => {
    vi.mocked(askQuestion).mockRejectedValue(generic500())
    renderForm()

    await ask('Q')
    type('Another question')

    expect(newAttemptButton()).not.toBeInTheDocument()
    expect(screen.getByRole('note')).toHaveTextContent(DIFFERENT_QUESTION_WARNING)
    expect(askQuestion).toHaveBeenCalledTimes(1)
  })

  it('goes away after an answer', async () => {
    vi.mocked(askQuestion).mockRejectedValueOnce(generic500())
    renderForm()

    await ask('Q')
    vi.mocked(askQuestion).mockResolvedValueOnce(ANSWERED)
    await ask()

    expect(newAttemptButton()).not.toBeInTheDocument()
  })
})

describe('a request that is still in progress (409)', () => {
  it('says so, leaves the box editable and the button enabled, and a repeat sends the same key', async () => {
    vi.mocked(askQuestion).mockRejectedValueOnce(inProgress())
    const { onAnswered } = renderForm()

    await ask('Q')

    expect(screen.getByRole('alert')).toHaveTextContent('still being processed')
    expect(box()).not.toHaveAttribute('readonly')
    expect(box()).toHaveValue('Q')
    expect(askButton()).toBeEnabled()

    // The original finished: the same key and payload now get the stored answer back.
    vi.mocked(askQuestion).mockResolvedValueOnce({ ...ANSWERED, replayed: true })
    await ask()

    expect(sentKeys()[0]).toBe(sentKeys()[1])
    expect(askQuestion.mock.calls[0].slice(0, 2)).toEqual(askQuestion.mock.calls[1].slice(0, 2))
    expect(onAnswered).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('editing the question warns that the earlier one may still be answered', async () => {
    vi.mocked(askQuestion).mockRejectedValueOnce(inProgress())
    renderForm()

    await ask('Q')
    expect(screen.queryByRole('note')).not.toBeInTheDocument()

    type('A different question')

    expect(screen.getByRole('note')).toHaveTextContent(DIFFERENT_QUESTION_WARNING)
  })
})

describe('one key binding per page (A, B, A)', () => {
  it('editing away from the question and back, without sending, keeps its key', async () => {
    vi.mocked(askQuestion).mockRejectedValue(networkError())
    renderForm()

    await ask('A?')
    type('something else')
    type('A?')
    await ask()

    expect(sentKeys()[0]).toBe(sentKeys()[1])
  })

  it('sending B replaces the binding; asking A again after that uses a third key', async () => {
    vi.mocked(askQuestion).mockRejectedValue(networkError())
    renderForm()

    await ask('A?')
    await ask('B?')
    await ask('A?')

    const [first, second, third] = sentKeys()
    expect(new Set([first, second, third]).size).toBe(3)
  })

  it('with A and B both unresolved only B is tracked', async () => {
    vi.mocked(askQuestion).mockRejectedValue(networkError())
    renderForm()

    await ask('A?')
    await ask('B?')
    await ask()

    const [a, b1, b2] = sentKeys()
    expect(b1).toBe(b2)
    expect(a).not.toBe(b1)
  })

  it('warns only while the question differs from an unresolved one', async () => {
    vi.mocked(askQuestion).mockRejectedValue(networkError())
    renderForm()

    expect(screen.queryByRole('note')).not.toBeInTheDocument()

    await ask('A?')
    expect(screen.queryByRole('note')).not.toBeInTheDocument()

    type('B?')
    expect(screen.getByRole('note')).toBeInTheDocument()

    type('  A?  ')
    expect(screen.queryByRole('note')).not.toBeInTheDocument()
  })

  it('after an answer there is nothing unresolved to warn about', async () => {
    renderForm()

    await ask('A?')
    type('B?')

    expect(screen.queryByRole('note')).not.toBeInTheDocument()
  })
})

describe('what happens to an unsent question when the session ends', () => {
  const expire = () => act(() => endSession('expired'))
  const loginAgain = (email) => setToken(tokenFor(email))

  it('an expired session saves the question and the key, and the same user gets them back', async () => {
    vi.mocked(askQuestion).mockRejectedValue(networkError())
    renderForm()
    await ask('Q?')
    type('Q? and more')

    expire()
    cleanup()
    loginAgain('a@example.com')
    renderForm()

    expect(box()).toHaveValue('Q? and more')
    expect(screen.getByRole('status')).toHaveTextContent(RESTORED_WITH_KEY_NOTICE)
    // The key is bound to "Q?", not to the text in the box, so the warning shows.
    expect(screen.getByRole('note')).toBeInTheDocument()

    // Back to the question the key belongs to: the same key goes out again.
    type('Q?')
    await ask()
    expect(sentKeys()[1]).toBe(sentKeys()[0])
  })

  it('the restored current binding is the one that was held at the time (B, not A)', async () => {
    vi.mocked(askQuestion).mockRejectedValue(networkError())
    renderForm()
    await ask('A?')
    await ask('B?')

    expire()
    cleanup()
    loginAgain('a@example.com')
    renderForm()
    await ask()

    expect(askQuestion.mock.calls[2][0]).toBe('B?')
    expect(sentKeys()[2]).toBe(sentKeys()[1])
    expect(sentKeys()[2]).not.toBe(sentKeys()[0])
  })

  it('a question without a request is restored without a key (and without a warning)', async () => {
    renderForm()
    type('Not sent yet')

    expire()
    cleanup()
    loginAgain('a@example.com')
    renderForm()

    expect(box()).toHaveValue('Not sent yet')
    expect(screen.queryByRole('note')).not.toBeInTheDocument()

    await ask()
    expect(askQuestion).toHaveBeenCalledWith('Not sent yet', 12, expect.any(String))
  })

  it('an empty box with nothing unresolved saves nothing', () => {
    renderForm()

    expire()

    expect(sessionStorage.length).toBe(0)
  })

  it('a draft for one conversation is not restored in another, or on the new-conversation form', () => {
    renderForm({ conversationId: 12 })
    type('Q for 12')
    expire()
    cleanup()
    loginAgain('a@example.com')

    renderForm({ conversationId: 13 })
    expect(box()).toHaveValue('')
    cleanup()

    renderForm({ conversationId: null })
    expect(box()).toHaveValue('')
  })

  it('another user who logs in gets nothing, and the draft is removed', () => {
    renderForm()
    type('Private text')
    expire()
    cleanup()
    expect(readDraft(12, 'a@example.com')).not.toBeNull()

    loginAgain('b@example.com')
    renderForm()

    expect(box()).toHaveValue('')
    expect(screen.queryByText(RESTORED_NOTICE)).not.toBeInTheDocument()
    expect(readDraft(12, 'a@example.com')).toBeNull()
    expect(sessionStorage.getItem(`${DRAFT_PREFIX}12`)).toBeNull()
  })

  it("opening any form removes other users' drafts of every scope", () => {
    renderForm({ conversationId: 5 })
    type('Private text')
    expire()
    cleanup()

    loginAgain('b@example.com')
    renderForm({ conversationId: 99 })

    expect(sessionStorage.getItem(`${DRAFT_PREFIX}5`)).toBeNull()
  })

  it('with a token whose owner cannot be read nothing is saved and nothing restored', () => {
    setToken('opaque-token-without-claims')
    renderForm()
    type('Q')

    expire()

    expect(sessionStorage.length).toBe(0)

    // A readable draft that is lying around is not shown either, and is removed.
    sessionStorage.setItem(
      `${DRAFT_PREFIX}12`,
      JSON.stringify({ v: 1, owner: 'a@example.com', question: 'Secret', key: null, savedAt: 1 }),
    )
    cleanup()
    setToken('another-opaque-token')
    renderForm()

    expect(box()).toHaveValue('')
    expect(sessionStorage.getItem(`${DRAFT_PREFIX}12`)).toBeNull()
  })

  it('a logout saves nothing', () => {
    renderForm()
    type('Q')

    act(() => logout())

    expect(sessionStorage.length).toBe(0)
  })

  it('leaving the page without a session event saves nothing', () => {
    const { unmount } = renderForm()
    type('Q')

    unmount()

    expect(sessionStorage.length).toBe(0)
  })

  describe('a restored draft stays stored until something final happens to it', () => {
    const entry = () => readDraft(12, 'a@example.com')

    // Expires with an unresolved request A (key kept) and the text "A? edited", then signs in again.
    async function expireWithKey() {
      vi.mocked(askQuestion).mockRejectedValue(networkError())
      renderForm()
      await ask('A?')
      type('A? edited')
      act(() => endSession('expired'))
      cleanup()
      loginAgain('a@example.com')
    }

    it('restoring does not delete it: a refresh restores the same question and the same key', async () => {
      await expireWithKey()
      const storedKey = entry().key

      const first = renderForm()
      expect(box()).toHaveValue('A? edited')
      expect(entry()).not.toBeNull()

      // A refresh: the page is unmounted and mounted again without any session event.
      first.unmount()
      renderForm()
      expect(box()).toHaveValue('A? edited')
      expect(screen.getByRole('status')).toHaveTextContent(RESTORED_WITH_KEY_NOTICE)
      expect(entry().key).toBe(storedKey)

      // Back to the question the key belongs to: that key goes out again.
      type('A?')
      await ask()
      expect(sentKeys().at(-1)).toBe(storedKey)
    })

    it('under StrictMode the restored entry is still there afterwards', async () => {
      await expireWithKey()

      renderForm({}, { strict: true })

      expect(box()).toHaveValue('A? edited')
      expect(entry()).not.toBeNull()
    })

    it('an edited restored draft that expires again saves the new text and the original key', async () => {
      await expireWithKey()
      const storedKey = entry().key
      renderForm()

      type('A? edited again')
      act(() => endSession('expired'))

      expect(entry().question).toBe('A? edited again')
      expect(entry().key).toBe(storedKey)
      expect(entry().keyQuestion).toBe('A?')
      expect(entry().keyConversationId).toBe(12)

      // And the third visit gets exactly that.
      cleanup()
      loginAgain('a@example.com')
      renderForm()
      expect(box()).toHaveValue('A? edited again')
    })

    it('typing alone does not rewrite the stored entry (only an expiry or a submit does)', async () => {
      await expireWithKey()
      renderForm()

      type('typed but never saved')

      expect(entry().question).toBe('A? edited')
    })

    it('submitting a different question replaces the stored key and text with the new ones', async () => {
      await expireWithKey()
      const oldKey = entry().key
      renderForm()

      await ask('B?')

      expect(entry().key).not.toBe(oldKey)
      expect(entry().keyQuestion).toBe('B?')
      expect(entry().question).toBe('B?')
      expect(entry().key).toBe(sentKeys().at(-1))
    })

    it('a final answer clears the entry', async () => {
      await expireWithKey()
      vi.mocked(askQuestion).mockResolvedValue(ANSWERED)
      renderForm()

      type('A?')
      await ask()

      expect(entry()).toBeNull()
      expect(sessionStorage.getItem(`${DRAFT_PREFIX}12`)).toBeNull()
    })

    it('"no answer" clears the entry too (the question stays in the box)', async () => {
      await expireWithKey()
      vi.mocked(askQuestion).mockResolvedValue(NO_ANSWER)
      renderForm()

      type('A?')
      await ask()

      expect(entry()).toBeNull()
      expect(box()).toHaveValue('A?')
    })

    it('a failure that discards the key clears the entry', async () => {
      await expireWithKey()
      vi.mocked(askQuestion).mockRejectedValue(failure(504, 'The answer service timed out', 'server_error'))
      renderForm()

      type('A?')
      await ask()

      expect(entry()).toBeNull()
    })

    it('a failure that keeps the key keeps the entry', async () => {
      await expireWithKey()
      vi.mocked(askQuestion).mockRejectedValue(generic500())
      renderForm()

      type('A?')
      await ask()

      expect(entry()).not.toBeNull()
    })

    it('an emptied box with nothing unresolved removes the entry at the next expiry', () => {
      sessionStorage.setItem(
        `${DRAFT_PREFIX}12`,
        JSON.stringify({ v: 1, owner: 'a@example.com', question: 'Old', key: null, keyQuestion: null, keyConversationId: null, savedAt: 1 }),
      )
      renderForm()
      type('')

      act(() => endSession('expired'))

      expect(entry()).toBeNull()
    })

    it('leaving the page keeps the entry (the chosen navigation policy), until the tab session ends', async () => {
      await expireWithKey()
      const { unmount } = renderForm()

      unmount()
      expect(entry()).not.toBeNull()

      renderForm({ conversationId: 13 })
      expect(box()).toHaveValue('')
      expect(entry()).not.toBeNull()
    })

    it("another user's sign-in removes the entry", async () => {
      await expireWithKey()
      cleanup()
      loginAgain('b@example.com')

      renderForm()

      expect(box()).toHaveValue('')
      expect(entry()).toBeNull()
    })

    it('a logout makes the form itself write nothing (SessionBridge is what clears the entry)', async () => {
      await expireWithKey()
      renderForm()

      act(() => logout())

      // The form itself never writes on a logout; SessionBridge (tested separately and in the
      // whole-app tests) is what removes the entry.
      expect(entry().question).toBe('A? edited')
    })
  })

  it("another user's drafts (a conversation and 'new') are gone at the instant the box first enters the DOM", async () => {
    saveDraft(12, 'a@example.com', { question: 'Private', key: null, keyQuestion: null, keyConversationId: null })
    saveDraft('new', 'a@example.com', { question: 'Private too', key: null, keyQuestion: null, keyConversationId: null })
    loginAgain('b@example.com')

    // Outside act, so that React commits and runs passive effects as it really does: in a later
    // task than the commit that puts the box on the page.
    globalThis.IS_REACT_ACT_ENVIRONMENT = false
    const host = document.createElement('div')
    document.body.append(host)
    const root = createRoot(host)
    const seen = {}

    try {
      await new Promise((resolve) => {
        const observer = new MutationObserver(() => {
          if (host.querySelector('textarea')) {
            seen.private12 = sessionStorage.getItem(`${DRAFT_PREFIX}12`)
            seen.privateNew = sessionStorage.getItem(`${DRAFT_PREFIX}new`)
            observer.disconnect()
            resolve()
          }
        })
        observer.observe(host, { childList: true, subtree: true })
        root.render(<AskForm conversationId={12} onAnswered={() => {}} onNotFound={() => {}} />)
      })
    } finally {
      root.unmount()
      host.remove()
      globalThis.IS_REACT_ACT_ENVIRONMENT = true
    }

    expect(seen).toEqual({ private12: null, privateNew: null })
  })

  it('the same user draft is not touched by that clean-up, with or without a key', () => {
    saveDraft(12, 'a@example.com', { question: 'Mine', key: 'k1', keyQuestion: 'Mine', keyConversationId: 12 })
    saveDraft(13, 'a@example.com', { question: 'Mine too', key: null, keyQuestion: null, keyConversationId: null })

    renderForm({ conversationId: 12 })

    expect(readDraft(12, 'a@example.com').key).toBe('k1')
    expect(readDraft(13, 'a@example.com').question).toBe('Mine too')
  })

  it('a same-user draft without a key survives the mount and a refresh', () => {
    saveDraft(12, 'a@example.com', { question: 'No key here', key: null, keyQuestion: null, keyConversationId: null })

    const first = renderForm()
    expect(box()).toHaveValue('No key here')
    expect(readDraft(12, 'a@example.com').question).toBe('No key here')

    first.unmount()
    renderForm()
    expect(box()).toHaveValue('No key here')
    expect(readDraft(12, 'a@example.com')).not.toBeNull()
  })

  it('under StrictMode foreign drafts are removed and the own draft with its key is restored', async () => {
    saveDraft(12, 'a@example.com', { question: 'Mine', key: 'k-own', keyQuestion: 'Mine', keyConversationId: 12 })
    saveDraft(13, 'b@example.com', { question: 'Foreign', key: null, keyQuestion: null, keyConversationId: null })

    renderForm({}, { strict: true })

    expect(box()).toHaveValue('Mine')
    expect(readDraft(13, 'b@example.com')).toBeNull()
    expect(sessionStorage.getItem(`${DRAFT_PREFIX}13`)).toBeNull()
    expect(readDraft(12, 'a@example.com').key).toBe('k-own')

    await ask()
    expect(sentKeys()[0]).toBe('k-own')
  })

  it('rendering alone changes no storage: a render that is thrown away leaves every draft in place', () => {
    saveDraft(12, 'a@example.com', { question: 'Private', key: null, keyQuestion: null, keyConversationId: null })
    saveDraft(13, 'a@example.com', { question: 'Private 2', key: 'k', keyQuestion: 'Private 2', keyConversationId: 13 })
    loginAgain('b@example.com')

    function Boom() {
      throw new Error('render abandoned')
    }

    class Catcher extends Component {
      state = { failed: false }
      static getDerivedStateFromError() {
        return { failed: true }
      }
      render() {
        return this.state.failed ? <p>fallback</p> : this.props.children
      }
    }

    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => {})

    // AskForm renders first, then its sibling throws: React drops the whole render, so AskForm's
    // render ran but was never committed and its layout effect never ran.
    render(
      <Catcher>
        <AskForm conversationId={12} onAnswered={() => {}} onNotFound={() => {}} />
        <Boom />
      </Catcher>,
    )

    consoleError.mockRestore()
    expect(screen.getByText('fallback')).toBeInTheDocument()
    expect(screen.queryByLabelText('Your question')).not.toBeInTheDocument()
    expect(sessionStorage.getItem(`${DRAFT_PREFIX}12`)).not.toBeNull()
    expect(sessionStorage.getItem(`${DRAFT_PREFIX}13`)).not.toBeNull()
  })

  it('a stored key that belongs to another conversation is not used', async () => {
    sessionStorage.setItem(
      `${DRAFT_PREFIX}12`,
      JSON.stringify({
        v: 1,
        owner: 'a@example.com',
        question: 'Q',
        key: 'stored-key',
        keyQuestion: 'Q',
        keyConversationId: 99,
        savedAt: 1,
      }),
    )
    renderForm()

    await ask()

    expect(sentKeys()[0]).not.toBe('stored-key')
  })

  it('under StrictMode a draft is restored once and one request is sent', async () => {
    renderForm({}, { strict: true })
    type('Q')
    expire()
    cleanup()
    loginAgain('a@example.com')

    renderForm({}, { strict: true })

    expect(box()).toHaveValue('Q')
    expect(screen.getAllByText(RESTORED_NOTICE)).toHaveLength(1)

    await ask()
    expect(askQuestion).toHaveBeenCalledTimes(1)
  })

  it('an expiry during a request (its own 401) is silent and keeps the question and the key', async () => {
    const pending = deferred()
    vi.mocked(askQuestion).mockReturnValue(pending.promise)
    renderForm()

    type('Q')
    fireEvent.click(askButton())
    expire()
    await act(async () => pending.reject(failure(401, 'Invalid or expired token', 'unauthorized')))

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(readDraft(12, 'a@example.com')).toMatchObject({ question: 'Q', key: sentKeys()[0] })
  })

  it('a request aborted by an expiry is silent too', async () => {
    const pending = deferred()
    vi.mocked(askQuestion).mockReturnValue(pending.promise)
    renderForm()

    type('Q')
    fireEvent.click(askButton())
    expire()
    await act(async () => pending.reject(abortedError()))

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(readDraft(12, 'a@example.com').key).toBe(sentKeys()[0])
  })

  it('a request aborted by a logout is silent and nothing is kept', async () => {
    const pending = deferred()
    vi.mocked(askQuestion).mockReturnValue(pending.promise)
    const { onAnswered } = renderForm()

    type('Q')
    fireEvent.click(askButton())
    act(() => logout())
    await act(async () => pending.reject(abortedError()))

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(onAnswered).not.toHaveBeenCalled()
    // The entry was written before sending. Removing it on a logout is SessionBridge's job (it is
    // not mounted here); the form itself adds nothing after the abort.
    expect(readDraft(12, 'a@example.com')).toMatchObject({ question: 'Q', keyQuestion: 'Q' })
    expect(sessionStorage.length).toBe(1)
  })

  it('a storage that fails does not break the form, on saving or on restoring', async () => {
    renderForm()
    type('Q')
    // Only sessionStorage breaks: the session itself keeps its token in localStorage.
    const broken = () => {
      throw new Error('storage is not available')
    }
    vi.stubGlobal('sessionStorage', {
      getItem: broken,
      setItem: broken,
      removeItem: broken,
      key: broken,
      get length() {
        return broken()
      },
    })

    try {
      expect(() => expire()).not.toThrow()
      cleanup()
      loginAgain('a@example.com')
      renderForm()

      expect(box()).toHaveValue('')
      // Nothing can be saved, so nothing is sent (the key could not be recovered after a refresh).
      await ask('Q again')
      expect(askQuestion).not.toHaveBeenCalled()
      expect(screen.getByRole('alert')).toHaveTextContent(PERSIST_FAILED_MESSAGE)
      expect(box()).toHaveValue('Q again')
    } finally {
      // The test environment's own cleanup needs the real storage back.
      vi.unstubAllGlobals()
    }
  })
})

describe('leaving while a question is being asked', () => {
  it('keeps an answer that arrives after the page was left and delivers it once, on return', async () => {
    const pending = deferred()
    vi.mocked(askQuestion).mockReturnValue(pending.promise)
    const first = renderForm()

    type('Q')
    fireEvent.click(askButton())
    first.unmount()
    await act(async () => pending.resolve(ANSWERED))

    // Nothing reaches the page that was left, and the answered request is no longer saved.
    expect(first.onAnswered).not.toHaveBeenCalled()
    expect(readDraft(12, 'a@example.com')).toBeNull()

    const second = renderForm()
    await settle()

    expect(second.onAnswered).toHaveBeenCalledTimes(1)
    expect(second.onAnswered).toHaveBeenCalledWith(ANSWERED, 'Q')
    expect(box()).toHaveValue('')
    expect(box()).not.toHaveAttribute('readonly')
    expect(askQuestion).toHaveBeenCalledTimes(1)

    second.unmount()
    const third = renderForm()
    await settle()

    expect(third.onAnswered).not.toHaveBeenCalled()
  })

  it('a failure that arrives after the page was left is ignored', async () => {
    const pending = deferred()
    vi.mocked(askQuestion).mockReturnValue(pending.promise)
    const { onNotFound, unmount } = renderForm()

    type('Q')
    fireEvent.click(askButton())
    unmount()
    await act(async () => pending.reject(failure(404, 'Not found', 'not_found')))

    expect(onNotFound).not.toHaveBeenCalled()
  })
})

describe('the request is saved before it is sent', () => {
  const OWNER = 'a@example.com'
  const stored = (scope = 12) => readDraft(scope, OWNER)
  const proto = () => Object.getPrototypeOf(sessionStorage)
  const breakSetItem = () =>
    vi.spyOn(proto(), 'setItem').mockImplementation(() => {
      throw new DOMException('quota', 'QuotaExceededError')
    })
  const refresh = (utils, props, options) => {
    utils.unmount()
    return renderForm(props, options)
  }

  it('the first submit from an empty form has the exact binding in storage when askQuestion runs', async () => {
    let atCall = null
    vi.mocked(askQuestion).mockImplementation(async (question, conversationId, key) => {
      atCall = { stored: stored(), question, conversationId, key }
      return ANSWERED
    })
    renderForm()
    expect(stored()).toBeNull()

    await ask('  First question  ')

    expect(atCall.stored).toMatchObject({
      question: '  First question  ',
      key: atCall.key,
      keyQuestion: 'First question',
      keyConversationId: 12,
      newAttemptOffer: false,
    })
    expect(atCall.question).toBe('First question')
  })

  it('on the new-conversation form the binding is saved for the null conversation', async () => {
    let atCall = null
    vi.mocked(askQuestion).mockImplementation(async (question, conversationId, key) => {
      atCall = { stored: stored('new'), key }
      return ANSWERED
    })
    renderForm({ conversationId: null })

    await ask('Hello')

    expect(atCall.stored).toMatchObject({ key: atCall.key, keyQuestion: 'Hello', keyConversationId: null })
  })

  it('a same-key retry saves the same binding again before sending', async () => {
    vi.mocked(askQuestion).mockRejectedValue(networkError())
    renderForm()
    await ask('Q')
    const first = stored()

    const seen = []
    vi.mocked(askQuestion).mockImplementation(async () => {
      seen.push(stored())
      throw networkError()
    })
    await ask()

    expect(seen[0]).toMatchObject({ key: first.key, keyQuestion: 'Q' })
  })

  it('a different question replaces the saved binding with its own new key before sending', async () => {
    vi.mocked(askQuestion).mockRejectedValue(networkError())
    renderForm()
    await ask('A?')
    const keyA = stored().key

    const seen = []
    vi.mocked(askQuestion).mockImplementation(async (q, c, key) => {
      seen.push({ saved: stored(), key })
      throw networkError()
    })
    await ask('B?')

    expect(seen[0].key).not.toBe(keyA)
    expect(seen[0].saved).toMatchObject({ key: seen[0].key, keyQuestion: 'B?', question: 'B?' })
  })

  it('a final answer removes the entry', async () => {
    renderForm()

    await ask('Q')

    expect(stored()).toBeNull()
  })

  it('writes once per submit under StrictMode', async () => {
    vi.mocked(askQuestion).mockRejectedValue(networkError())
    const spy = vi.spyOn(proto(), 'setItem')
    renderForm({}, { strict: true })

    await ask('Q')

    const writes = spy.mock.calls.filter(([name]) => name.startsWith(DRAFT_PREFIX))
    expect(writes).toHaveLength(1)
  })

  describe('when it cannot be saved', () => {
    it('sends nothing, keeps the question, shows the exact message and stays usable', async () => {
      breakSetItem()
      renderForm()

      await ask('Q')

      expect(askQuestion).not.toHaveBeenCalled()
      expect(screen.getByRole('alert')).toHaveTextContent(PERSIST_FAILED_MESSAGE)
      expect(PERSIST_FAILED_MESSAGE).toBe(
        "Your question hasn't been sent because this tab couldn't save the request identifier. " +
          'Check that session storage is available, then try again.',
      )
      expect(box()).toHaveValue('Q')
      expect(box()).not.toHaveAttribute('readonly')
      expect(askButton()).toBeEnabled()
      expect(screen.queryByRole('status')).not.toBeInTheDocument()
    })

    it('a later try with storage working sends normally', async () => {
      const spy = breakSetItem()
      renderForm()
      await ask('Q')

      spy.mockRestore()
      await ask()

      expect(askQuestion).toHaveBeenCalledTimes(1)
      expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    })

    it('keeps the earlier binding in memory and the earlier entry in storage when B cannot be saved', async () => {
      vi.mocked(askQuestion).mockRejectedValue(networkError())
      renderForm()
      await ask('A?')
      const before = stored()

      const spy = breakSetItem()
      await ask('B?')

      expect(askQuestion).toHaveBeenCalledTimes(1)
      expect(box()).toHaveValue('B?')
      expect(screen.getByRole('alert')).toHaveTextContent(PERSIST_FAILED_MESSAGE)
      expect(screen.getByRole('note')).toHaveTextContent(DIFFERENT_QUESTION_WARNING)
      expect(stored()).toEqual(before)

      // The in-memory binding is still A's: asking A again reuses A's key.
      spy.mockRestore()
      type('A?')
      await ask()
      expect(sentKeys()[1]).toBe(sentKeys()[0])
    })

    it('a value that does not read back counts as a failure and changes nothing', async () => {
      vi.mocked(askQuestion).mockRejectedValue(networkError())
      renderForm()
      await ask('A?')
      const before = stored()

      vi.spyOn(proto(), 'setItem').mockImplementation(() => {})
      await ask('B?')

      expect(askQuestion).toHaveBeenCalledTimes(1)
      expect(screen.getByRole('alert')).toHaveTextContent(PERSIST_FAILED_MESSAGE)
      expect(stored()).toEqual(before)
    })

    it('an unreadable owner fails closed too', async () => {
      setToken('not-a-token')
      renderForm()

      await ask('Q')

      expect(askQuestion).not.toHaveBeenCalled()
      expect(screen.getByRole('alert')).toHaveTextContent(PERSIST_FAILED_MESSAGE)
      expect(box()).toHaveValue('Q')
      expect(sessionStorage.length).toBe(0)
    })

    it('the new-attempt action fails closed too and keeps the old key', async () => {
      vi.mocked(askQuestion).mockRejectedValue(generic500())
      renderForm()
      await ask('Q')
      const before = stored()

      const spy = breakSetItem()
      fireEvent.click(newAttemptButton())
      await settle()

      expect(askQuestion).toHaveBeenCalledTimes(1)
      expect(screen.getByRole('alert')).toHaveTextContent(PERSIST_FAILED_MESSAGE)
      expect(newAttemptButton()).toBeInTheDocument()
      expect(stored()).toEqual(before)

      spy.mockRestore()
      await ask()
      expect(sentKeys()[1]).toBe(sentKeys()[0])
    })

    it('a question too long to store whole is not sent', async () => {
      renderForm()
      type('q'.repeat(25000))

      fireEvent.click(askButton())
      await settle()

      expect(askQuestion).not.toHaveBeenCalled()
    })
  })

  describe('a refresh', () => {
    it('during a request finds the question and key, sends nothing by itself, and retries the same key', async () => {
      const gate = deferred()
      vi.mocked(askQuestion).mockReturnValueOnce(gate.promise)
      const first = renderForm()
      type('Q')
      fireEvent.click(askButton())
      const key = sentKeys()[0]

      first.unmount()
      clearPendingAsks() // a refresh loses everything held in memory
      const second = renderForm()
      await settle()

      expect(box()).toHaveValue('Q')
      expect(screen.getByRole('status')).toHaveTextContent(RESTORED_WITH_KEY_NOTICE)
      expect(askQuestion).toHaveBeenCalledTimes(1)
      expect(screen.queryByRole('note')).not.toBeInTheDocument()

      await ask()

      expect(askQuestion).toHaveBeenCalledTimes(2)
      expect(sentKeys()[1]).toBe(key)
      second.unmount()
    })

    it('does not wait or poll: nothing is sent however long the page sits', async () => {
      vi.useFakeTimers()
      vi.mocked(askQuestion).mockRejectedValue(networkError())
      const first = renderForm()
      await ask('Q')
      refresh(first)

      await act(async () => {
        vi.advanceTimersByTime(600_000)
      })

      expect(askQuestion).toHaveBeenCalledTimes(1)
      vi.useRealTimers()
    })

    it('after a generic 500 restores the offer, and the action sends a new key', async () => {
      vi.mocked(askQuestion).mockRejectedValue(generic500())
      const first = renderForm()
      await ask('Q')
      const key = stored().key
      expect(stored().newAttemptOffer).toBe(true)

      refresh(first)

      expect(newAttemptButton()).toBeInTheDocument()
      expect(screen.getByText(newAttemptWarning(12))).toBeInTheDocument()
      expect(askQuestion).toHaveBeenCalledTimes(1)

      vi.mocked(askQuestion).mockResolvedValueOnce(ANSWERED)
      fireEvent.click(newAttemptButton())
      await settle()

      expect(askQuestion).toHaveBeenCalledTimes(2)
      expect(sentKeys()[1]).not.toBe(key)
      expect(askQuestion.mock.calls[1].slice(0, 2)).toEqual(['Q', 12])
    })

    it('after a generic 500 the normal action still retries the same key', async () => {
      vi.mocked(askQuestion).mockRejectedValue(generic500())
      const first = renderForm()
      await ask('Q')
      refresh(first)

      await ask()

      expect(sentKeys()[1]).toBe(sentKeys()[0])
    })

    it('a same-key retry that fails differently takes the saved offer away', async () => {
      vi.mocked(askQuestion).mockRejectedValueOnce(generic500())
      const first = renderForm()
      await ask('Q')
      expect(stored().newAttemptOffer).toBe(true)

      vi.mocked(askQuestion).mockRejectedValueOnce(networkError())
      await ask()
      expect(stored().newAttemptOffer).toBe(false)

      refresh(first)
      expect(newAttemptButton()).not.toBeInTheDocument()
    })

    it.each([
      ['a network failure', () => networkError()],
      ['a client timeout', () => new ApiError('t', 0, { kind: 'timeout' })],
      ['a 409 in progress', () => inProgress()],
      ['an unfamiliar 409', () => failure(409, 'Something else', 'conflict')],
      ['a 502 from a proxy', () => failure(502, null, 'server_error')],
      ['a 503 unavailable', () => failure(503, 'Chat is currently unavailable', 'server_error')],
      ['a 504 from a proxy', () => failure(504, 'gateway timeout', 'server_error')],
      ['a rate limit', () => new ApiError('x', 429, { kind: 'rate_limited' })],
    ])('after %s restores the key but never the offer', async (name, make) => {
      vi.mocked(askQuestion).mockRejectedValue(make())
      const first = renderForm()
      await ask('Q')
      expect(stored().key).toBe(sentKeys()[0])
      expect(stored().newAttemptOffer).toBe(false)

      refresh(first)

      expect(box()).toHaveValue('Q')
      expect(newAttemptButton()).not.toBeInTheDocument()
    })

    it('after a failure the server recorded leaves nothing to restore', async () => {
      vi.mocked(askQuestion).mockRejectedValue(
        failure(502, 'The answer service could not provide an answer', 'server_error'),
      )
      renderForm()

      await ask('Q')

      expect(stored()).toBeNull()
    })

    it('does not show an offer saved for another conversation', async () => {
      vi.mocked(askQuestion).mockRejectedValue(generic500())
      const first = renderForm()
      await ask('Q')

      refresh(first, { conversationId: 13 })

      expect(box()).toHaveValue('')
      expect(newAttemptButton()).not.toBeInTheDocument()
    })

    it('an offer saved without a key is ignored', async () => {
      sessionStorage.setItem(
        `${DRAFT_PREFIX}12`,
        JSON.stringify({
          v: 1,
          owner: OWNER,
          question: 'Q',
          key: null,
          keyQuestion: null,
          keyConversationId: null,
          newAttemptOffer: true,
          savedAt: 1,
        }),
      )

      renderForm()

      expect(box()).toHaveValue('Q')
      expect(screen.getByRole('status')).toHaveTextContent(RESTORED_NOTICE)
      expect(newAttemptButton()).not.toBeInTheDocument()
    })
  })

  describe('when the offer cannot be saved', () => {
    it('the page keeps showing it, and a refresh still allows the same-key retry', async () => {
      const first = renderForm()
      vi.mocked(askQuestion).mockImplementation(async () => {
        // The write before sending worked; the one after the 500 will not.
        breakSetItem()
        throw generic500()
      })

      await ask('Q')
      const key = sentKeys()[0]

      expect(newAttemptButton()).toBeInTheDocument()
      vi.restoreAllMocks()
      expect(stored()).toMatchObject({ key, keyQuestion: 'Q', newAttemptOffer: false })

      vi.mocked(askQuestion).mockReset()
      vi.mocked(askQuestion).mockRejectedValue(generic500())
      refresh(first)
      expect(newAttemptButton()).not.toBeInTheDocument()

      await ask()
      expect(sentKeys()[0]).toBe(key)
    })
  })

  describe('and the session ends', () => {
    it('an expiry after a generic 500 keeps the offer for the same user', async () => {
      vi.mocked(askQuestion).mockRejectedValue(generic500())
      renderForm()
      await ask('Q')
      const key = stored().key

      act(() => endSession('expired'))
      cleanup()
      setToken(tokenFor(OWNER))
      renderForm()

      expect(stored()).toMatchObject({ key, newAttemptOffer: true })
      expect(newAttemptButton()).toBeInTheDocument()
    })

    it('another user never gets the entry or the offer', async () => {
      vi.mocked(askQuestion).mockRejectedValue(generic500())
      renderForm()
      await ask('Q')

      act(() => endSession('expired'))
      cleanup()
      setToken(tokenFor('b@example.com'))
      renderForm()

      expect(box()).toHaveValue('')
      expect(newAttemptButton()).not.toBeInTheDocument()
      expect(sessionStorage.length).toBe(0)
    })
  })
})

describe('telling the page about a question that is waiting', () => {
  beforeEach(() => {
    vi.mocked(askQuestion).mockReset()
    sessionStorage.clear()
    setToken(tokenFor('a@example.com'))
  })

  const sendText = async (text) => {
    fireEvent.change(screen.getByLabelText('Your question'), { target: { value: text } })
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
    await settle()
  }

  it('reports the question as sent, then null before the answer is handed over', async () => {
    const answer = deferred()
    vi.mocked(askQuestion).mockReturnValueOnce(answer.promise)
    const events = []
    renderForm({
      onPendingChange: (question) => events.push(['pending', question]),
      onAnswered: () => events.push(['answered']),
    })

    await sendText('  Q  ')
    expect(events).toEqual([['pending', 'Q']])

    await act(async () => answer.resolve(ANSWERED))
    expect(events).toEqual([['pending', 'Q'], ['pending', null], ['answered']])
  })

  it('reports null when the request fails', async () => {
    vi.mocked(askQuestion).mockRejectedValueOnce(networkError())
    const onPendingChange = vi.fn()
    renderForm({ onPendingChange })

    await sendText('Q')

    expect(onPendingChange.mock.calls).toEqual([['Q'], [null]])
  })

  it('reports nothing when nothing is sent', async () => {
    const onPendingChange = vi.fn()
    renderForm({ onPendingChange })

    await sendText('   ')

    expect(askQuestion).not.toHaveBeenCalled()
    expect(onPendingChange).not.toHaveBeenCalled()
  })

  it('reports nothing more once it is gone', async () => {
    const answer = deferred()
    vi.mocked(askQuestion).mockReturnValueOnce(answer.promise)
    const onPendingChange = vi.fn()
    const { unmount } = renderForm({ onPendingChange })
    await sendText('Q')

    unmount()
    await act(async () => answer.resolve(ANSWERED))

    expect(onPendingChange.mock.calls).toEqual([['Q']])
  })
})
