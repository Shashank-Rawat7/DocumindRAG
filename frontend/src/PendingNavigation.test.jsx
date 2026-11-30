// FI-3.1: a question that is still waiting for its answer when its page is left. The whole app runs
// (routes, guard, session bridge, pages, drafts); only api.js's requests are replaced, by a small
// server whose answers each test releases when it chooses.
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { StrictMode } from 'react'
import { Link, MemoryRouter, useLocation } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { askQuestion, getConversation, listConversations, listMessages } from './api'
import { ApiError } from './apiErrors'
import AppRoutes from './AppRoutes'
import { readDraft, saveDraft } from './askDraft'
import {
  NEW_ATTEMPT_LABEL,
  RESTORED_NOTICE,
  RESTORED_WITH_KEY_NOTICE,
  describeFailure,
} from './conversationData'
import { endSession, logout, setSessionExpiredHandler, setToken } from './session'

vi.mock('./api', async (importOriginal) => ({
  ...(await importOriginal()),
  askQuestion: vi.fn(),
  getConversation: vi.fn(),
  listConversations: vi.fn(),
  listMessages: vi.fn(),
}))

const AT = '2026-01-01T12:00:00Z'
const OWNER = 'a@example.com'
const OTHER = 'b@example.com'
const NEW_ID = 31

// An unsigned access token with the email as its subject (only the label is read by the app).
function tokenFor(email) {
  const base64url = (text) => btoa(text).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
  return `${base64url('{"alg":"HS256"}')}.${base64url(JSON.stringify({ sub: email }))}.sig`
}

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

const stored = (id, content, role) => ({
  id: id * 100 + (role === 'user' ? 1 : 2),
  seq: id,
  role,
  content,
  created_at: AT,
  citations: [],
})

const notFound = () => new ApiError('Conversation not found', 404, { kind: 'not_found' })
const httpError = (status, detail, kind) => new ApiError(detail, status, { kind, detail })
const FINAL_FAILURES = [
  [
    'a failure the server recorded (502)',
    () => httpError(502, 'The answer service could not provide an answer', 'server_error'),
  ],
  ['a refused question (422)', () => httpError(422, 'Question is not allowed', 'validation')],
]
const UNCERTAIN_FAILURES = [
  ['a network failure', () => httpError(0, 'Unable to connect to the server.', 'network')],
  ['this page timing out', () => httpError(0, 'The request timed out.', 'timeout')],
  ['a generic 500', () => httpError(500, 'Internal server error', 'server_error')],
  [
    'a request still in progress (409)',
    () =>
      httpError(
        409,
        'A request with this Idempotency-Key is still in progress',
        'request_in_progress',
      ),
  ],
]

let conversations // id -> stored messages
let requests // the questions sent, in order: { question, conversationId, key, ... }

beforeEach(() => {
  conversations = new Map([
    [12, [stored(1, 'old question 12', 'user'), stored(2, 'old answer 12', 'assistant')]],
    [13, [stored(1, 'old question 13', 'user'), stored(2, 'old answer 13', 'assistant')]],
  ])
  requests = []

  vi.mocked(getConversation).mockReset()
  vi.mocked(getConversation).mockImplementation(async (id) => {
    if (!conversations.has(id)) {
      throw notFound()
    }
    return { id, title: null, created_at: AT, updated_at: AT }
  })
  vi.mocked(listMessages).mockReset()
  vi.mocked(listMessages).mockImplementation(async (id, skip, limit) => {
    if (!conversations.has(id)) {
      throw notFound()
    }
    return conversations.get(id).slice(skip, skip + limit)
  })
  vi.mocked(listConversations).mockReset()
  vi.mocked(listConversations).mockResolvedValue([])
  vi.mocked(askQuestion).mockReset()
  vi.mocked(askQuestion).mockImplementation((question, conversationId, key) => {
    const request = { question, conversationId, key, ...deferred() }
    requests.push(request)
    return request.promise
  })

  setToken(tokenFor(OWNER))
})

afterEach(() => {
  // The test file's own afterEach runs before the setup file's cleanup, so unmount first.
  cleanup()
  setSessionExpiredHandler(null)
  logout()
})

// The server stores the question with an answer; returns the body of its response.
function store(request) {
  const id = request.conversationId ?? NEW_ID
  const messages = conversations.get(id) ?? []
  const seq = messages.length + 1
  const user = stored(seq, request.question, 'user')
  const assistant = stored(seq + 1, `answer to ${request.question}`, 'assistant')
  conversations.set(id, [...messages, user, assistant])

  return {
    status: 'answered',
    replayed: false,
    conversation_id: id,
    user_message: user,
    assistant_message: assistant,
  }
}

async function answer(request) {
  const body = store(request)
  await act(async () => request.resolve(body))
}

const noAnswer = (request) =>
  act(async () =>
    request.resolve({
      status: 'no_answer',
      replayed: false,
      conversation_id: request.conversationId,
      detail: 'No relevant information was found in your documents',
    }),
  )

const fail = (request, error) => act(async () => request.reject(error))

function Harness() {
  const location = useLocation()

  return (
    <>
      <p data-testid="location">{location.pathname}</p>
      <nav aria-label="test">
        <Link to="/conversations/12">go 12</Link>
        <Link to="/conversations/13">go 13</Link>
        <Link to="/conversations/new">go new</Link>
        <Link to="/conversations">go away</Link>
      </nav>
    </>
  )
}

async function start(path, { strict = false } = {}) {
  const app = (
    <MemoryRouter initialEntries={[path]}>
      <Harness />
      <AppRoutes />
    </MemoryRouter>
  )
  render(strict ? <StrictMode>{app}</StrictMode> : app)
  await settle()
}

async function go(where) {
  fireEvent.click(screen.getByRole('link', { name: `go ${where}` }))
  await settle()
}

const path = () => screen.getByTestId('location').textContent
const box = () => screen.getByLabelText('Your question')
const askButton = () => screen.getByRole('button', { name: /^(Ask|Asking\.\.\.)$/ })
const pendingEntry = () => document.querySelector('[data-pending-question]')
// How many paragraphs of the page are exactly this text (the question box is not a paragraph).
const shown = (text) =>
  [...document.querySelectorAll('main p')].filter((node) => node.textContent === text).length
const createdLink = () => screen.queryByRole('link', { name: `Open conversation #${NEW_ID}` })

async function ask(text) {
  fireEvent.change(box(), { target: { value: text } })
  fireEvent.click(askButton())
  await settle()
}

// Opens a page, sends a question and leaves for the conversation list.
async function askAndLeave(page, text, options) {
  await start(page === 'new' ? '/conversations/new' : `/conversations/${page}`, options)
  await ask(text)
  await go('away')
  return requests.at(-1)
}

// What the form shows while a request is on its way (as it does today without leaving).
function expectWaiting(text) {
  expect(box()).toHaveValue(text)
  expect(box()).toHaveAttribute('readonly')
  expect(askButton()).toBeDisabled()
  expect(askButton()).toHaveTextContent('Asking...')
  expect(screen.getByText('Waiting for the answer...')).toBeInTheDocument()
}

function expectIdleAndEmpty() {
  expect(box()).toHaveValue('')
  expect(box()).not.toHaveAttribute('readonly')
  expect(screen.queryByText('Waiting for the answer...')).not.toBeInTheDocument()
  expect(screen.queryByText(RESTORED_WITH_KEY_NOTICE)).not.toBeInTheDocument()
  expect(screen.queryByText(RESTORED_NOTICE)).not.toBeInTheDocument()
  expect(pendingEntry()).toBeNull()
}

describe('the helpers, against what the app already does', () => {
  it('count a stored message once, and not the text in the question box', async () => {
    await start('/conversations/12')
    fireEvent.change(box(), { target: { value: 'old question 12' } })

    expect(shown('old question 12')).toBe(1)
    expect(shown('old answer 12')).toBe(1)
  })
})

describe('returning while the question is still waiting', () => {
  it('restores the waiting state of the form and of the thread', async () => {
    await askAndLeave(12, 'Q')

    await go('12')

    expectWaiting('Q')
    expect(pendingEntry()).toHaveTextContent('Q')
  })

  it('does not let the same or another question be sent', async () => {
    await askAndLeave(12, 'Q')
    await go('12')

    fireEvent.click(askButton())
    fireEvent.keyDown(box(), { key: 'Enter', ctrlKey: true })
    fireEvent.submit(box().closest('form'))
    await settle()

    expect(requests).toHaveLength(1)
    expect(box()).toHaveAttribute('readonly')
    expect(askButton()).toBeDisabled()
  })

  it('stays waiting through several visits, with one request', async () => {
    await askAndLeave(12, 'Q')

    for (let visit = 0; visit < 3; visit += 1) {
      await go('12')
      expectWaiting('Q')
      await go('away')
    }

    expect(requests).toHaveLength(1)
  })

  it('keeps the position the question was sent at: an identical older question does not hide it, even while the history loads', async () => {
    await askAndLeave(12, 'old question 12')
    const history = deferred()
    vi.mocked(listMessages).mockReturnValueOnce(history.promise)

    await go('12')
    await act(async () => history.resolve(conversations.get(12)))

    expect(pendingEntry()).toHaveTextContent('old question 12')
    expect(shown('old question 12')).toBe(2)
  })

  it('shows a pair the history already has once, and still refuses another question until the response arrives', async () => {
    const request = await askAndLeave(12, 'Q')
    store(request) // stored by the server; the response is still on its way

    await go('12')

    expect(shown('Q')).toBe(1)
    expect(shown('answer to Q')).toBe(1)
    expect(pendingEntry()).toBeNull()
    expect(askButton()).toBeDisabled()
    expect(box()).toHaveAttribute('readonly')
  })

  it('restores the waiting state on the new-conversation page', async () => {
    await askAndLeave('new', 'Q')

    await go('new')

    expectWaiting('Q')
    fireEvent.click(askButton())
    expect(requests).toHaveLength(1)
  })

  it('tracks the requests of several conversations separately', async () => {
    const twelve = await askAndLeave(12, 'Q12')
    await go('13')
    expect(box()).toHaveValue('')
    await ask('Q13')
    await go('new')
    expect(box()).toHaveValue('')
    await ask('Qnew')

    await answer(requests[1]) // 13 first, while its page is closed
    await go('12')
    expectWaiting('Q12')
    expect(shown('Q13')).toBe(0)

    await go('13')
    expectIdleAndEmpty()
    expect(shown('answer to Q13')).toBe(1)

    await go('new')
    expectWaiting('Qnew')
    expect(requests).toHaveLength(3)
    expect(twelve.conversationId).toBe(12)
  })
})

describe('the answer', () => {
  it('removes the saved request as soon as it arrives, even if the page is not opened again', async () => {
    const request = await askAndLeave(12, 'Q')

    await answer(request)

    expect(readDraft(12, OWNER)).toBeNull()
  })

  it('is shown on return, with an empty box and nothing waiting', async () => {
    const request = await askAndLeave(12, 'Q')
    await answer(request)

    await go('12')

    expect(shown('Q')).toBe(1)
    expect(shown('answer to Q')).toBe(1)
    expectIdleAndEmpty()
  })

  it.each([
    ['', false],
    [' (StrictMode)', true],
  ])('reaches the returned page once when it arrives there%s', async (_, strict) => {
    const request = await askAndLeave(12, 'Q', { strict })
    await go('12')

    await answer(request)

    expect(shown('Q')).toBe(1)
    expect(shown('answer to Q')).toBe(1)
    expectIdleAndEmpty()
    await go('away')
    await go('12')
    expect(shown('answer to Q')).toBe(1)
    expectIdleAndEmpty()
  })

  it('is not lost when it arrives while the returned page is still loading its history', async () => {
    const request = await askAndLeave(12, 'Q')
    const before = conversations.get(12)
    const history = deferred()
    vi.mocked(listMessages).mockReturnValueOnce(history.promise)
    await go('12')

    await answer(request)
    await act(async () => history.resolve(before)) // read before the answer was stored
    await settle()

    expect(shown('answer to Q')).toBe(1)
    expectIdleAndEmpty()
  })

  it('"no answer" received while away is shown on return; the question stays and its key goes', async () => {
    const request = await askAndLeave(12, 'Q')
    await noAnswer(request)

    await go('12')

    expect(
      screen.getByText('No relevant information was found in your documents'),
    ).toBeInTheDocument()
    expect(box()).toHaveValue('Q')
    expect(askButton()).toBeEnabled()
    expect(pendingEntry()).toBeNull()
    expect(readDraft(12, OWNER)).toBeNull()
    expect(requests).toHaveLength(1)
  })
})

describe('a question from the new-conversation page', () => {
  it('does not pull the user anywhere when the answer arrives while they are away', async () => {
    const request = await askAndLeave('new', 'Q')

    await answer(request)

    expect(path()).toBe('/conversations')
  })

  it('shows a link to the created conversation on return, without going there', async () => {
    const request = await askAndLeave('new', 'Q')
    await answer(request)

    await go('new')

    expect(createdLink()).toHaveAttribute('href', `/conversations/${NEW_ID}`)
    expect(path()).toBe('/conversations/new')
    expectIdleAndEmpty()
    expect(readDraft('new', OWNER)).toBeNull()
  })

  it('keeps the result until the new-conversation page has shown it, whatever else is visited', async () => {
    const request = await askAndLeave('new', 'Q')
    await answer(request)

    await go('12')
    expect(createdLink()).not.toBeInTheDocument()
    await go('away')
    await go('new')

    expect(createdLink()).toBeInTheDocument()
  })

  it.each([
    ['', false],
    [' (StrictMode)', true],
  ])('delivers the link once%s', async (_, strict) => {
    const request = await askAndLeave('new', 'Q', { strict })
    await answer(request)

    await go('new')
    expect(screen.getAllByRole('link', { name: `Open conversation #${NEW_ID}` })).toHaveLength(1)
    await go('away')
    await go('new')

    expect(createdLink()).not.toBeInTheDocument()
    expectIdleAndEmpty()
  })


  it('goes to the conversation as usual when the user is back on the page as the answer arrives', async () => {
    const request = await askAndLeave('new', 'Q')
    await go('new')

    await answer(request)

    expect(path()).toBe(`/conversations/${NEW_ID}`)
    expect(shown('answer to Q')).toBe(1)
  })
})

describe('a final failure received while away', () => {
  it.each(FINAL_FAILURES)(
    '%s: is shown once on return, its key is removed, and nothing is sent by itself',
    async (_, makeError) => {
      const request = await askAndLeave(12, 'Q')
      const error = makeError()
      await fail(request, error)
      expect(readDraft(12, OWNER)).toBeNull()

      await go('12')

      expect(screen.getByText(describeFailure(error, 12, 0).message)).toBeInTheDocument()
      expect(box()).toHaveValue('Q')
      expect(askButton()).toBeEnabled()
      expect(pendingEntry()).toBeNull()
      expect(requests).toHaveLength(1)

      await ask('Q')
      expect(requests[1].key).not.toBe(request.key)
    },
  )

  it('is delivered once', async () => {
    const request = await askAndLeave(12, 'Q')
    const error = FINAL_FAILURES[0][1]()
    await fail(request, error)

    await go('12')
    expect(screen.getByText(describeFailure(error, 12, 0).message)).toBeInTheDocument()
    await go('away')
    await go('12')

    expect(screen.queryByText(describeFailure(error, 12, 0).message)).not.toBeInTheDocument()
    expect(box()).toHaveValue('')
  })

  it('shows a final failure of a new question on the new-conversation page', async () => {
    const request = await askAndLeave('new', 'Q')
    const error = FINAL_FAILURES[0][1]()
    await fail(request, error)

    await go('new')

    expect(screen.getByText(describeFailure(error, null, 0).message)).toBeInTheDocument()
    expect(box()).toHaveValue('Q')
    expect(readDraft('new', OWNER)).toBeNull()
    expect(createdLink()).not.toBeInTheDocument()
  })

  it('removes the key when the conversation turns out to be gone', async () => {
    const request = await askAndLeave(12, 'Q')
    conversations.delete(12)
    await fail(request, notFound())

    expect(readDraft(12, OWNER)).toBeNull()
    await go('12')
    expect(screen.getByRole('heading', { name: 'Conversation not found' })).toBeInTheDocument()
  })
})

describe('an uncertain failure received while away', () => {
  it.each(UNCERTAIN_FAILURES)(
    '%s: keeps the key, sends nothing by itself, and a retry uses the same key',
    async (_, makeError) => {
      const request = await askAndLeave(12, 'Q')
      await fail(request, makeError())

      expect(readDraft(12, OWNER)).toMatchObject({ key: request.key, keyQuestion: 'Q' })
      await go('12')
      expect(box()).toHaveValue('Q')
      expect(askButton()).toBeEnabled()
      expect(requests).toHaveLength(1)

      fireEvent.click(askButton())
      await settle()
      expect(requests).toHaveLength(2)
      expect(requests[1].key).toBe(request.key)
    },
  )

  it.each(UNCERTAIN_FAILURES)('%s: shows what happened on return', async (_, makeError) => {
    const request = await askAndLeave(12, 'Q')
    const error = makeError()
    await fail(request, error)

    await go('12')

    expect(screen.getByText(describeFailure(error, 12, 1).message)).toBeInTheDocument()
    // The new attempt is offered only where it is today: after a generic 500.
    expect(screen.queryAllByRole('button', { name: NEW_ATTEMPT_LABEL })).toHaveLength(
      error.status === 500 ? 1 : 0,
    )
    expect(readDraft(12, OWNER)).toMatchObject({ key: request.key })
  })

  it('offers "Start a new attempt anyway" on return after a generic 500', async () => {
    const request = await askAndLeave(12, 'Q')
    await fail(request, UNCERTAIN_FAILURES[2][1]())

    await go('12')

    expect(screen.getByRole('button', { name: NEW_ATTEMPT_LABEL })).toBeInTheDocument()
    expect(readDraft(12, OWNER)).toMatchObject({ key: request.key, newAttemptOffer: true })
    expect(requests).toHaveLength(1)

    // Only this explicit choice replaces the key.
    fireEvent.click(screen.getByRole('button', { name: NEW_ATTEMPT_LABEL }))
    await settle()
    expect(requests).toHaveLength(2)
    expect(requests[1].key).not.toBe(request.key)
  })

  it('keeps and reuses the key of a new-conversation question', async () => {
    const request = await askAndLeave('new', 'Q')
    await fail(request, UNCERTAIN_FAILURES[0][1]())

    await go('new')
    fireEvent.click(askButton())
    await settle()

    expect(requests[1].key).toBe(request.key)
    expect(requests[1].conversationId).toBeNull()
  })
})

const UNAVAILABLE = () => httpError(0, 'Unable to connect to the server.', 'network')

describe('a result and a history that fails to load', () => {
  const OUTCOMES = [
    [
      'an answer',
      (request) => answer(request),
      () => {
        expect(shown('answer to Q')).toBe(1)
        expectIdleAndEmpty()
      },
    ],
    [
      'a final failure',
      (request) => fail(request, FINAL_FAILURES[0][1]()),
      () => {
        const { message } = describeFailure(FINAL_FAILURES[0][1](), 12, 0)
        expect(screen.getByText(message)).toBeVisible()
        expect(box()).toHaveValue('Q')
      },
    ],
    [
      '"no answer"',
      (request) => noAnswer(request),
      () => {
        expect(
          screen.getByText('No relevant information was found in your documents'),
        ).toBeVisible()
        expect(box()).toHaveValue('Q')
      },
    ],
    [
      'an uncertain failure',
      (request) => fail(request, UNAVAILABLE()),
      () => {
        expect(screen.getByText(describeFailure(UNAVAILABLE(), 12, 0).message)).toBeVisible()
        expect(box()).toHaveValue('Q')
      },
    ],
  ]
  const RECOVERIES = [
    [
      'Reload',
      async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Reload' }))
        await settle()
      },
    ],
    [
      'leaving and returning',
      async () => {
        await go('away')
        await go('12')
      },
    ],
  ]

  it.each(
    OUTCOMES.flatMap(([name, finish, check]) =>
      RECOVERIES.map(([how, recover]) => [name, how, finish, check, recover]),
    ),
  )('keeps %s until it can be shown (recovery: %s)', async (_, __, finish, check, recover) => {
    const request = await askAndLeave(12, 'Q')
    await finish(request)
    vi.mocked(listMessages).mockRejectedValueOnce(UNAVAILABLE())
    await go('12')
    expect(screen.getByRole('button', { name: 'Reload' })).toBeVisible()
    expect(box()).not.toBeVisible()

    await recover()

    check()
    expect(requests).toHaveLength(1)
  })
})

describe('repeated visits', () => {
  it.each([
    [
      'a final failure',
      12,
      (request) => fail(request, FINAL_FAILURES[0][1]()),
      () => screen.queryAllByText(describeFailure(FINAL_FAILURES[0][1](), 12, 0).message),
    ],
    [
      'a new-conversation link',
      'new',
      (request) => answer(request),
      () => screen.queryAllByRole('link', { name: `Open conversation #${NEW_ID}` }),
    ],
  ])(
    'before and after it arrives, %s is delivered exactly once (StrictMode)',
    async (_, page, finish, delivered) => {
      const request = await askAndLeave(page, 'Q', { strict: true })
      for (let visit = 0; visit < 3; visit += 1) {
        await go(page)
        expectWaiting('Q')
        await go('away')
      }
      await finish(request)

      await go(page)
      expect(delivered()).toHaveLength(1)

      for (let visit = 0; visit < 3; visit += 1) {
        await go('away')
        await go(page)
        expect(delivered()).toHaveLength(0)
        expect(box()).toHaveValue('')
      }
      expect(requests).toHaveLength(1)
    },
  )
})

describe('sessions and late results', () => {
  const signInAs = async (email) => {
    await act(async () => {
      setToken(tokenFor(email))
    })
  }

  // Another tab signs in as someone else.
  const replacedBy = async (email) => {
    const oldValue = localStorage.getItem('access_token')
    const newValue = tokenFor(email)
    await act(async () => {
      localStorage.setItem('access_token', newValue)
      window.dispatchEvent(
        new StorageEvent('storage', {
          key: 'access_token',
          oldValue,
          newValue,
          storageArea: localStorage,
        }),
      )
    })
  }

  const logoutThenSignIn = async () => {
    await act(async () => {
      logout()
    })
    await signInAs(OTHER)
  }
  const USER_SWITCHES = [
    ['after a logout', logoutThenSignIn],
    ['after another tab switched accounts', () => replacedBy(OTHER)],
  ]

  it.each(USER_SWITCHES)(
    'another user sees nothing of a waiting question %s',
    async (_, switchUser) => {
      const request = await askAndLeave(12, 'private question')
      await switchUser()
      await go('12')

      expectIdleAndEmpty()
      expect(shown('private question')).toBe(0)

      await ask('question of B')
      const own = readDraft(12, OTHER)
      await answer(request) // the first user's response arrives late

      expectWaiting('question of B')
      expect(readDraft(12, OTHER)).toEqual(own)
    },
  )

  it.each(USER_SWITCHES)(
    'another user never receives a result that was waiting to be shown %s',
    async (_, switchUser) => {
      const request = await askAndLeave('new', 'private question')
      await answer(request)
      await switchUser()

      await go('new')

      expect(createdLink()).not.toBeInTheDocument()
      expectIdleAndEmpty()
    },
  )

  it.each(USER_SWITCHES)(
    'a new-conversation answer arriving for the earlier user reaches nobody else %s',
    async (_, switchUser) => {
      const request = await askAndLeave('new', 'private question')
      await switchUser()
      await go('new')

      await answer(request)

      expect(path()).toBe('/conversations/new')
      expect(createdLink()).not.toBeInTheDocument()
      expectIdleAndEmpty()
    },
  )

  it('after an expiry the same user gets the question and key back, not a waiting state', async () => {
    const request = await askAndLeave(12, 'Q')
    await act(async () => {
      endSession('expired')
    })
    await fail(request, httpError(0, 'Request cancelled.', 'aborted'))
    await signInAs(OWNER)
    await go('away')
    await go('12')

    expect(box()).toHaveValue('Q')
    expect(askButton()).toBeEnabled()
    fireEvent.click(askButton())
    await settle()
    expect(requests[1].key).toBe(request.key)
  })

  it.each([
    ['success', (request) => answer(request)],
    ['final failure', (request) => fail(request, FINAL_FAILURES[0][1]())],
    ['uncertain failure', (request) => fail(request, UNCERTAIN_FAILURES[2][1]())],
  ])('a late %s of an earlier session leaves a newer request alone', async (_, finish) => {
    const earlier = await askAndLeave(12, 'earlier')
    await act(async () => {
      logout()
    })
    await signInAs(OWNER)
    await go('12')
    await ask('newer')
    const own = readDraft(12, OWNER)
    expect(own).toMatchObject({ key: requests[1].key, keyQuestion: 'newer' })

    await finish(earlier)

    expectWaiting('newer')
    expect(readDraft(12, OWNER)).toEqual(own)
    expect(screen.queryByRole('button', { name: NEW_ATTEMPT_LABEL })).not.toBeInTheDocument()
  })

  it.each([
    ['another key', OWNER],
    ['another owner', OTHER],
  ])('a late success leaves a saved draft with %s alone', async (_, owner) => {
    const request = await askAndLeave(12, 'Q')
    saveDraft(12, owner, {
      question: 'something else',
      key: 'another-key',
      keyQuestion: 'something else',
      keyConversationId: 12,
    })

    await answer(request)

    expect(readDraft(12, owner)).toMatchObject({ key: 'another-key', question: 'something else' })
  })
})
