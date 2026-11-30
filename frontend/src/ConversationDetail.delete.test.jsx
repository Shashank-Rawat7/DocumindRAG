// Deleting the open conversation: confirmation, navigation, the saved draft, a question that is
// waiting for its answer, and answers that arrive after the reader has left. api.js is replaced;
// the draft storage, the pending questions and the session are the real ones.
import { act, fireEvent, render, screen, within } from '@testing-library/react'
import { StrictMode } from 'react'
import { Link, MemoryRouter, Route, Routes, useNavigate } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  askQuestion,
  deleteConversation,
  getConversation,
  listConversations,
  listMessages,
} from './api'
import { ApiError } from './apiErrors'
import { readDraft, saveDraft } from './askDraft'
import AskForm from './AskForm'
import ConversationDetail from './ConversationDetail'
import Conversations from './Conversations'
import { clearPendingAsks } from './pendingAsks'
import { setToken } from './session'

vi.mock('./api', () => ({
  askQuestion: vi.fn(),
  deleteConversation: vi.fn(),
  getCitationSpan: vi.fn(),
  getConversation: vi.fn(),
  listConversations: vi.fn(),
  listMessages: vi.fn(),
}))

// The real question box, unchanged; the props the page last gave it are also kept, so that a test
// can use them outside the page. `withoutCheck` takes the page's `canSubmit` away from the box, so
// that a test can see what the page's other protections do on their own.
const askFormProps = vi.hoisted(() => ({ latest: null, withoutCheck: false }))

vi.mock('./AskForm', async (importOriginal) => {
  const { default: RealAskForm } = await importOriginal()

  return {
    default: function RecordedAskForm(props) {
      askFormProps.latest = props
      return (
        <RealAskForm {...props} canSubmit={askFormProps.withoutCheck ? undefined : props.canSubmit} />
      )
    },
  }
})

const AT = '2026-01-01T12:00:00Z'
const OWNER = 'reader@example.com'

// Every answer a test has held back, so that none is left open for the next test.
const held = []

function deferred() {
  let resolve
  let reject
  const promise = new Promise((promiseResolve, promiseReject) => {
    resolve = promiseResolve
    reject = promiseReject
  })
  held.push(resolve)
  return { promise, resolve, reject }
}

const notFound = () => new ApiError('Conversation not found', 404, { kind: 'not_found' })
const server = () => new ApiError('Internal server error', 500, { kind: 'server_error' })
const aborted = () => new ApiError('Request cancelled.', 0, { kind: 'aborted' })

function Back() {
  const navigate = useNavigate()
  return (
    <button type="button" onClick={() => navigate(-1)}>
      go back
    </button>
  )
}

function Forward() {
  const navigate = useNavigate()
  return (
    <button type="button" onClick={() => navigate(1)}>
      go forward
    </button>
  )
}

// History: a start page, then conversation 12.
const app = (list = <p>LIST PAGE</p>) => (
  <MemoryRouter initialEntries={['/start', '/conversations/12']} initialIndex={1}>
    <nav>
      <Link to="/conversations/12">go to 12</Link>
      <Link to="/conversations/13">go to 13</Link>
      <Link to="/elsewhere">go elsewhere</Link>
      <Link to="/conversations">go to list</Link>
      <Back />
      <Forward />
    </nav>
    <Routes>
      <Route path="/start" element={<p>START PAGE</p>} />
      <Route path="/elsewhere" element={<p>OTHER PAGE</p>} />
      <Route path="/conversations" element={list} />
      <Route path="/conversations/:conversationId" element={<ConversationDetail />} />
    </Routes>
  </MemoryRouter>
)

async function renderReady() {
  render(app())
  await screen.findByRole('heading', { name: 'Conversation #12' })
}

const button = (name) => screen.getByRole('button', { name })
const deleteButton = (id = 12) => button(`Delete conversation #${id}`)
const click = (element) => act(async () => fireEvent.click(element))
const follow = (name) => click(screen.getByRole('link', { name }))

const keepDraft = (scope, question) =>
  expect(
    saveDraft(scope, OWNER, { question, key: null, keyQuestion: null, keyConversationId: null }),
  ).toBe(true)
const draftOf = (scope) => readDraft(scope, OWNER)?.question ?? null

let confirm

// A test that fails before answering would otherwise leave its deletion running (the page tracks
// it outside the view), and the tests after it would fail for that reason alone.
afterEach(async () => {
  await act(async () => held.splice(0).forEach((resolve) => resolve(null)))
})

beforeEach(() => {
  askFormProps.withoutCheck = false
  clearPendingAsks()
  vi.mocked(askQuestion).mockReset()
  vi.mocked(deleteConversation).mockReset().mockResolvedValue(null)
  vi.mocked(getConversation)
    .mockReset()
    .mockImplementation((id) => Promise.resolve({ id, title: null, created_at: AT, updated_at: AT }))
  vi.mocked(listMessages).mockReset().mockResolvedValue([])
  vi.mocked(listConversations).mockReset().mockResolvedValue([])
  confirm = vi.spyOn(window, 'confirm').mockReturnValue(true)
  setToken(`header.${btoa(JSON.stringify({ sub: OWNER }))}.signature`)
})

describe('the delete control', () => {
  it('appears once the conversation is shown, and names it', async () => {
    const meta = deferred()
    getConversation.mockReturnValueOnce(meta.promise)
    render(app())

    expect(screen.queryByRole('button', { name: /delet/i })).not.toBeInTheDocument()

    await act(async () => meta.resolve({ id: 12, created_at: AT, updated_at: AT }))

    expect(deleteButton()).toHaveTextContent('Delete conversation')
    expect(deleteButton()).toBeEnabled()
  })

  it('is not offered for a conversation that is not there', async () => {
    getConversation.mockRejectedValue(notFound())
    render(app())

    await screen.findByRole('heading', { name: 'Conversation not found' })

    expect(screen.queryByRole('button', { name: /delet/i })).not.toBeInTheDocument()
  })

  it('asks first, and cancelling changes nothing', async () => {
    confirm.mockReturnValue(false)
    keepDraft(12, 'unsent')
    await renderReady()

    await click(deleteButton())

    expect(confirm).toHaveBeenCalledWith(
      'Delete conversation #12? Its messages will be permanently deleted.',
    )
    expect(deleteConversation).not.toHaveBeenCalled()
    expect(draftOf(12)).toBe('unsent')
    expect(screen.getByRole('heading', { name: 'Conversation #12' })).toBeInTheDocument()
    expect(deleteButton()).toBeEnabled()
  })

  it('sends one request however often it is clicked, and shows progress', async () => {
    const answer = deferred()
    deleteConversation.mockReturnValue(answer.promise)
    await renderReady()
    const control = deleteButton()

    // Both in one act: the page has not rendered again between these clicks.
    await act(async () => {
      control.click()
      control.click()
    })

    expect(confirm).toHaveBeenCalledTimes(1)
    expect(deleteConversation).toHaveBeenCalledTimes(1)
    expect(deleteConversation).toHaveBeenCalledWith(12)
    expect(button('Deleting conversation #12')).toHaveTextContent('Deleting...')
    expect(button('Deleting conversation #12')).toBeDisabled()

    await act(async () => answer.resolve(null))
  })
})

describe('after a deletion', () => {
  it.each([
    ['success', () => deleteConversation.mockResolvedValue(null)],
    ['a 404 (already gone)', () => deleteConversation.mockRejectedValue(notFound())],
  ])('%s: shows the list, and Back does not return to it', async (_name, arrange) => {
    arrange()
    await renderReady()

    await click(deleteButton())

    expect(screen.getByText('LIST PAGE')).toBeInTheDocument()
    await click(button('go back'))
    expect(screen.getByText('START PAGE')).toBeInTheDocument()
  })

  it.each([
    ['success', () => deleteConversation.mockResolvedValue(null)],
    ['a 404', () => deleteConversation.mockRejectedValue(notFound())],
  ])('%s: removes the draft of this conversation only', async (_name, arrange) => {
    arrange()
    keepDraft(12, 'for twelve')
    keepDraft(13, 'for thirteen')
    keepDraft(1, 'for one')
    keepDraft('new', 'for a new one')
    await renderReady()

    await click(deleteButton())

    expect(draftOf(12)).toBeNull()
    expect(draftOf(13)).toBe('for thirteen')
    expect(draftOf(1)).toBe('for one')
    expect(draftOf('new')).toBe('for a new one')
  })

  it('works under StrictMode', async () => {
    render(<StrictMode>{app()}</StrictMode>)
    await screen.findByRole('heading', { name: 'Conversation #12' })

    await click(deleteButton())

    expect(screen.getByText('LIST PAGE')).toBeInTheDocument()
  })
})

// With the real list page, to see what the reader is told on arriving there.
describe('what the list says after a deletion from this page', () => {
  const MESSAGE = 'This conversation no longer exists.'

  async function renderWithList({ strict = false } = {}) {
    listConversations.mockResolvedValue([{ id: 13, updated_at: AT }])
    const tree = app(<Conversations />)
    render(strict ? <StrictMode>{tree}</StrictMode> : tree)
    await screen.findByRole('heading', { name: 'Conversation #12' })
  }

  const listShown = () => screen.findByRole('heading', { name: 'My Conversations' })

  it.each([
    ['', false],
    [' under StrictMode', true],
  ])('after a 404 it explains why the reader is there%s', async (_name, strict) => {
    deleteConversation.mockRejectedValue(notFound())
    await renderWithList({ strict })

    await click(deleteButton())
    await listShown()

    expect(screen.getByRole('status')).toHaveTextContent(MESSAGE)
    expect(screen.getByRole('link', { name: 'Conversation #13' })).toBeInTheDocument()
  })

  it('after a successful deletion it says nothing', async () => {
    await renderWithList()

    await click(deleteButton())
    await listShown()

    expect(screen.queryByRole('status')).not.toBeInTheDocument()
  })

  it('does not say it again after going Back and returning', async () => {
    deleteConversation.mockRejectedValue(notFound())
    await renderWithList()
    await click(deleteButton())
    await listShown()

    await click(button('go back'))
    expect(screen.getByText('START PAGE')).toBeInTheDocument()
    // Forward again, to the same history entry.
    await click(button('go forward'))
    await listShown()

    expect(screen.queryByRole('status')).not.toBeInTheDocument()
  })

  it('says nothing to a reader who left before the 404 arrived and opens the list later', async () => {
    const answer = deferred()
    deleteConversation.mockReturnValue(answer.promise)
    await renderWithList()
    await click(deleteButton())
    await follow('go elsewhere')

    await act(async () => answer.reject(notFound()))
    expect(screen.getByText('OTHER PAGE')).toBeInTheDocument()
    await follow('go to list')
    await listShown()

    expect(screen.queryByRole('status')).not.toBeInTheDocument()
  })
})

describe('a deletion that fails', () => {
  it('keeps the page and the draft, shows an alert and can be retried', async () => {
    deleteConversation.mockRejectedValueOnce(server())
    keepDraft(12, 'unsent')
    await renderReady()

    await click(deleteButton())

    expect(screen.getByRole('alert')).toHaveTextContent('Internal server error')
    expect(screen.getByRole('heading', { name: 'Conversation #12' })).toBeInTheDocument()
    expect(draftOf(12)).toBe('unsent')
    expect(deleteButton()).toBeEnabled()

    await click(deleteButton())

    expect(screen.getByText('LIST PAGE')).toBeInTheDocument()
    expect(deleteConversation).toHaveBeenCalledTimes(2)
  })

  it.each([
    ['a network failure', new ApiError('Unable to connect to the server.', 0, { kind: 'network' })],
    ['a timeout', new ApiError('The request timed out.', 0, { kind: 'timeout' })],
    ['a 429', new ApiError('Too many requests', 429, { kind: 'rate_limited' })],
  ])('%s can be retried too', async (_name, error) => {
    deleteConversation.mockRejectedValueOnce(error)
    await renderReady()

    await click(deleteButton())

    expect(screen.getByRole('alert')).toHaveTextContent(error.message)
    expect(deleteButton()).toBeEnabled()
    expect(screen.getByRole('textbox', { name: 'Your question' })).toBeEnabled()

    await click(deleteButton())

    expect(screen.getByText('LIST PAGE')).toBeInTheDocument()
  })

  it('an aborted request shows nothing, keeps the draft and does not stay busy', async () => {
    deleteConversation.mockRejectedValue(aborted())
    keepDraft(12, 'unsent')
    await renderReady()

    await click(deleteButton())

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Conversation #12' })).toBeInTheDocument()
    expect(draftOf(12)).toBe('unsent')
    expect(deleteButton()).toBeEnabled()
  })
})

describe('while a question is waiting for its answer', () => {
  const type = (value) =>
    fireEvent.change(screen.getByRole('textbox', { name: 'Your question' }), { target: { value } })

  it('deletion is disabled, and enabled again once the answer has arrived', async () => {
    const reply = deferred()
    askQuestion.mockReturnValue(reply.promise)
    await renderReady()
    type('why?')

    await click(button('Ask'))

    expect(deleteButton()).toBeDisabled()

    await act(async () => reply.resolve({ status: 'no_answer', detail: 'Nothing found.' }))

    expect(deleteButton()).toBeEnabled()
  })

  it('deletion is enabled again after the question fails', async () => {
    askQuestion.mockRejectedValue(server())
    await renderReady()
    type('why?')

    await click(button('Ask'))

    expect(deleteButton()).toBeEnabled()
  })

  it('a click right after sending, before the page has rendered again, does nothing', async () => {
    askQuestion.mockReturnValue(new Promise(() => {}))
    await renderReady()
    type('why?')
    const ask = button('Ask')
    const control = deleteButton()

    await act(async () => {
      ask.click()
      control.click()
    })

    expect(askQuestion).toHaveBeenCalledTimes(1)
    expect(confirm).not.toHaveBeenCalled()
    expect(deleteConversation).not.toHaveBeenCalled()
  })

  it('stays disabled after leaving and coming back, but not for another conversation', async () => {
    askQuestion.mockReturnValue(new Promise(() => {}))
    await renderReady()
    type('why?')
    await click(button('Ask'))

    await follow('go to 13')
    expect(deleteButton(13)).toBeEnabled()

    await follow('go to 12')
    expect(deleteButton()).toBeDisabled()
  })
})

describe('while the conversation is being deleted', () => {
  const box = () => screen.getByRole('textbox', { name: 'Your question' })
  const type = (value) => fireEvent.change(box(), { target: { value } })
  const sendKey = (modifier) =>
    fireEvent.keyDown(box(), { key: 'Enter', [modifier]: true })

  // A page with a typed question and a deletion that has not been answered yet.
  async function typeThenDelete() {
    const answer = deferred()
    deleteConversation.mockReturnValue(answer.promise)
    await renderReady()
    type('why?')
    await click(deleteButton())
    return answer
  }

  // Leaves a failed question on the page that offers "Start a new attempt anyway".
  async function failQuestion() {
    askQuestion.mockRejectedValueOnce(server())
    await renderReady()
    type('why?')
    await click(button('Ask'))
    return button('Start a new attempt anyway')
  }

  it('the question box and its buttons are disabled', async () => {
    const newAttempt = await failQuestion()
    const answer = deferred()
    deleteConversation.mockReturnValue(answer.promise)

    await click(deleteButton())

    expect(box()).toBeDisabled()
    expect(button('Ask')).toBeDisabled()
    expect(newAttempt).toBeDisabled()

    await act(async () => answer.resolve(null))
  })

  it.each(['ctrlKey', 'metaKey'])('Enter with %s sends nothing', async (modifier) => {
    const answer = await typeThenDelete()

    await act(async () => sendKey(modifier))

    expect(askQuestion).not.toHaveBeenCalled()
    await act(async () => answer.resolve(null))
  })

  it('submitting the form itself sends nothing', async () => {
    const answer = await typeThenDelete()

    // Past the disabled controls, straight at the handler.
    await act(async () => fireEvent.submit(box().closest('form')))

    expect(askQuestion).not.toHaveBeenCalled()
    await act(async () => answer.resolve(null))
  })

  // In each of these the page has not rendered again after the deletion started, so nothing is
  // disabled yet: only the guard in the handlers stands in the way.
  it.each([
    ['the Ask button', () => button('Ask').click()],
    ['submitting the form', () => fireEvent.submit(box().closest('form'))],
    ['Ctrl+Enter', () => sendKey('ctrlKey')],
    ['Cmd+Enter', () => sendKey('metaKey')],
  ])('right after the deletion starts, %s sends nothing', async (_name, send) => {
    const answer = deferred()
    deleteConversation.mockReturnValue(answer.promise)
    await renderReady()
    type('why?')
    const control = deleteButton()

    await act(async () => {
      control.click()
      // Not disabled yet.
      expect(box()).toBeEnabled()
      send()
    })

    expect(deleteConversation).toHaveBeenCalledTimes(1)
    expect(askQuestion).not.toHaveBeenCalled()
    // The saved draft is written before a question is sent: nothing was.
    expect(draftOf(12)).toBeNull()
    await act(async () => answer.resolve(null))
  })

  it('right after the deletion starts, "Start a new attempt anyway" sends nothing', async () => {
    const newAttempt = await failQuestion()
    const answer = deferred()
    deleteConversation.mockReturnValue(answer.promise)
    const control = deleteButton()

    await act(async () => {
      control.click()
      newAttempt.click()
    })

    expect(deleteConversation).toHaveBeenCalledTimes(1)
    expect(askQuestion).toHaveBeenCalledTimes(1)
    await act(async () => answer.resolve(null))
  })

  it.each([
    ['fails', () => server()],
    ['is aborted', () => aborted()],
  ])('after a deletion that %s, a question can be sent again', async (_name, error) => {
    askQuestion.mockReturnValue(new Promise(() => {}))
    const answer = await typeThenDelete()

    await act(async () => answer.reject(error()))

    expect(box()).toBeEnabled()
    expect(box()).toHaveValue('why?')
    await click(button('Ask'))
    expect(askQuestion).toHaveBeenCalledTimes(1)
  })

  it('cancelling the confirmation leaves the question box usable', async () => {
    confirm.mockReturnValue(false)
    askQuestion.mockReturnValue(new Promise(() => {}))
    await renderReady()
    type('why?')

    await click(deleteButton())
    await click(button('Ask'))

    expect(askQuestion).toHaveBeenCalledTimes(1)
  })

  it('another conversation is not affected', async () => {
    askQuestion.mockReturnValue(new Promise(() => {}))
    const answer = await typeThenDelete()

    await follow('go to 13')
    type('and here?')
    await click(button('Ask'))

    expect(askQuestion).toHaveBeenCalledTimes(1)
    expect(askQuestion.mock.calls[0][1]).toBe(13)
    await act(async () => answer.resolve(null))
  })

  // A second question box with exactly the page's props, but outside the page: no fieldset and no
  // capture handlers around it. Only the check inside its submit handler is left.
  it("the submit handler itself refuses, with the page's other protections not in the way", async () => {
    askQuestion.mockReturnValue(new Promise(() => {}))
    const answer = deferred()
    deleteConversation.mockReturnValue(answer.promise)
    await renderReady()
    const props = askFormProps.latest
    const outside = within(render(<AskForm {...props} />).container)
    const field = outside.getByRole('textbox', { name: 'Your question' })
    fireEvent.change(field, { target: { value: 'why?' } })
    const send = () => act(async () => fireEvent.submit(field.closest('form')))

    await click(deleteButton())
    expect(field).toBeEnabled()
    await send()

    expect(askQuestion).not.toHaveBeenCalled()
    expect(draftOf(12)).toBeNull()

    // The control: the same box does send once the deletion is no longer pending.
    await act(async () => answer.reject(server()))
    await send()

    expect(askQuestion).toHaveBeenCalledTimes(1)
  })

  // The same moment (nothing disabled yet), with only the page's capture handlers left.
  it.each([
    ['submitting the form', () => fireEvent.submit(box().closest('form'))],
    ['Ctrl+Enter', () => sendKey('ctrlKey')],
    ['Cmd+Enter', () => sendKey('metaKey')],
    ['"Start a new attempt anyway"', () => button('Start a new attempt anyway').click()],
  ])("the page's capture handlers alone also stop %s", async (_name, send) => {
    askFormProps.withoutCheck = true
    await failQuestion()
    const answer = deferred()
    deleteConversation.mockReturnValue(answer.promise)
    const control = deleteButton()

    await act(async () => {
      control.click()
      expect(box()).toBeEnabled()
      send()
    })

    // Only the question that failed before the deletion.
    expect(askQuestion).toHaveBeenCalledTimes(1)
    await act(async () => answer.resolve(null))
  })

  describe('after leaving and coming back', () => {
    async function leaveAndReturn() {
      const answer = await typeThenDelete()
      await follow('go elsewhere')
      await follow('go to 12')
      await screen.findByRole('heading', { name: 'Conversation #12' })
      return answer
    }

    it('nothing can be sent and no second deletion started', async () => {
      const answer = await leaveAndReturn()
      type('why?')

      expect(box()).toBeDisabled()
      expect(button('Deleting conversation #12')).toBeDisabled()
      await act(async () => {
        sendKey('ctrlKey')
        fireEvent.submit(box().closest('form'))
      })

      expect(askQuestion).not.toHaveBeenCalled()
      expect(deleteConversation).toHaveBeenCalledTimes(1)
      await act(async () => answer.resolve(null))
    })

    it.each([
      ['success', (answer) => answer.resolve(null)],
      ['a 404', (answer) => answer.reject(notFound())],
    ])('a late %s shows that it is gone, without moving the reader', async (_name, finish) => {
      const answer = await leaveAndReturn()

      await act(async () => finish(answer))

      expect(screen.getByRole('heading', { name: 'Conversation not found' })).toBeInTheDocument()
      expect(screen.queryByText('LIST PAGE')).not.toBeInTheDocument()
      expect(draftOf(12)).toBeNull()
    })

    it('a late failure enables the controls again', async () => {
      const answer = await leaveAndReturn()

      await act(async () => answer.reject(server()))

      expect(screen.getByRole('heading', { name: 'Conversation #12' })).toBeInTheDocument()
      expect(box()).toBeEnabled()
      expect(deleteButton()).toBeEnabled()
      expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    })

    it('a history that arrives after the deletion does not bring the page back', async () => {
      const answer = await typeThenDelete()
      await follow('go elsewhere')
      const history = deferred()
      listMessages.mockReturnValue(history.promise)
      await follow('go to 12')

      await act(async () => answer.resolve(null))
      await act(async () => history.resolve([]))

      expect(screen.getByRole('heading', { name: 'Conversation not found' })).toBeInTheDocument()
    })

    it('works under StrictMode', async () => {
      const answer = deferred()
      deleteConversation.mockReturnValue(answer.promise)
      render(<StrictMode>{app()}</StrictMode>)
      await screen.findByRole('heading', { name: 'Conversation #12' })
      await click(deleteButton())
      await follow('go elsewhere')
      await follow('go to 12')

      await act(async () => answer.resolve(null))

      expect(screen.getByRole('heading', { name: 'Conversation not found' })).toBeInTheDocument()
    })
  })
})

describe('leaving while a deletion runs', () => {
  const finishes = [
    ['success', (answer) => answer.resolve(null)],
    ['a 404', (answer) => answer.reject(notFound())],
  ]

  async function deleteThenGo(destination) {
    const answer = deferred()
    deleteConversation.mockReturnValue(answer.promise)
    keepDraft(12, 'for twelve')
    keepDraft(13, 'for thirteen')
    await renderReady()
    await click(deleteButton())
    await follow(destination)
    return answer
  }

  it.each(finishes)('a late %s does not move a reader who went to another page', async (_name, finish) => {
    const answer = await deleteThenGo('go elsewhere')

    await act(async () => finish(answer))

    expect(screen.getByText('OTHER PAGE')).toBeInTheDocument()
    expect(screen.queryByText('LIST PAGE')).not.toBeInTheDocument()
    expect(draftOf(12)).toBeNull()
    expect(draftOf(13)).toBe('for thirteen')
  })

  it.each(finishes)(
    'a late %s does not touch another conversation that was opened',
    async (_name, finish) => {
      const answer = await deleteThenGo('go to 13')

      await act(async () => finish(answer))

      expect(screen.getByRole('heading', { name: 'Conversation #13' })).toBeInTheDocument()
      expect(deleteButton(13)).toBeEnabled()
      expect(draftOf(12)).toBeNull()
      expect(draftOf(13)).toBe('for thirteen')
    },
  )

  it('a late failure shows nothing on the new page and keeps the draft', async () => {
    const answer = await deleteThenGo('go to 13')

    await act(async () => answer.reject(server()))

    expect(screen.getByRole('heading', { name: 'Conversation #13' })).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(draftOf(12)).toBe('for twelve')
  })
})
