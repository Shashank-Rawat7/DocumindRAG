// The conversation detail page: id handling, messages, paging, neutral not-found, and answers that
// arrive late, are cancelled, or belong to another conversation. The page talks to the server only
// through api.js, which is replaced here.
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { StrictMode } from 'react'
import { Link, MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { askQuestion, getCitationSpan, getConversation, listMessages } from './api'
import { ApiError } from './apiErrors'
import { describeSpanFailure } from './conversationData'
import { setToken } from './session'
import ConversationDetail from './ConversationDetail'

vi.mock('./api', () => ({
  askQuestion: vi.fn(),
  getCitationSpan: vi.fn(),
  getConversation: vi.fn(),
  listMessages: vi.fn(),
}))

const AT = '2026-01-01T12:00:00Z'

const meta = (id) => ({ id, title: null, created_at: AT, updated_at: AT })

const message = (id, extra = {}) => ({
  id,
  seq: id,
  role: id % 2 === 1 ? 'user' : 'assistant',
  content: `message ${id}`,
  created_at: AT,
  citations: [],
  ...extra,
})

// A citation in the shape the server sends (eleven fields, no filename).
const citation = (ordinal, marker, extra = {}) => ({
  ordinal,
  marker,
  document_id: 7,
  chunk_index: 0,
  start_offset: 0,
  end_offset: 5,
  page_start: null,
  page_end: null,
  span_sha256: 'a'.repeat(64),
  source_version: 1,
  source_sha256: 'b'.repeat(64),
  ...extra,
})

const messages = (first, last) =>
  Array.from({ length: last - first + 1 }, (_, index) => message(first + index))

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

const notFound = () => new ApiError('Conversation not found', 404, { kind: 'not_found' })
const aborted = () => new ApiError('Request cancelled.', 0, { kind: 'aborted' })
const network = () => new ApiError('Unable to connect to the server.', 0, { kind: 'network' })

// The page for the id in the path, with links that navigate between conversations.
function renderAt(path) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <nav>
        <Link to="/conversations/12">go to 12</Link>
        <Link to="/conversations/13">go to 13</Link>
      </nav>
      <Routes>
        <Route path="/conversations" element={<p>LIST PAGE</p>} />
        <Route path="/conversations/:conversationId" element={<ConversationDetail />} />
      </Routes>
    </MemoryRouter>,
  )
}

// Answers for a conversation with the given messages.
function serve(id, list) {
  getConversation.mockResolvedValueOnce(meta(id))
  listMessages.mockResolvedValueOnce(list)
}

// A conversation longer than one load may read (10 requests). To keep the page small, each of the
// 10 requests gets the same page of 100; the repeats are dropped by id, so 99 messages are shown,
// the page knows more exist, and the next offset is 990.
function serveCapped(id, page = messages(1, 100)) {
  getConversation.mockResolvedValueOnce(meta(id))
  for (let request = 0; request < 10; request += 1) {
    listMessages.mockResolvedValueOnce(page)
  }
}

// A server holding these messages, answering every request by skip and limit.
function serveAll(id, all) {
  getConversation.mockResolvedValue(meta(id))
  listMessages.mockImplementation((_, skip, limit) => Promise.resolve(all.slice(skip, skip + limit)))
}

const offsets = () => listMessages.mock.calls.map((call) => call[1])

const roles = () => screen.getAllByText(/^(You|Assistant)$/).map((node) => node.textContent)

describe('the conversation detail page', () => {
  beforeEach(() => {
    vi.mocked(getConversation).mockReset()
    vi.mocked(listMessages).mockReset()
    vi.mocked(askQuestion).mockReset()
  })

  it.each(['abc', '0', '2147483648', '01'])(
    'an id that cannot exist (%j) shows "not found" and makes no request',
    async (raw) => {
      renderAt(`/conversations/${raw}`)
      await settle()

      expect(screen.getByRole('heading', { name: 'Conversation not found' })).toBeInTheDocument()
      expect(getConversation).not.toHaveBeenCalled()
      expect(listMessages).not.toHaveBeenCalled()
    },
  )

  it('asks for the conversation and its first 100 messages (99 to show and one lookahead)', async () => {
    serve(12, [])

    renderAt('/conversations/12')
    await settle()

    expect(getConversation).toHaveBeenCalledWith(12)
    expect(listMessages).toHaveBeenCalledWith(12, 0, 100)
  })

  it('shows the heading and the times of the conversation', async () => {
    serve(12, [message(1)])

    renderAt('/conversations/12')

    expect(await screen.findByRole('heading', { name: 'Conversation #12' })).toBeInTheDocument()
    const when = new Date(AT).toLocaleString()
    expect(screen.getByText(`Started ${when}, updated ${when}`)).toBeInTheDocument()
  })

  it('shows the messages oldest first, as the server sent them, with who said each', async () => {
    serve(12, [message(1), message(2), message(3)])

    renderAt('/conversations/12')
    await screen.findByText('message 1')

    expect(roles()).toEqual(['You', 'Assistant', 'You'])
    const text = screen.getAllByText(/^message \d$/).map((node) => node.textContent)
    expect(text).toEqual(['message 1', 'message 2', 'message 3'])
  })

  it('says so when the conversation has no messages', async () => {
    serve(12, [])

    renderAt('/conversations/12')

    expect(await screen.findByText('No messages yet.')).toBeInTheDocument()
  })

  it('shows HTML in a message as typed text, never as elements', async () => {
    const html = '<script>window.hacked = 1</script><b>bold</b><img src=x onerror=alert(1)>'
    serve(12, [message(1, { content: html })])

    const { container } = renderAt('/conversations/12')
    await screen.findByText(html)

    expect(container.querySelector('script, b, img')).toBeNull()
    expect(window.hacked).toBeUndefined()
  })

  it('keeps the citation markers in an answer as literal text', async () => {
    serve(12, [message(2, { content: 'See [1] and [2].\nSecond line.' })])

    renderAt('/conversations/12')

    const paragraph = await screen.findByText(/See \[1\] and \[2\]\./)
    expect(paragraph.textContent).toBe('See [1] and [2].\nSecond line.')
  })

  it('labels an answer from general knowledge, and only that answer', async () => {
    serve(12, [
      message(1),
      message(2, { attribution: { source: 'general', issue: null } }),
      message(3),
      message(4, { attribution: null }),
    ])

    renderAt('/conversations/12')
    await screen.findByText('message 4')

    const labels = screen.getAllByText('General Knowledge')
    expect(labels).toHaveLength(1)
    expect(labels[0].closest('.message')).toHaveTextContent('message 2')
  })

  it.each([
    ['a user message', message(1, { attribution: { source: 'general', issue: null } })],
    ['an answer with no attribution field', message(2)],
    ['an answer from the documents', message(2, { attribution: { source: 'documents', issue: null } })],
    ['an unknown answer', message(2, { attribution: { source: 'unknown', issue: null } })],
    ['an unlabelled answer', message(2, { attribution: { source: 'unlabelled', issue: 'invalid_citation' } })],
  ])('does not label %s as general knowledge', async (_, stored) => {
    serve(12, [stored])

    renderAt('/conversations/12')
    await screen.findByText(stored.content)

    expect(screen.queryByText('General Knowledge')).not.toBeInTheDocument()
  })

  it('marks the citation markers in an answer and lists its sources, as collapsed buttons, with no request', async () => {
    const full = citation(1, 1, { page_start: 3, page_end: 4 })
    serve(12, [message(1, { content: 'Is [1] true?' }), message(2, { content: 'Answer [1]', citations: [full] })])

    const { container } = renderAt('/conversations/12')
    await screen.findByText('Is [1] true?')

    const marked = container.querySelectorAll('[data-citation-marker]')
    expect(marked).toHaveLength(1)
    expect(marked[0].textContent).toBe('[1]')
    expect(marked[0].closest('p').textContent).toBe('Answer [1]')
    expect(screen.getByRole('list', { name: 'Sources' })).toHaveTextContent('[1] cited source, pages 3\u20134')
    expect(screen.getAllByRole('link')).toHaveLength(3) // the two test links and "Back"
    // The marker and its Sources entry are buttons now, closed, and nothing is requested until
    // one is chosen.
    const buttons = screen.getAllByRole('button', { name: 'Show source [1]' })
    expect(buttons).toHaveLength(2)
    for (const button of buttons) {
      expect(button).toHaveAttribute('aria-expanded', 'false')
    }
    expect(container.querySelector('[aria-controls]')).toBeNull()
    expect(container.querySelector('[id^="citation-source-"]')).toBeNull()
    expect(getCitationSpan).not.toHaveBeenCalled()
    expect(container.textContent).not.toContain('a'.repeat(64))
    expect(container.textContent).not.toContain('b'.repeat(64))
  })

  it('does not mark a marker in a question, and makes no source request', async () => {
    serve(12, [message(1, { content: 'Is [1] true?', citations: [citation(1, 1)] })])

    const { container } = renderAt('/conversations/12')
    await screen.findByText('Is [1] true?')

    expect(container.querySelector('[data-citation-marker]')).toBeNull()
    expect(screen.queryByRole('list', { name: 'Sources' })).not.toBeInTheDocument()
  })

  it('more than 10 requests hold: shows what was read, says so, and offers "Load more messages"', async () => {
    serveCapped(12)

    renderAt('/conversations/12')
    await screen.findByText('message 1')

    expect(listMessages).toHaveBeenCalledTimes(10)
    expect(screen.getAllByText(/^message \d+$/)).toHaveLength(99)
    expect(screen.queryByText('message 100')).not.toBeInTheDocument()
    expect(
      screen.getByText('Showing the first 99 messages. Newer messages are not loaded yet.'),
    ).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Load more messages' })).toBeEnabled()
  })

  it('"Load more messages" asks from offset 990 and appends', async () => {
    serveCapped(12)
    renderAt('/conversations/12')
    await screen.findByText('message 1')

    listMessages.mockResolvedValueOnce(messages(100, 109))
    fireEvent.click(screen.getByRole('button', { name: 'Load more messages' }))
    await screen.findByText('message 109')

    expect(listMessages).toHaveBeenLastCalledWith(12, 990, 100)
    expect(screen.getAllByText(/^message \d+$/)).toHaveLength(109)
    expect(screen.queryByRole('button', { name: 'Load more messages' })).not.toBeInTheDocument()
    expect(screen.queryByText(/Newer messages are not loaded yet/)).not.toBeInTheDocument()
  })

  it('"Load more messages" brings in answers whose citations are marked too', async () => {
    serveCapped(12)
    renderAt('/conversations/12')
    await screen.findByText('message 1')

    listMessages.mockResolvedValueOnce([
      message(100),
      message(101, { role: 'assistant', content: 'late answer [2]', citations: [citation(1, 2)] }),
    ])
    fireEvent.click(screen.getByRole('button', { name: 'Load more messages' }))
    await screen.findByText('message 100')

    const mark = document.querySelector('[data-citation-marker="2"]')
    expect(mark.closest('p').textContent).toBe('late answer [2]')
    expect(mark.dataset.citationOrdinal).toBe('1')
    expect(screen.getAllByRole('list', { name: 'Sources' })).toHaveLength(1)
    expect(screen.getAllByText(/^message \d+$/)).toHaveLength(100)
  })

  it('the lookahead message of the first page is shown, once, after "Load more messages"', async () => {
    serveCapped(12)
    renderAt('/conversations/12')
    await screen.findByText('message 1')
    expect(screen.queryByText('message 100')).not.toBeInTheDocument()

    listMessages.mockResolvedValueOnce(messages(100, 101))
    fireEvent.click(screen.getByRole('button', { name: 'Load more messages' }))

    expect(await screen.findByText('message 100')).toBeInTheDocument()
    expect(screen.getAllByText('message 100')).toHaveLength(1)
  })

  it('a missing or foreign conversation (404 on the conversation) shows "not found"', async () => {
    getConversation.mockRejectedValueOnce(notFound())
    listMessages.mockRejectedValueOnce(notFound())

    renderAt('/conversations/12')

    expect(await screen.findByRole('heading', { name: 'Conversation not found' })).toBeInTheDocument()
    expect(screen.queryByText('Conversation #12')).not.toBeInTheDocument()
  })

  it('a 404 on only the messages shows exactly the same page as a 404 on only the conversation', async () => {
    getConversation.mockRejectedValueOnce(notFound())
    listMessages.mockResolvedValueOnce([])
    const first = renderAt('/conversations/12')
    await screen.findByRole('heading', { name: 'Conversation not found' })
    const textForConversation = first.container.textContent
    cleanup()

    getConversation.mockResolvedValueOnce(meta(12))
    listMessages.mockRejectedValueOnce(notFound())
    const second = renderAt('/conversations/12')
    await screen.findByRole('heading', { name: 'Conversation not found' })

    expect(second.container.textContent).toBe(textForConversation)
  })

  it('a 404 on a later page (the conversation was deleted meanwhile) replaces the page with "not found"', async () => {
    serveCapped(12)
    renderAt('/conversations/12')
    await screen.findByText('message 1')

    listMessages.mockRejectedValueOnce(notFound())
    fireEvent.click(screen.getByRole('button', { name: 'Load more messages' }))

    expect(await screen.findByRole('heading', { name: 'Conversation not found' })).toBeInTheDocument()
    expect(screen.queryByText('message 1')).not.toBeInTheDocument()
  })

  it('another failure shows the error, and Reload asks for both again', async () => {
    getConversation.mockRejectedValueOnce(network())
    listMessages.mockRejectedValueOnce(network())
    renderAt('/conversations/12')
    expect(await screen.findByText('Unable to connect to the server.')).toBeInTheDocument()

    serve(12, [message(1)])
    fireEvent.click(screen.getByRole('button', { name: 'Reload' }))

    expect(await screen.findByText('message 1')).toBeInTheDocument()
    expect(getConversation).toHaveBeenCalledTimes(2)
    expect(listMessages).toHaveBeenCalledTimes(2)
    expect(screen.queryByText('Unable to connect to the server.')).not.toBeInTheDocument()
  })

  it('a failed "Load more messages" keeps the messages and shows the error', async () => {
    serveCapped(12)
    renderAt('/conversations/12')
    await screen.findByText('message 1')

    listMessages.mockRejectedValueOnce(network())
    fireEvent.click(screen.getByRole('button', { name: 'Load more messages' }))

    expect(await screen.findByText('Unable to connect to the server.')).toBeInTheDocument()
    expect(screen.getAllByText(/^message \d+$/)).toHaveLength(99)
    expect(screen.getByRole('button', { name: 'Load more messages' })).toBeEnabled()
  })

  it('a cancelled first load shows no error', async () => {
    getConversation.mockRejectedValueOnce(aborted())
    listMessages.mockRejectedValueOnce(aborted())

    renderAt('/conversations/12')
    await settle()

    expect(screen.queryByText('Request cancelled.')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Reload' })).not.toBeInTheDocument()
  })

  it('a cancelled "Load more messages" shows no error and keeps the messages', async () => {
    serveCapped(12)
    renderAt('/conversations/12')
    await screen.findByText('message 1')

    listMessages.mockRejectedValueOnce(aborted())
    fireEvent.click(screen.getByRole('button', { name: 'Load more messages' }))
    await settle()

    expect(screen.queryByText('Request cancelled.')).not.toBeInTheDocument()
    expect(screen.getAllByText(/^message \d+$/)).toHaveLength(99)
    expect(screen.getByRole('button', { name: 'Load more messages' })).toBeEnabled()
  })

  it('an answer that arrives after the page was left changes nothing and causes no error', async () => {
    const errorLog = vi.spyOn(console, 'error').mockImplementation(() => {})
    const pending = deferred()
    getConversation.mockResolvedValueOnce(meta(12))
    listMessages.mockReturnValueOnce(pending.promise)
    const { unmount } = renderAt('/conversations/12')

    unmount()
    await act(async () => {
      pending.resolve([message(1)])
    })

    expect(errorLog).not.toHaveBeenCalled()
    expect(screen.queryByText('message 1')).not.toBeInTheDocument()
  })

  it('going from conversation 12 to 13 starts fresh: new requests, nothing of 12 left', async () => {
    getConversation.mockImplementation((id) => Promise.resolve(meta(id)))
    listMessages.mockImplementation((id) => Promise.resolve([message(1, { content: `text of ${id}` })]))
    renderAt('/conversations/12')
    expect(await screen.findByText('text of 12')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('link', { name: 'go to 13' }))

    expect(screen.queryByText('text of 12')).not.toBeInTheDocument()
    expect(await screen.findByText('text of 13')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Conversation #13' })).toBeInTheDocument()
    expect(getConversation).toHaveBeenLastCalledWith(13)
    expect(listMessages).toHaveBeenLastCalledWith(13, 0, 100)
  })

  it('a late answer for conversation 12 never replaces what is shown for 13', async () => {
    const late = deferred()
    getConversation.mockImplementation((id) => Promise.resolve(meta(id)))
    listMessages.mockImplementation((id) =>
      id === 12 ? late.promise : Promise.resolve([message(1, { content: 'text of 13' })]),
    )
    renderAt('/conversations/12')
    await settle()

    fireEvent.click(screen.getByRole('link', { name: 'go to 13' }))
    expect(await screen.findByText('text of 13')).toBeInTheDocument()
    await act(async () => {
      late.resolve([message(1, { content: 'late text of 12' })])
    })

    expect(screen.queryByText('late text of 12')).not.toBeInTheDocument()
    expect(screen.getByText('text of 13')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Conversation #13' })).toBeInTheDocument()
  })

  it('an older "Load more messages" answer that arrives after Reload is ignored', async () => {
    serveCapped(12)
    renderAt('/conversations/12')
    await screen.findByText('message 1')
    const olderMore = deferred()
    listMessages.mockReturnValueOnce(olderMore.promise)
    fireEvent.click(screen.getByRole('button', { name: 'Load more messages' }))

    serve(12, [message(1, { content: 'fresh 1' }), message(2, { content: 'fresh 2' })])
    fireEvent.click(screen.getByRole('button', { name: 'Reload' }))
    await screen.findByText('fresh 2')
    await act(async () => {
      olderMore.resolve(messages(100, 109))
    })

    expect(screen.getAllByText(/^fresh \d$/)).toHaveLength(2)
    expect(screen.queryByText('message 109')).not.toBeInTheDocument()
  })

  it('a second click on "Load more messages" before the answer starts no second request', async () => {
    serveCapped(12)
    renderAt('/conversations/12')
    await screen.findByText('message 1')
    const pending = deferred()
    listMessages.mockReturnValueOnce(pending.promise)

    const button = screen.getByRole('button', { name: 'Load more messages' })
    fireEvent.click(button)
    fireEvent.click(button)

    expect(listMessages).toHaveBeenCalledTimes(11) // the first load (10) and one "load more"
    await act(async () => {
      pending.resolve([])
    })
    expect(listMessages).toHaveBeenCalledTimes(11)
  })

  it('has a link back to the list', async () => {
    serve(12, [message(1)])

    renderAt('/conversations/12')
    await screen.findByText('message 1')

    expect(screen.getByRole('link', { name: 'Back to conversations' })).toHaveAttribute(
      'href',
      '/conversations',
    )
  })
  // The two requests of the first load fail independently. A 404 from either one is the answer,
  // whichever request failed first and whatever the other one did.
  describe('a 404 together with another failure', () => {
    it('the conversation is a 404 and the messages fail with a network error', async () => {
      const conversationAnswer = deferred()
      getConversation.mockReturnValueOnce(conversationAnswer.promise)
      listMessages.mockRejectedValueOnce(network()) // fails first
      renderAt('/conversations/12')
      await settle()

      await act(async () => {
        conversationAnswer.reject(notFound()) // the 404 arrives last
      })

      expect(screen.getByRole('heading', { name: 'Conversation not found' })).toBeInTheDocument()
      expect(screen.queryByText('Unable to connect to the server.')).not.toBeInTheDocument()
    })

    it('the messages are a 404 and the conversation fails with a network error', async () => {
      const messagesAnswer = deferred()
      getConversation.mockRejectedValueOnce(network()) // fails first
      listMessages.mockReturnValueOnce(messagesAnswer.promise)
      renderAt('/conversations/12')
      await settle()

      await act(async () => {
        messagesAnswer.reject(notFound()) // the 404 arrives last
      })

      expect(screen.getByRole('heading', { name: 'Conversation not found' })).toBeInTheDocument()
      expect(screen.queryByText('Unable to connect to the server.')).not.toBeInTheDocument()
    })
  })

  // React StrictMode runs the page's first-load effect twice in a row (mount, clean up, mount).
  // Both runs start with the same generation, so only the effect's own cleanup can tell the older
  // request from the newer one.
  describe('under StrictMode (the first requests are started twice)', () => {
    function renderStrict() {
      return render(
        <StrictMode>
          <MemoryRouter initialEntries={['/conversations/12']}>
            <Routes>
              <Route path="/conversations/:conversationId" element={<ConversationDetail />} />
            </Routes>
          </MemoryRouter>
        </StrictMode>,
      )
    }

    it('the older request answering last cannot overwrite the newer answer', async () => {
      const older = deferred()
      const newer = deferred()
      getConversation.mockImplementation((id) => Promise.resolve(meta(id)))
      listMessages.mockReturnValueOnce(older.promise).mockReturnValueOnce(newer.promise)

      renderStrict()
      expect(listMessages).toHaveBeenCalledTimes(2) // the replay really happened

      await act(async () => {
        newer.resolve([message(1, { content: 'newer answer' })])
      })
      await act(async () => {
        older.resolve([message(1, { content: 'older answer' })])
      })

      expect(screen.getByText('newer answer')).toBeInTheDocument()
      expect(screen.queryByText('older answer')).not.toBeInTheDocument()
    })

    it('a failure of the older request arriving after the newer answer shows no error', async () => {
      const older = deferred()
      const newer = deferred()
      getConversation.mockImplementation((id) => Promise.resolve(meta(id)))
      listMessages.mockReturnValueOnce(older.promise).mockReturnValueOnce(newer.promise)

      renderStrict()
      await act(async () => {
        newer.resolve([message(1, { content: 'newer answer' })])
      })
      await act(async () => {
        older.reject(notFound())
      })

      expect(screen.getByText('newer answer')).toBeInTheDocument()
      expect(screen.queryByRole('heading', { name: 'Conversation not found' })).not.toBeInTheDocument()
    })
  })
})

// An unsigned access token whose subject is the owner label the question box saves drafts under.
// The box saves the request before sending it and sends nothing when it cannot, so these tests
// need a readable token.
function tokenFor(email) {
  const base64url = (text) => btoa(text).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
  return `${base64url('{"alg":"HS256"}')}.${base64url(JSON.stringify({ sub: email }))}.sig`
}

describe('asking a question on the detail page', () => {
  beforeEach(() => {
    setToken(tokenFor('a@example.com'))
    vi.mocked(getConversation).mockReset()
    vi.mocked(listMessages).mockReset()
    vi.mocked(askQuestion).mockReset()
  })

  const box = () => screen.getByLabelText('Your question')
  const askButton = () => screen.getByRole('button', { name: /^(Ask|Asking\.\.\.)$/ })
  const texts = () => screen.getAllByText(/^(message|answer|question) /).map((node) => node.textContent)

  // The stored pair the server answers with.
  const answered = (userId, question, assistantText, extra = {}) => ({
    status: 'answered',
    replayed: false,
    conversation_id: 12,
    user_message: message(userId, { content: question }),
    assistant_message: message(userId + 1, {
      content: assistantText,
      citations: [citation(1, 1)],
    }),
    ...extra,
  })

  async function askQuestionOnPage(text) {
    fireEvent.change(box(), { target: { value: text } })
    fireEvent.click(askButton())
    await settle()
  }

  it('shows the question box once the conversation is loaded, and not while it is loading', async () => {
    const conversation = deferred()
    const list = deferred()
    getConversation.mockReturnValueOnce(conversation.promise)
    listMessages.mockReturnValueOnce(list.promise)
    renderAt('/conversations/12')

    expect(screen.queryByRole('button', { name: 'Ask' })).not.toBeInTheDocument()

    await act(async () => {
      conversation.resolve(meta(12))
      list.resolve(messages(1, 2))
    })

    expect(screen.getByRole('button', { name: 'Ask' })).toBeInTheDocument()
  })

  it('does not show it for a conversation that is not found', async () => {
    getConversation.mockRejectedValueOnce(notFound())
    listMessages.mockRejectedValueOnce(notFound())
    renderAt('/conversations/12')
    await settle()

    expect(screen.queryByLabelText('Your question')).not.toBeInTheDocument()
  })

  it('adds the new question and its answer at the end, without asking for the messages again', async () => {
    serve(12, messages(1, 2))
    vi.mocked(askQuestion).mockResolvedValueOnce(answered(3, 'question 3', 'answer 4'))
    renderAt('/conversations/12')
    await settle()

    await askQuestionOnPage('question 3')

    expect(askQuestion).toHaveBeenCalledWith('question 3', 12, expect.any(String))
    expect(texts()).toEqual(['message 1', 'message 2', 'question 3', 'answer 4'])
    expect(roles()).toEqual(['You', 'Assistant', 'You', 'Assistant'])
    expect(listMessages).toHaveBeenCalledTimes(1)
    expect(box()).toHaveValue('')
  })

  it('labels a newly appended general answer without reloading', async () => {
    serve(12, [])
    vi.mocked(askQuestion).mockResolvedValueOnce({
      ...answered(1, 'question 1', 'answer 2'),
      assistant_message: message(2, {
        content: 'answer 2',
        attribution: { source: 'general', issue: null },
      }),
    })
    renderAt('/conversations/12')
    await settle()

    await askQuestionOnPage('question 1')

    expect(screen.getByText('General Knowledge')).toBeInTheDocument()
    expect(listMessages).toHaveBeenCalledTimes(1)
  })

  it('shows an appended answer with its markers marked and its sources listed, HTML as typed', async () => {
    serve(12, [])
    vi.mocked(askQuestion).mockResolvedValueOnce({
      ...answered(1, 'question 1', 'answer [1] <b>not bold</b> [9]'),
      assistant_message: message(2, {
        content: 'answer [1] <b>not bold</b> [9]',
        citations: [citation(1, 1, { page_start: 2, page_end: 2 })],
      }),
    })
    renderAt('/conversations/12')
    await settle()

    await askQuestionOnPage('question 1')

    const marks = document.querySelectorAll('[data-citation-marker]')
    expect(marks).toHaveLength(1)
    expect(marks[0].closest('p').textContent).toBe('answer [1] <b>not bold</b> [9]')
    expect(document.querySelector('b')).toBeNull()
    expect(screen.getByRole('list', { name: 'Sources' })).toHaveTextContent('[1] cited source, page 2')
  })

  it('asking twice keeps adding in order', async () => {
    serve(12, messages(1, 2))
    vi.mocked(askQuestion)
      .mockResolvedValueOnce(answered(3, 'question 3', 'answer 4'))
      .mockResolvedValueOnce(answered(5, 'question 5', 'answer 6'))
    renderAt('/conversations/12')
    await settle()

    await askQuestionOnPage('question 3')
    await askQuestionOnPage('question 5')

    expect(texts()).toEqual([
      'message 1',
      'message 2',
      'question 3',
      'answer 4',
      'question 5',
      'answer 6',
    ])
    expect(listMessages).toHaveBeenCalledTimes(1)
  })

  it('a replayed pair that is already on screen changes nothing and loads nothing', async () => {
    const replay = answered(3, 'question 3', 'answer 4', { replayed: true })
    // What the page loaded earlier: the same stored messages, field for field.
    serve(12, [...messages(1, 2), { ...replay.user_message }, { ...replay.assistant_message }])
    vi.mocked(askQuestion).mockResolvedValueOnce(replay)
    renderAt('/conversations/12')
    await settle()

    await askQuestionOnPage('question 3')

    expect(texts()).toEqual(['message 1', 'message 2', 'question 3', 'answer 4'])
    expect(listMessages).toHaveBeenCalledTimes(1)
  })

  it('loads the stored messages again when the replayed pair differs from what is on screen', async () => {
    const replay = answered(3, 'question 3', 'answer 4', { replayed: true })
    // Same ids, seqs and texts, but the page holds no citations for the answer.
    serve(12, [
      ...messages(1, 2),
      { ...replay.user_message },
      { ...replay.assistant_message, citations: [] },
    ])
    vi.mocked(askQuestion).mockResolvedValueOnce(replay)
    renderAt('/conversations/12')
    await settle()
    getConversation.mockResolvedValueOnce(meta(12))
    listMessages.mockResolvedValueOnce([
      ...messages(1, 2),
      { ...replay.user_message },
      { ...replay.assistant_message },
    ])

    await askQuestionOnPage('question 3')

    expect(listMessages).toHaveBeenCalledTimes(2)
  })

  it('loads the stored messages again when the page does not show the end of the conversation', async () => {
    serveCapped(12) // more than one load reads: the end is not on screen
    vi.mocked(askQuestion).mockResolvedValueOnce(answered(103, 'question 103', 'answer 104'))
    renderAt('/conversations/12')
    await settle()
    getConversation.mockResolvedValueOnce(meta(12))
    listMessages.mockResolvedValueOnce([...messages(1, 2), message(3, { content: 'fresh 3' })])

    await askQuestionOnPage('question 103')

    expect(listMessages).toHaveBeenCalledTimes(11)
    expect(listMessages).toHaveBeenLastCalledWith(12, 0, 100)
    expect(screen.getByText('fresh 3')).toBeInTheDocument()
    expect(screen.queryByText('question 103')).not.toBeInTheDocument()
  })

  it.each([
    ['another conversation', { conversation_id: 99 }],
    ['pair that does not follow the last message', {
      user_message: { id: 30, seq: 30, role: 'user', content: 'question 3', created_at: AT, citations: [] },
      assistant_message: { id: 31, seq: 31, role: 'assistant', content: 'a', created_at: AT, citations: [] },
    }],
    ['a question that is not the one sent', {
      user_message: { id: 3, seq: 3, role: 'user', content: 'someone else', created_at: AT, citations: [] },
    }],
  ])('loads the stored messages again for %s', async (name, override) => {
    serve(12, messages(1, 2))
    vi.mocked(askQuestion).mockResolvedValueOnce({ ...answered(3, 'question 3', 'answer 4'), ...override })
    renderAt('/conversations/12')
    await settle()
    getConversation.mockResolvedValueOnce(meta(12))
    listMessages.mockResolvedValueOnce(messages(1, 4))

    await askQuestionOnPage('question 3')

    expect(listMessages).toHaveBeenCalledTimes(2)
    expect(texts()).toEqual(['message 1', 'message 2', 'message 3', 'message 4'])
  })

  it('a conversation the server no longer has shows the neutral not-found page', async () => {
    serve(12, messages(1, 2))
    vi.mocked(askQuestion).mockRejectedValueOnce(
      new ApiError('Not found', 404, { kind: 'not_found', detail: 'Not found' }),
    )
    renderAt('/conversations/12')
    await settle()

    await askQuestionOnPage('question 3')

    expect(screen.getByRole('heading', { name: 'Conversation not found' })).toBeInTheDocument()
    expect(screen.queryByLabelText('Your question')).not.toBeInTheDocument()
  })

  it('Reload does not throw away the question being typed', async () => {
    serve(12, messages(1, 2))
    renderAt('/conversations/12')
    await settle()
    fireEvent.change(box(), { target: { value: 'half-written question' } })
    getConversation.mockResolvedValueOnce(meta(12))
    listMessages.mockResolvedValueOnce(messages(1, 2))

    fireEvent.click(screen.getAllByRole('button', { name: 'Reload' })[0])
    await settle()

    expect(box()).toHaveValue('half-written question')
  })

  it('an answer for the conversation that was left does not reach the one now shown', async () => {
    serve(12, messages(1, 2))
    const pending = deferred()
    vi.mocked(askQuestion).mockReturnValueOnce(pending.promise)
    renderAt('/conversations/12')
    await settle()
    fireEvent.change(box(), { target: { value: 'question 3' } })
    fireEvent.click(askButton())

    serve(13, messages(1, 2))
    fireEvent.click(screen.getByText('go to 13'))
    await settle()
    await act(async () => pending.resolve(answered(3, 'question 3', 'answer 4')))

    expect(texts()).toEqual(['message 1', 'message 2'])
    expect(listMessages).toHaveBeenCalledTimes(2)
  })

  it('under StrictMode a question is sent once and its answer added once', async () => {
    getConversation.mockResolvedValue(meta(12))
    listMessages.mockResolvedValue(messages(1, 2))
    vi.mocked(askQuestion).mockResolvedValueOnce(answered(3, 'question 3', 'answer 4'))
    render(
      <StrictMode>
        <MemoryRouter initialEntries={['/conversations/12']}>
          <Routes>
            <Route path="/conversations/:conversationId" element={<ConversationDetail />} />
          </Routes>
        </MemoryRouter>
      </StrictMode>,
    )
    await settle()

    await askQuestionOnPage('question 3')

    expect(askQuestion).toHaveBeenCalledTimes(1)
    expect(texts()).toEqual(['message 1', 'message 2', 'question 3', 'answer 4'])
  })
})

describe('reading the source of a citation on the detail page', () => {
  const TEXT = 'b [2] then a [1] and [2] again.'
  // Ordinal 1 is marker [2] (first in the text), ordinal 2 is marker [1], ordinal 3 is marker [7],
  // which the text never mentions.
  const CITATIONS = [citation(1, 2), citation(2, 1), citation(3, 7)]

  const span = (ordinal, marker, extra = {}) => ({
    document_id: 7,
    filename: 'report.pdf',
    ordinal,
    marker,
    chunk_index: 0,
    start_offset: 0,
    end_offset: 5,
    page_start: null,
    page_end: null,
    source_version: 1,
    span_sha256: 'a'.repeat(64),
    text: `passage of ordinal ${ordinal}`,
    verified: true,
    ...extra,
  })

  const withAnswer = () => [
    message(1, { content: 'a question' }),
    message(2, { content: TEXT, citations: CITATIONS }),
  ]

  const markers = (container, n) =>
    [...container.querySelectorAll('button[data-citation-marker]')].filter(
      (button) => button.textContent === `[${n}]`,
    )
  const entry = (container, ordinal) =>
    container.querySelector(`button[data-citation-source-ordinal="${ordinal}"]`)
  const signalOf = (call) => vi.mocked(getCitationSpan).mock.calls[call][3].signal
  const panelHeadings = () => screen.queryAllByRole('heading', { name: /^Source( \[\d+\])?$/ })

  beforeEach(() => {
    setToken(tokenFor('a@example.com'))
    vi.mocked(getConversation).mockReset()
    vi.mocked(listMessages).mockReset()
    vi.mocked(askQuestion).mockReset()
    vi.mocked(getCitationSpan).mockReset()
  })

  async function openPage(list = withAnswer()) {
    serve(12, list)
    const view = renderAt('/conversations/12')
    await screen.findByRole('heading', { name: 'Conversation #12' })
    return view
  }

  // The same, for a conversation with more than one load can read (see serveCapped).
  async function openCappedPage(page) {
    serveCapped(12, page)
    const view = renderAt('/conversations/12')
    await screen.findByRole('heading', { name: 'Conversation #12' })
    return view
  }

  describe('opening a citation', () => {
    it('a marker asks for its ORDINAL (not its marker number) with the id of its message', async () => {
      const pending = deferred()
      vi.mocked(getCitationSpan).mockReturnValueOnce(pending.promise)
      const { container } = await openPage()

      fireEvent.click(markers(container, 2)[0]) // "[2]" is ordinal 1
      await settle()

      expect(getCitationSpan).toHaveBeenCalledTimes(1)
      expect(getCitationSpan).toHaveBeenCalledWith(12, 2, 1, { signal: expect.any(AbortSignal) })
      expect(screen.getByText('Loading source text...')).toBeInTheDocument()
      expect(screen.getByRole('heading', { name: 'Source [2]' })).toHaveFocus()
    })

    it('the other marker, and a repeat of the same marker, resolve to the right citation', async () => {
      vi.mocked(getCitationSpan).mockReturnValue(new Promise(() => {}))
      const { container } = await openPage()

      fireEvent.click(markers(container, 1)[0]) // ordinal 2
      fireEvent.click(markers(container, 2)[1]) // the second "[2]" is ordinal 1 again

      expect(vi.mocked(getCitationSpan).mock.calls.map((call) => call.slice(0, 3))).toEqual([
        [12, 2, 2],
        [12, 2, 1],
      ])
    })

    it('a Sources entry that the text never mentions opens it by its own ordinal', async () => {
      vi.mocked(getCitationSpan).mockResolvedValueOnce(span(3, 7))
      const { container } = await openPage()

      fireEvent.click(entry(container, 3))
      await settle()

      expect(getCitationSpan).toHaveBeenCalledWith(12, 2, 3, { signal: expect.any(AbortSignal) })
      expect(screen.getByRole('heading', { name: 'Source [7]' })).toBeInTheDocument()
      expect(screen.getByText('passage of ordinal 3')).toBeInTheDocument()
    })

    it('shows the passage and the file name as plain text under the answer that cited it', async () => {
      vi.mocked(getCitationSpan).mockResolvedValueOnce(
        span(1, 2, { filename: '<b>x</b>.pdf', text: '<img src=x onerror=1> **not bold** [1]', page_start: 3, page_end: 4 }),
      )
      const { container } = await openPage()

      fireEvent.click(markers(container, 2)[0])
      await settle()

      const wrapper = document.getElementById('citation-source-2')
      expect(wrapper).toHaveTextContent('<img src=x onerror=1> **not bold** [1]')
      expect(wrapper).toHaveTextContent('<b>x</b>.pdf')
      expect(wrapper).toHaveTextContent('pages 3\u20134')
      expect(wrapper.querySelector('img, b, strong strong, a')).toBeNull()
      expect(wrapper.closest('div[hidden]')).toBeNull()
      // It sits with the assistant's message, not with the question's.
      expect(screen.getByText('a question').closest('div')).not.toContainElement(wrapper)
    })

    it('makes the page-level request counts what they were: nothing but the span is asked for', async () => {
      vi.mocked(getCitationSpan).mockResolvedValueOnce(span(1, 2))
      const { container } = await openPage()

      fireEvent.click(markers(container, 2)[0])
      await settle()

      expect(getConversation).toHaveBeenCalledTimes(1)
      expect(listMessages).toHaveBeenCalledTimes(1)
      expect(askQuestion).not.toHaveBeenCalled()
    })

    it('choosing the citation that is already open asks for nothing and moves no focus', async () => {
      vi.mocked(getCitationSpan).mockResolvedValueOnce(span(1, 2))
      const { container } = await openPage()

      fireEvent.click(markers(container, 2)[0])
      await settle()
      const focused = document.activeElement
      expect(focused).toBe(screen.getByRole('heading', { name: 'Source [2]' }))
      fireEvent.click(markers(container, 2)[1])
      fireEvent.click(entry(container, 1))
      await settle()

      expect(getCitationSpan).toHaveBeenCalledTimes(1)
      expect(document.activeElement).toBe(focused)
    })

    it('under StrictMode one choice is one request', async () => {
      vi.mocked(getCitationSpan).mockResolvedValue(span(1, 2))
      getConversation.mockResolvedValue(meta(12))
      listMessages.mockResolvedValue(withAnswer())
      const { container } = render(
        <StrictMode>
          <MemoryRouter initialEntries={['/conversations/12']}>
            <Routes>
              <Route path="/conversations/:conversationId" element={<ConversationDetail />} />
            </Routes>
          </MemoryRouter>
        </StrictMode>,
      )
      await screen.findByText('a question')

      fireEvent.click(markers(container, 2)[0])
      await settle()

      expect(getCitationSpan).toHaveBeenCalledTimes(1)
      expect(screen.getByText('passage of ordinal 1')).toBeInTheDocument()
    })
  })

  describe('aria-expanded, aria-controls and the panel', () => {
    it('every button of the open citation is expanded and points at one existing wrapper', async () => {
      vi.mocked(getCitationSpan).mockResolvedValueOnce(span(1, 2))
      const { container } = await openPage()

      fireEvent.click(entry(container, 1))
      await settle()

      const controlling = [...container.querySelectorAll('[aria-controls]')]
      expect(controlling).toHaveLength(3) // "[2]" twice and its Sources entry
      for (const button of controlling) {
        expect(button).toHaveAttribute('aria-expanded', 'true')
        expect(button.getAttribute('aria-controls')).toBe('citation-source-2')
        const target = document.getElementById('citation-source-2')
        expect(target).not.toBeNull()
        expect(target).toHaveTextContent('passage of ordinal 1')
      }
      expect(document.querySelectorAll('#citation-source-2')).toHaveLength(1)
      // The panel was not given the wrapper's id: the wrapper is the only element that has it,
      // and the section inside has an id of its own.
      const section = document.getElementById('citation-source-2').querySelector('section')
      expect(section.id).not.toBe('citation-source-2')
      expect(section.id).not.toBe('')
      // Every other citation stays collapsed and points nowhere.
      for (const other of [markers(container, 1)[0], entry(container, 2), entry(container, 3)]) {
        expect(other).toHaveAttribute('aria-expanded', 'false')
        expect(other).not.toHaveAttribute('aria-controls')
      }
    })

    it('points at the wrapper while loading, and after a failure', async () => {
      vi.mocked(getCitationSpan).mockRejectedValueOnce(new ApiError('x', 0, { kind: 'network' }))
      const { container } = await openPage()

      fireEvent.click(markers(container, 2)[0])
      expect(document.getElementById('citation-source-2')).not.toBeNull()
      expect(markers(container, 2)[0]).toHaveAttribute('aria-controls', 'citation-source-2')

      await settle()

      expect(document.getElementById('citation-source-2')).not.toBeNull()
      expect(markers(container, 2)[0]).toHaveAttribute('aria-controls', 'citation-source-2')
    })

    it('once closed, nothing is expanded and no id is left', async () => {
      vi.mocked(getCitationSpan).mockResolvedValueOnce(span(1, 2))
      const { container } = await openPage()
      fireEvent.click(markers(container, 2)[0])
      await settle()

      fireEvent.click(screen.getByRole('button', { name: 'Close' }))

      expect(container.querySelector('[aria-controls]')).toBeNull()
      expect(container.querySelector('[aria-expanded="true"]')).toBeNull()
      expect(document.getElementById('citation-source-2')).toBeNull()
    })
  })

  describe('failures', () => {
    const cases = [
      ['unauthorized', false],
      ['not_found', false],
      ['source_unavailable', false],
      ['source_changed', false],
      ['document_unavailable', false],
      ['citation_integrity_error', false],
      ['timeout', false],
      ['rate_limited', true],
      ['network', true],
      ['unknown', true],
    ]

    it.each(cases)('%s: shows the safe text, and Retry is %s', async (kind, retryable) => {
      const error = new ApiError('SECRET text from the server', 0, { kind })
      vi.mocked(getCitationSpan).mockRejectedValueOnce(error)
      const { container } = await openPage()

      fireEvent.click(markers(container, 2)[0])
      await settle()

      const { message: shown } = describeSpanFailure(error)
      expect(shown).not.toBe('')
      expect(screen.getByText(shown)).toBeInTheDocument()
      expect(container.textContent).not.toContain('SECRET')
      expect(!!screen.queryByRole('button', { name: 'Retry' })).toBe(retryable)
      expect(screen.getByRole('button', { name: 'Close' })).toBeInTheDocument()
      // A failed source never turns the page into "not found" or hides the conversation.
      expect(screen.getByRole('heading', { name: 'Conversation #12' })).toBeInTheDocument()
      expect(screen.getByText('a question')).toBeInTheDocument()
    })

    it('a 404 for the source is a message in the panel, not the not-found page', async () => {
      vi.mocked(getCitationSpan).mockRejectedValueOnce(notFound())
      const { container } = await openPage()

      fireEvent.click(markers(container, 2)[0])
      await settle()

      expect(screen.queryByRole('heading', { name: 'Conversation not found' })).not.toBeInTheDocument()
      expect(screen.getByRole('heading', { name: 'Source [2]' })).toBeInTheDocument()
    })

    it('a body that is not the span that was asked for is an unexpected failure', async () => {
      vi.mocked(getCitationSpan).mockResolvedValueOnce(span(2, 2)) // the wrong ordinal
      const { container } = await openPage()

      fireEvent.click(markers(container, 2)[0])
      await settle()

      expect(screen.queryByText('passage of ordinal 2')).not.toBeInTheDocument()
      expect(screen.getByText(describeSpanFailure(null).message)).toBeInTheDocument()
    })

    it('Retry asks again for the same message and ordinal, and never asks a question or reloads', async () => {
      vi.mocked(getCitationSpan)
        .mockRejectedValueOnce(new ApiError('x', 0, { kind: 'network' }))
        .mockResolvedValueOnce(span(1, 2))
      const { container } = await openPage()
      fireEvent.click(markers(container, 2)[0])
      await settle()

      fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
      await settle()

      expect(getCitationSpan).toHaveBeenCalledTimes(2)
      expect(vi.mocked(getCitationSpan).mock.calls.map((call) => call.slice(0, 3))).toEqual([
        [12, 2, 1],
        [12, 2, 1],
      ])
      expect(screen.getByText('passage of ordinal 1')).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument()
      expect(askQuestion).not.toHaveBeenCalled()
      expect(getConversation).toHaveBeenCalledTimes(1)
      expect(listMessages).toHaveBeenCalledTimes(1)
    })

    it('nothing is retried by itself', async () => {
      vi.useFakeTimers()
      try {
        vi.mocked(getCitationSpan).mockRejectedValue(new ApiError('x', 0, { kind: 'rate_limited' }))
        serve(12, withAnswer())
        const { container } = renderAt('/conversations/12')
        await act(async () => {})
        fireEvent.click(markers(container, 2)[0])
        await act(async () => {})

        await act(async () => {
          vi.advanceTimersByTime(600000)
        })

        expect(getCitationSpan).toHaveBeenCalledTimes(1)
      } finally {
        vi.useRealTimers()
      }
    })
  })

  describe('closing', () => {
    it('Close ends the request and gives focus back to the marker that opened it', async () => {
      vi.mocked(getCitationSpan).mockReturnValueOnce(new Promise(() => {}))
      const { container } = await openPage()
      const trigger = markers(container, 2)[1]
      fireEvent.click(trigger)
      await settle()

      fireEvent.click(screen.getByRole('button', { name: 'Close' }))

      expect(signalOf(0).aborted).toBe(true)
      expect(panelHeadings()).toHaveLength(0)
      expect(trigger).toHaveFocus()
    })

    it('Escape inside the panel closes it', async () => {
      vi.mocked(getCitationSpan).mockResolvedValueOnce(span(1, 2))
      const { container } = await openPage()
      const trigger = entry(container, 1)
      fireEvent.click(trigger)
      await settle()

      fireEvent.keyDown(screen.getByRole('heading', { name: 'Source [2]' }), { key: 'Escape' })

      expect(panelHeadings()).toHaveLength(0)
      expect(trigger).toHaveFocus()
    })

    it('Escape pressed outside the panel does nothing', async () => {
      vi.mocked(getCitationSpan).mockResolvedValueOnce(span(1, 2))
      const { container } = await openPage()
      fireEvent.click(markers(container, 2)[0])
      await settle()

      fireEvent.keyDown(screen.getByText('a question'), { key: 'Escape' })

      expect(panelHeadings()).toHaveLength(1)
    })

    it('opening it again asks again (nothing is cached)', async () => {
      vi.mocked(getCitationSpan).mockResolvedValue(span(1, 2))
      const { container } = await openPage()

      fireEvent.click(markers(container, 2)[0])
      await settle()
      fireEvent.click(screen.getByRole('button', { name: 'Close' }))
      fireEvent.click(markers(container, 2)[0])
      await settle()

      expect(getCitationSpan).toHaveBeenCalledTimes(2)
    })
  })

  describe('switching', () => {
    it('another citation of the same answer replaces the panel, cancels the first request and ignores its late answer', async () => {
      const first = deferred()
      vi.mocked(getCitationSpan).mockReturnValueOnce(first.promise).mockResolvedValueOnce(span(2, 1))
      const { container } = await openPage()

      fireEvent.click(markers(container, 2)[0])
      await settle()
      screen.getByRole('button', { name: 'Close' }).focus() // focus is somewhere else in the panel
      fireEvent.click(markers(container, 1)[0])
      await settle()

      expect(signalOf(0).aborted).toBe(true)
      expect(signalOf(1).aborted).toBe(false)
      expect(panelHeadings().map((heading) => heading.textContent)).toEqual(['Source [1]'])
      expect(screen.getByRole('heading', { name: 'Source [1]' })).toHaveFocus()

      await act(async () => {
        first.resolve(span(1, 2))
      })

      expect(screen.queryByText('passage of ordinal 1')).not.toBeInTheDocument()
      expect(screen.getByText('passage of ordinal 2')).toBeInTheDocument()
    })

    it('a citation of another message moves the single panel there', async () => {
      vi.mocked(getCitationSpan).mockImplementation((cid, mid, ordinal) =>
        Promise.resolve(span(ordinal, mid === 2 ? 2 : 1, { text: `message ${mid} ordinal ${ordinal}` })),
      )
      const { container } = await openPage([
        message(1, { content: 'a question' }),
        message(2, { content: TEXT, citations: CITATIONS }),
        message(3, { content: 'another question' }),
        message(4, { content: 'second answer [1].', citations: [citation(1, 1)] }),
      ])

      fireEvent.click(markers(container, 2)[0])
      await settle()
      expect(document.getElementById('citation-source-2')).toHaveTextContent('message 2 ordinal 1')

      const secondAnswer = [...container.querySelectorAll('button[data-citation-marker]')].find((button) =>
        button.closest('p').textContent.startsWith('second answer'),
      )
      fireEvent.click(secondAnswer)
      await settle()

      expect(getCitationSpan).toHaveBeenLastCalledWith(12, 4, 1, { signal: expect.any(AbortSignal) })
      expect(document.getElementById('citation-source-2')).toBeNull()
      expect(document.getElementById('citation-source-4')).toHaveTextContent('message 4 ordinal 1')
      expect(panelHeadings()).toHaveLength(1)
      expect(container.querySelectorAll('[aria-expanded="true"]')).toHaveLength(2) // marker and entry
      for (const button of container.querySelectorAll('[aria-expanded="true"]')) {
        expect(button.getAttribute('aria-controls')).toBe('citation-source-4')
      }
      // Citation 1 of message 2 is collapsed again, even though it has the same ordinal.
      expect(markers(container, 2)[0]).toHaveAttribute('aria-expanded', 'false')
    })
  })

  describe('reloading and changing conversation', () => {
    it('Reload cancels the request, clears the selection and ignores the late answer', async () => {
      const pending = deferred()
      vi.mocked(getCitationSpan).mockReturnValueOnce(pending.promise)
      const { container } = await openPage()
      fireEvent.click(markers(container, 2)[0])
      await settle()

      serve(12, withAnswer())
      fireEvent.click(screen.getByRole('button', { name: 'Reload' }))
      expect(signalOf(0).aborted).toBe(true)
      await screen.findByText('a question')
      await act(async () => {
        pending.resolve(span(1, 2))
      })

      expect(panelHeadings()).toHaveLength(0)
      expect(screen.queryByText('passage of ordinal 1')).not.toBeInTheDocument()
      expect(container.querySelector('[aria-controls]')).toBeNull()
      expect(container.querySelector('[aria-expanded="true"]')).toBeNull()
      expect(document.getElementById('citation-source-2')).toBeNull()
      expect(getCitationSpan).toHaveBeenCalledTimes(1)
    })

    it('after a Reload the same citation is a new request, not a no-op', async () => {
      vi.mocked(getCitationSpan).mockResolvedValue(span(1, 2))
      const { container } = await openPage()
      fireEvent.click(markers(container, 2)[0])
      await settle()

      serve(12, withAnswer())
      fireEvent.click(screen.getByRole('button', { name: 'Reload' }))
      await screen.findByText('a question')
      fireEvent.click(markers(container, 2)[0])
      await settle()

      expect(getCitationSpan).toHaveBeenCalledTimes(2)
      expect(screen.getByText('passage of ordinal 1')).toBeInTheDocument()
    })

    it('moving to another conversation cancels the request and the late answer never shows there', async () => {
      const pending = deferred()
      vi.mocked(getCitationSpan).mockReturnValueOnce(pending.promise)
      const { container } = await openPage()
      fireEvent.click(markers(container, 2)[0])
      await settle()

      serve(13, [
        message(1, { content: 'other question' }),
        message(2, { content: 'other answer [1]', citations: [citation(1, 1)] }),
      ])
      fireEvent.click(screen.getByRole('link', { name: 'go to 13' }))
      await screen.findByText('other question')

      expect(signalOf(0).aborted).toBe(true)
      expect(panelHeadings()).toHaveLength(0)

      await act(async () => {
        pending.resolve(span(1, 2))
      })

      expect(screen.queryByText('passage of ordinal 1')).not.toBeInTheDocument()
      expect(panelHeadings()).toHaveLength(0)
      expect(container.querySelector('[aria-expanded="true"]')).toBeNull()
      expect(getCitationSpan).toHaveBeenCalledTimes(1)
    })

    it('going back to the first conversation finds nothing open, and choosing again is a new request', async () => {
      vi.mocked(getCitationSpan).mockResolvedValue(span(1, 2))
      const { container } = await openPage()
      fireEvent.click(markers(container, 2)[0])
      await settle()

      serve(13, [message(1, { content: 'other question' })])
      fireEvent.click(screen.getByRole('link', { name: 'go to 13' }))
      await screen.findByText('other question')
      serve(12, withAnswer())
      fireEvent.click(screen.getByRole('link', { name: 'go to 12' }))
      await screen.findByText('a question')

      expect(panelHeadings()).toHaveLength(0)
      expect(container.querySelector('[aria-expanded="true"]')).toBeNull()

      fireEvent.click(markers(container, 2)[0])
      await settle()

      expect(getCitationSpan).toHaveBeenCalledTimes(2)
      expect(screen.getByText('passage of ordinal 1')).toBeInTheDocument()
    })

    it('a conversation that turns out not to exist (the ask answers 404) ends a request that is still pending', async () => {
      const pending = deferred()
      vi.mocked(getCitationSpan).mockReturnValueOnce(pending.promise)
      vi.mocked(askQuestion).mockRejectedValueOnce(
        new ApiError('Not found', 404, { kind: 'not_found', detail: 'Not found' }),
      )
      const { container } = await openPage()
      fireEvent.click(markers(container, 2)[0])
      await settle()
      expect(signalOf(0).aborted).toBe(false)

      fireEvent.change(screen.getByLabelText('Your question'), { target: { value: 'question 3' } })
      fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
      await settle()

      expect(screen.getByRole('heading', { name: 'Conversation not found' })).toBeInTheDocument()
      expect(signalOf(0).aborted).toBe(true)
      expect(panelHeadings()).toHaveLength(0)
      expect(document.getElementById('citation-source-2')).toBeNull()

      await act(async () => {
        pending.resolve(span(1, 2))
      })

      expect(screen.queryByText('passage of ordinal 1')).not.toBeInTheDocument()
      expect(panelHeadings()).toHaveLength(0)
      expect(document.getElementById('citation-source-2')).toBeNull()
      expect(getCitationSpan).toHaveBeenCalledTimes(1)
    })

    it('a conversation that turns out not to exist ("Load more messages" answers 404) ends a request that is still pending', async () => {
      const pending = deferred()
      vi.mocked(getCitationSpan).mockReturnValueOnce(pending.promise)
      const first = [message(1, { content: 'a question' }), message(2, { content: TEXT, citations: CITATIONS })]
      const { container } = await openCappedPage([...first, ...messages(3, 100)])
      fireEvent.click(markers(container, 2)[0])
      await settle()
      expect(signalOf(0).aborted).toBe(false)

      listMessages.mockRejectedValueOnce(notFound())
      fireEvent.click(screen.getByRole('button', { name: 'Load more messages' }))
      await settle()

      expect(screen.getByRole('heading', { name: 'Conversation not found' })).toBeInTheDocument()
      expect(signalOf(0).aborted).toBe(true)
      expect(panelHeadings()).toHaveLength(0)
      expect(document.getElementById('citation-source-2')).toBeNull()

      await act(async () => {
        pending.resolve(span(1, 2))
      })

      expect(screen.queryByText('passage of ordinal 1')).not.toBeInTheDocument()
      expect(panelHeadings()).toHaveLength(0)
      expect(document.getElementById('citation-source-2')).toBeNull()
      expect(getCitationSpan).toHaveBeenCalledTimes(1)
    })

    it('another failure of "Load more messages" (not a 404) keeps the open source', async () => {
      vi.mocked(getCitationSpan).mockResolvedValueOnce(span(1, 2))
      const first = [message(1, { content: 'a question' }), message(2, { content: TEXT, citations: CITATIONS })]
      const { container } = await openCappedPage([...first, ...messages(3, 100)])
      fireEvent.click(markers(container, 2)[0])
      await settle()

      listMessages.mockRejectedValueOnce(network())
      fireEvent.click(screen.getByRole('button', { name: 'Load more messages' }))
      await settle()

      expect(screen.getByText('passage of ordinal 1')).toBeInTheDocument()
      expect(panelHeadings()).toHaveLength(1)
    })

    it('leaving the page cancels the request', async () => {
      vi.mocked(getCitationSpan).mockReturnValueOnce(new Promise(() => {}))
      const { container, unmount } = await openPage()
      fireEvent.click(markers(container, 2)[0])
      await settle()

      unmount()

      expect(signalOf(0).aborted).toBe(true)
    })
  })

  describe('the rest of the page while a source is open', () => {
    it('a new answer is appended and the open source stays open', async () => {
      vi.mocked(getCitationSpan).mockResolvedValueOnce(span(1, 2))
      const { container } = await openPage()
      fireEvent.click(markers(container, 2)[0])
      await settle()

      vi.mocked(askQuestion).mockResolvedValueOnce({
        status: 'answered',
        replayed: false,
        conversation_id: 12,
        user_message: message(3, { content: 'question 3' }),
        assistant_message: message(4, { content: 'answer 4 [1]', citations: [citation(1, 1)] }),
      })
      fireEvent.change(screen.getByLabelText('Your question'), { target: { value: 'question 3' } })
      fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
      await settle()

      expect(screen.getByText('question 3')).toBeInTheDocument()
      expect(screen.getByText('passage of ordinal 1')).toBeInTheDocument()
      expect(document.getElementById('citation-source-2')).not.toBeNull()
      expect(getCitationSpan).toHaveBeenCalledTimes(1)
      // The new answer has its own, collapsed, buttons.
      const fresh = [...container.querySelectorAll('button[data-citation-marker]')].find((button) =>
        button.closest('p').textContent.startsWith('answer 4'),
      )
      expect(fresh).toHaveAttribute('aria-expanded', 'false')
    })

    it('"Load more messages" keeps the open source', async () => {
      vi.mocked(getCitationSpan).mockResolvedValueOnce(span(1, 2))
      const first = [message(1, { content: 'a question' }), message(2, { content: TEXT, citations: CITATIONS })]
      const { container } = await openCappedPage([...first, ...messages(3, 100)])
      fireEvent.click(markers(container, 2)[0])
      await settle()

      listMessages.mockResolvedValueOnce(messages(100, 109))
      fireEvent.click(screen.getByRole('button', { name: 'Load more messages' }))
      await settle()

      expect(screen.getByText('message 109')).toBeInTheDocument()
      expect(screen.getByText('passage of ordinal 1')).toBeInTheDocument()
      expect(getCitationSpan).toHaveBeenCalledTimes(1)
    })

    it('questions never get buttons, and an answer without citations makes none', async () => {
      const { container } = await openPage([
        message(1, { content: 'Is [1] true?', citations: [citation(1, 1)] }),
        message(2, { content: 'plain answer' }),
      ])

      expect(container.querySelector('button[data-citation-marker]')).toBeNull()
      expect(screen.queryByRole('button', { name: /show source/i })).not.toBeInTheDocument()
      expect(getCitationSpan).not.toHaveBeenCalled()
    })
  })
})

// Opening a conversation reads its history page by page (loadMessageHistory).
describe('the conversation detail page with a long history', () => {
  beforeEach(() => {
    vi.mocked(getConversation).mockReset()
    vi.mocked(listMessages).mockReset()
    vi.mocked(askQuestion).mockReset()
    vi.mocked(getCitationSpan).mockReset()
    sessionStorage.clear()
    // The question box keeps its draft for the owner named in the token.
    setToken(`header.${btoa(JSON.stringify({ sub: 'reader@example.com' }))}.signature`)
  })

  const shown = () =>
    screen.queryAllByText(/^(message|question|answer) \d+$/).map((node) => node.textContent)

  const pair = (userId) => ({
    status: 'answered',
    replayed: false,
    conversation_id: 12,
    user_message: message(userId, { content: `question ${userId}` }),
    assistant_message: message(userId + 1, { content: `answer ${userId + 1}` }),
  })

  async function ask(text) {
    fireEvent.change(screen.getByLabelText('Your question'), { target: { value: text } })
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
    await settle()
  }

  const reload = () => fireEvent.click(screen.getByRole('button', { name: 'Reload' }))

  it('reads every page and shows the whole conversation, oldest first', async () => {
    serveAll(12, messages(1, 250))

    renderAt('/conversations/12')
    await settle()

    expect(offsets()).toEqual([0, 99, 198])
    expect(shown()).toEqual(messages(1, 250).map((item) => item.content))
    expect(screen.queryByRole('button', { name: 'Load more messages' })).not.toBeInTheDocument()
    expect(screen.queryByText(/Newer messages are not loaded yet/)).not.toBeInTheDocument()
    expect(getConversation).toHaveBeenCalledTimes(1)
  })

  it('shows nothing of the history until the last page has arrived', async () => {
    const second = deferred()
    getConversation.mockResolvedValueOnce(meta(12))
    listMessages.mockResolvedValueOnce(messages(1, 100)).mockReturnValueOnce(second.promise)
    renderAt('/conversations/12')
    await settle()

    expect(screen.getByText('Loading conversation...')).toBeInTheDocument()
    expect(shown()).toEqual([])

    await act(async () => {
      second.resolve(messages(100, 120))
    })

    expect(shown()).toHaveLength(120)
  })

  it('a failed later page shows the error and none of the history; Reload starts from the beginning', async () => {
    getConversation.mockResolvedValueOnce(meta(12))
    listMessages.mockResolvedValueOnce(messages(1, 100)).mockRejectedValueOnce(network())
    renderAt('/conversations/12')
    await settle()

    expect(screen.getByText('Unable to connect to the server.')).toBeInTheDocument()
    expect(shown()).toEqual([])
    expect(screen.queryByRole('button', { name: 'Load more messages' })).not.toBeInTheDocument()

    serveAll(12, messages(1, 120))
    reload()
    await settle()

    expect(offsets()).toEqual([0, 99, 0, 99])
    expect(shown()).toHaveLength(120)
  })

  it('a 404 on a later page of the first load shows "not found"', async () => {
    getConversation.mockResolvedValueOnce(meta(12))
    listMessages.mockResolvedValueOnce(messages(1, 100)).mockRejectedValueOnce(notFound())

    renderAt('/conversations/12')
    await settle()

    expect(screen.getByRole('heading', { name: 'Conversation not found' })).toBeInTheDocument()
    expect(shown()).toEqual([])
  })

  it('a cancelled later page shows no error and no partial history', async () => {
    getConversation.mockResolvedValueOnce(meta(12))
    listMessages.mockResolvedValueOnce(messages(1, 100)).mockRejectedValueOnce(aborted())

    renderAt('/conversations/12')
    await settle()

    expect(screen.queryByText('Request cancelled.')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Reload' })).not.toBeInTheDocument()
    expect(shown()).toEqual([])
  })

  it('a citation on a later page is kept and opens its source', async () => {
    const all = [
      ...messages(1, 149),
      message(150, { content: 'late answer [1]', citations: [citation(1, 1)] }),
    ]
    serveAll(12, all)
    getCitationSpan.mockReturnValueOnce(new Promise(() => {}))
    renderAt('/conversations/12')
    await settle()

    fireEvent.click(document.querySelector('button[data-citation-marker]'))

    expect(getCitationSpan.mock.calls[0].slice(0, 3)).toEqual([12, 150, 1])
  })

  it('an answer in a conversation longer than one page is appended and stays on screen', async () => {
    serveAll(12, messages(1, 150))
    askQuestion.mockResolvedValueOnce(pair(151))
    renderAt('/conversations/12')
    await settle()

    await ask('question 151')

    expect(shown().slice(-3)).toEqual(['message 150', 'question 151', 'answer 152'])
    expect(listMessages).toHaveBeenCalledTimes(2) // the first load only: nothing was reloaded
  })

  it('leaving for another conversation stops the old history and shows nothing of it', async () => {
    const second = deferred()
    getConversation.mockImplementation((id) => Promise.resolve(meta(id)))
    listMessages.mockImplementation((id, skip) => {
      if (id === 13) {
        return Promise.resolve([message(1, { content: 'text of 13' })])
      }

      return skip === 0 ? Promise.resolve(messages(1, 100)) : second.promise
    })
    renderAt('/conversations/12')
    await settle()

    fireEvent.click(screen.getByRole('link', { name: 'go to 13' }))
    await settle()
    await act(async () => {
      second.resolve(messages(100, 199)) // a full page: a live load would ask for a third
    })

    expect(listMessages.mock.calls.filter(([id]) => id === 12)).toHaveLength(2)
    expect(screen.getByText('text of 13')).toBeInTheDocument()
    expect(shown()).toEqual([])
  })

  it('leaving the page during a reload stops asking for pages', async () => {
    serve(12, messages(1, 2))
    const view = renderAt('/conversations/12')
    await settle()
    const first = deferred()
    getConversation.mockResolvedValueOnce(meta(12))
    listMessages.mockReturnValueOnce(first.promise)
    reload()

    view.unmount()
    await act(async () => {
      first.resolve(messages(1, 100))
    })

    expect(listMessages).toHaveBeenCalledTimes(2)
  })

  it('a newer reload replaces an older one, which asks for no further page', async () => {
    serve(12, messages(1, 2))
    const answer = deferred()
    askQuestion.mockReturnValueOnce(answer.promise)
    renderAt('/conversations/12')
    await settle()
    await ask('question 3')
    const older = deferred()
    getConversation.mockResolvedValueOnce(meta(12))
    listMessages.mockReturnValueOnce(older.promise)
    reload()

    // The answer arrives while the page is reloading, so the page loads the history again.
    getConversation.mockResolvedValueOnce(meta(12))
    listMessages.mockResolvedValueOnce(messages(1, 4))
    await act(async () => {
      answer.resolve(pair(3))
    })
    await act(async () => {
      older.resolve(messages(1, 100))
    })

    expect(listMessages).toHaveBeenCalledTimes(3)
    expect(shown()).toEqual(['message 1', 'message 2', 'message 3', 'message 4'])
  })

  it('a reload that finishes after the conversation turned out to be gone does not bring it back', async () => {
    serve(12, messages(1, 2))
    const answer = deferred()
    askQuestion.mockReturnValueOnce(answer.promise)
    renderAt('/conversations/12')
    await settle()
    await ask('question 3')
    const late = deferred()
    getConversation.mockResolvedValueOnce(meta(12))
    listMessages.mockReturnValueOnce(late.promise)
    reload()

    await act(async () => {
      answer.reject(new ApiError('Not found', 404, { kind: 'not_found', detail: 'Not found' }))
    })
    await act(async () => {
      late.resolve(messages(1, 100))
    })

    expect(screen.getByRole('heading', { name: 'Conversation not found' })).toBeInTheDocument()
    expect(listMessages).toHaveBeenCalledTimes(2)
    expect(shown()).toEqual([])
  })

  it('after a reload, another conversation still loads, and a late answer for the first stays out', async () => {
    const titled = (id, text) => [message(1, { content: `${text} of ${id}` })]
    serve(12, titled(12, 'first load'))
    renderAt('/conversations/12')
    await settle()
    serve(12, titled(12, 'reloaded text'))
    reload()
    await settle()
    expect(screen.getByText('reloaded text of 12')).toBeInTheDocument()
    // A second reload of 12 is still on its way when the user leaves.
    const late = deferred()
    getConversation.mockResolvedValueOnce(meta(12))
    listMessages.mockReturnValueOnce(late.promise)
    reload()

    const later = '2026-02-02T12:00:00Z'
    getConversation.mockResolvedValueOnce({ ...meta(13), created_at: later, updated_at: later })
    listMessages.mockResolvedValueOnce(titled(13, 'text'))
    fireEvent.click(screen.getByRole('link', { name: 'go to 13' }))
    await settle()
    await act(async () => {
      late.resolve(titled(12, 'late text'))
    })

    expect(getConversation).toHaveBeenLastCalledWith(13)
    expect(listMessages).toHaveBeenLastCalledWith(13, 0, 100)
    expect(screen.getByRole('heading', { name: 'Conversation #13' })).toBeInTheDocument()
    const when = new Date(later).toLocaleString()
    expect(screen.getByText(`Started ${when}, updated ${when}`)).toBeInTheDocument()
    expect(screen.getByText('text of 13')).toBeInTheDocument()
    expect(screen.queryByText(/of 12$/)).not.toBeInTheDocument()
  })

  it('under StrictMode only the live run reads further pages', async () => {
    serveAll(12, messages(1, 150))

    render(
      <StrictMode>
        <MemoryRouter initialEntries={['/conversations/12']}>
          <Routes>
            <Route path="/conversations/:conversationId" element={<ConversationDetail />} />
          </Routes>
        </MemoryRouter>
      </StrictMode>,
    )
    await settle()

    expect(offsets()).toEqual([0, 0, 99])
    expect(shown()).toHaveLength(150)
  })
})

// Shared by the two blocks below: reloading without losing the page, and scrolling.
const resetPage = () => {
  vi.mocked(getConversation).mockReset()
  vi.mocked(listMessages).mockReset()
  vi.mocked(askQuestion).mockReset()
  vi.mocked(getCitationSpan).mockReset()
  sessionStorage.clear()
  setToken(`header.${btoa(JSON.stringify({ sub: 'reader@example.com' }))}.signature`)
}
// What the thread shows (the question box, which can hold the same text, is left out).
const storedTexts = () =>
  screen
    .queryAllByText(/^(message|question|answer) \d+$/, { ignore: 'textarea' })
    .map((node) => node.textContent)
const contentsOf = (list) => list.map((item) => item.content)
const pressReload = () => fireEvent.click(screen.getByRole('button', { name: 'Reload' }))
const questionBox = () => screen.getByLabelText('Your question')
const pendingBlock = () => document.querySelector('[data-pending-question]')
const storedPair = (userId, question = `question ${userId}`) => ({
  status: 'answered',
  replayed: false,
  conversation_id: 12,
  user_message: message(userId, { content: question }),
  assistant_message: message(userId + 1, { content: `answer ${userId + 1}` }),
})
const withPair = (list, response) => [...list, response.user_message, response.assistant_message]

async function send(text) {
  fireEvent.change(questionBox(), { target: { value: text } })
  fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
  await settle()
}

async function open(list) {
  serve(12, list)
  const view = renderAt('/conversations/12')
  await settle()
  return view
}

// The next load of conversation 12, answered only when the test says so.
function holdNextLoad() {
  const list = deferred()
  getConversation.mockResolvedValueOnce(meta(12))
  listMessages.mockReturnValueOnce(list.promise)
  return list
}

describe('reloading the detail page without losing what it shows', () => {
  beforeEach(resetPage)

  it('keeps the messages and the question box until the new history has arrived', async () => {
    await open(messages(1, 2))
    fireEvent.change(questionBox(), { target: { value: 'half typed' } })
    const next = holdNextLoad()

    pressReload()
    await settle()

    expect(storedTexts()).toEqual(contentsOf(messages(1, 2)))
    expect(screen.getByRole('heading', { name: 'Conversation #12' })).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('Reloading the conversation...')
    expect(screen.queryByText('Loading conversation...')).not.toBeInTheDocument()
    expect(screen.queryByText('No messages yet.')).not.toBeInTheDocument()
    expect(questionBox()).toBeVisible()
    expect(questionBox()).toHaveValue('half typed')

    await act(async () => next.resolve(messages(1, 4)))

    expect(storedTexts()).toEqual(contentsOf(messages(1, 4)))
    expect(screen.queryByText('Reloading the conversation...')).not.toBeInTheDocument()
  })

  it('keeps the messages when the reload fails, says so, and a later reload clears the message', async () => {
    await open(messages(1, 2))
    getConversation.mockResolvedValueOnce(meta(12))
    listMessages.mockRejectedValueOnce(network())

    pressReload()
    await settle()

    expect(storedTexts()).toEqual(contentsOf(messages(1, 2)))
    expect(screen.getByRole('alert')).toHaveTextContent(
      'Could not reload the conversation. Unable to connect to the server. The messages shown may be out of date.',
    )
    expect(questionBox()).toBeVisible()

    serve(12, messages(1, 4))
    pressReload()
    await settle()

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(storedTexts()).toEqual(contentsOf(messages(1, 4)))
  })

  it('keeps the messages when only the conversation details fail to reload', async () => {
    await open(messages(1, 2))
    getConversation.mockRejectedValueOnce(network())
    listMessages.mockResolvedValueOnce(messages(1, 4))

    pressReload()
    await settle()

    expect(storedTexts()).toEqual(contentsOf(messages(1, 2)))
    expect(screen.getByRole('alert')).toHaveTextContent('Could not reload the conversation.')
  })

  it('keeps the whole old history when a later page of the reload fails', async () => {
    serveAll(12, messages(1, 150))
    renderAt('/conversations/12')
    await settle()
    listMessages.mockReset()
    listMessages.mockResolvedValueOnce(messages(1, 100)).mockRejectedValueOnce(network())

    pressReload()
    await settle()

    expect(storedTexts()).toEqual(contentsOf(messages(1, 150)))
    expect(screen.getByRole('alert')).toHaveTextContent('Could not reload the conversation.')
  })

  it('replaces the page with "not found" and closes the open source when the conversation is gone', async () => {
    getCitationSpan.mockReturnValueOnce(deferred().promise)
    await open([message(2, { content: 'cited [1]', citations: [citation(1, 1)] })])
    const next = deferred()
    getConversation.mockReturnValueOnce(next.promise)
    listMessages.mockResolvedValueOnce([])

    pressReload()
    // A source opened while the old messages are still on screen.
    fireEvent.click(document.querySelector('button[data-citation-source-ordinal="1"]'))
    await settle()
    const { signal } = vi.mocked(getCitationSpan).mock.calls[0][3]
    expect(signal.aborted).toBe(false)

    await act(async () => next.reject(notFound()))

    expect(screen.getByRole('heading', { name: 'Conversation not found' })).toBeInTheDocument()
    expect(signal.aborted).toBe(true)
  })

  it('keeps the messages and shows no error when the reload is cancelled', async () => {
    await open(messages(1, 2))
    getConversation.mockRejectedValueOnce(aborted())
    listMessages.mockRejectedValueOnce(aborted())

    pressReload()
    await settle()

    expect(storedTexts()).toEqual(contentsOf(messages(1, 2)))
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.queryByText('Reloading the conversation...')).not.toBeInTheDocument()
  })

  it.each([
    ['answers', (older) => older.resolve(messages(1, 3))],
    ['fails', (older) => older.reject(network())],
  ])('ignores an older reload that %s after a newer one has finished', async (_, finishOlder) => {
    await open(messages(1, 2))
    const older = holdNextLoad()
    pressReload()
    await settle()
    serve(12, messages(1, 4))
    pressReload()
    await settle()

    await act(async () => finishOlder(older))

    expect(storedTexts()).toEqual(contentsOf(messages(1, 4)))
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('disables "Load more" while reloading, ignores its older answer, and enables it after a failure', async () => {
    serveCapped(12)
    renderAt('/conversations/12')
    await settle()
    const more = deferred()
    listMessages.mockReturnValueOnce(more.promise)
    fireEvent.click(screen.getByRole('button', { name: 'Load more messages' }))
    const next = holdNextLoad()

    pressReload()
    await settle()
    expect(screen.getByRole('button', { name: 'Load more messages' })).toBeDisabled()

    await act(async () => {
      more.resolve(messages(991, 992))
      next.reject(network())
    })

    expect(storedTexts()).toEqual(contentsOf(messages(1, 99)))
    expect(screen.getByRole('button', { name: 'Load more messages' })).toBeEnabled()
  })

  it('does not lose an answer that arrives while an older reload is still on its way', async () => {
    await open(messages(1, 2))
    const response = storedPair(3)
    const answer = deferred()
    askQuestion.mockReturnValueOnce(answer.promise)
    await send('question 3')
    const stale = holdNextLoad()
    pressReload()
    await settle()
    const fresh = holdNextLoad()

    await act(async () => answer.resolve(response))
    expect(storedTexts()).toEqual(['message 1', 'message 2', 'question 3', 'answer 4'])

    // The reload that read the messages before the answer was stored must not remove it.
    await act(async () => stale.resolve(messages(1, 2)))
    expect(storedTexts()).toEqual(['message 1', 'message 2', 'question 3', 'answer 4'])
    expect(screen.getByRole('status')).toHaveTextContent('Reloading the conversation...')

    await act(async () => fresh.resolve(withPair(messages(1, 2), response)))
    expect(storedTexts()).toEqual(['message 1', 'message 2', 'question 3', 'answer 4'])
    expect(screen.queryByText('Reloading the conversation...')).not.toBeInTheDocument()
    expect(getConversation).toHaveBeenCalledTimes(3)
  })
})

describe('a question that is waiting for its answer', () => {
  beforeEach(resetPage)

  async function askAndWait(list, text) {
    await open(list)
    const answer = deferred()
    askQuestion.mockReturnValueOnce(answer.promise)
    await send(text)
    return answer
  }

  it('is shown after the messages while it waits, and once when it is answered', async () => {
    const answer = await askAndWait(messages(1, 2), 'question 3')

    expect(pendingBlock()).toHaveTextContent('Waiting for an answer')
    expect(pendingBlock()).toHaveTextContent('question 3')
    expect(storedTexts()).toEqual(['message 1', 'message 2', 'question 3'])

    await act(async () => answer.resolve(storedPair(3)))

    expect(pendingBlock()).toBeNull()
    expect(storedTexts()).toEqual(['message 1', 'message 2', 'question 3', 'answer 4'])
    expect(listMessages).toHaveBeenCalledTimes(1)
  })

  it('takes the place of "No messages yet."', async () => {
    await askAndWait([], 'question 1')

    expect(pendingBlock()).not.toBeNull()
    expect(screen.queryByText('No messages yet.')).not.toBeInTheDocument()
  })

  it.each([
    ['fails', (answer) => answer.reject(network())],
    [
      'has no answer',
      (answer) =>
        answer.resolve({ status: 'no_answer', replayed: false, conversation_id: 12, detail: 'Nothing found' }),
    ],
  ])('leaves the messages when the request %s, and the text stays in the box', async (_, finish) => {
    const answer = await askAndWait(messages(1, 2), 'question 3')

    await act(async () => finish(answer))

    expect(pendingBlock()).toBeNull()
    expect(questionBox()).toHaveValue('question 3')
    expect(askQuestion).toHaveBeenCalledTimes(1)
  })

  it('stays, exactly once, through a reload that does not have it yet', async () => {
    const answer = await askAndWait(messages(1, 2), 'question 3')
    const next = holdNextLoad()

    pressReload()
    await settle()
    expect(storedTexts()).toEqual(['message 1', 'message 2', 'question 3'])

    await act(async () => next.resolve(messages(1, 2)))
    expect(storedTexts()).toEqual(['message 1', 'message 2', 'question 3'])
    expect(pendingBlock()).not.toBeNull()
    expect(questionBox()).toHaveValue('question 3')
    expect(askQuestion).toHaveBeenCalledTimes(1)

    await act(async () => answer.resolve(storedPair(3)))
    expect(storedTexts()).toEqual(['message 1', 'message 2', 'question 3', 'answer 4'])
  })

  it('stays when the reload fails', async () => {
    await askAndWait(messages(1, 2), 'question 3')
    getConversation.mockRejectedValueOnce(network())
    listMessages.mockRejectedValueOnce(network())

    pressReload()
    await settle()

    expect(pendingBlock()).toHaveTextContent('question 3')
  })

  it('is not shown twice when a reload brings it, with its answer, before the response', async () => {
    const response = storedPair(3)
    const answer = await askAndWait(messages(1, 2), 'question 3')
    serve(12, withPair(messages(1, 2), response))

    pressReload()
    await settle()

    expect(pendingBlock()).toBeNull()
    expect(storedTexts()).toEqual(['message 1', 'message 2', 'question 3', 'answer 4'])

    await act(async () => answer.resolve(response))

    expect(storedTexts()).toEqual(['message 1', 'message 2', 'question 3', 'answer 4'])
    expect(listMessages).toHaveBeenCalledTimes(2)
  })

  it('is shown although the same text was asked earlier, also after a reload', async () => {
    const earlier = [message(1, { content: 'question 7' }), message(2)]
    await askAndWait(earlier, 'question 7')
    expect(pendingBlock()).not.toBeNull()

    serve(12, earlier)
    pressReload()
    await settle()

    expect(pendingBlock()).not.toBeNull()
    expect(storedTexts()).toEqual(['question 7', 'message 2', 'question 7'])
  })

  it('does not follow the reader to another conversation', async () => {
    const answer = await askAndWait(messages(1, 2), 'question 3')
    serve(13, [message(5)])

    fireEvent.click(screen.getByRole('link', { name: 'go to 13' }))
    await settle()
    await act(async () => answer.resolve(storedPair(3)))

    expect(pendingBlock()).toBeNull()
    expect(storedTexts()).toEqual(['message 5'])
  })
})

describe('scrolling to the newest message', () => {
  // jsdom neither lays out nor scrolls: where the end of the messages is on screen is set by each
  // test, and scrollIntoView is replaced to see when the page moves.
  let endTop
  let scroll

  beforeEach(() => {
    resetPage()
    endTop = 0
    scroll = vi.fn()
    Element.prototype.scrollIntoView = scroll
    vi.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(() => ({ top: endTop }))
  })

  afterEach(() => {
    delete Element.prototype.scrollIntoView
    vi.restoreAllMocks()
  })

  const FAR_BELOW = 100000 // the reader is far above the end of the messages

  it('moves to the bottom of the page once, only when the whole history has arrived', async () => {
    const second = deferred()
    getConversation.mockResolvedValueOnce(meta(12))
    listMessages.mockResolvedValueOnce(messages(1, 100)).mockReturnValueOnce(second.promise)
    // Where the end is does not matter for the first display.
    endTop = FAR_BELOW
    const { container } = renderAt('/conversations/12')
    await settle()
    expect(scroll).not.toHaveBeenCalled()

    await act(async () => second.resolve(messages(100, 120)))

    expect(scroll).toHaveBeenCalledTimes(1)
    expect(scroll).toHaveBeenCalledWith({ block: 'end' })
    const page = container.querySelector('nav').nextElementSibling
    expect(scroll.mock.contexts[0]).toBe(page.lastElementChild)
  })

  it('moves once under StrictMode', async () => {
    getConversation.mockResolvedValue(meta(12))
    listMessages.mockResolvedValue(messages(1, 2))

    render(
      <StrictMode>
        <MemoryRouter initialEntries={['/conversations/12']}>
          <Routes>
            <Route path="/conversations/:conversationId" element={<ConversationDetail />} />
          </Routes>
        </MemoryRouter>
      </StrictMode>,
    )
    await settle()

    expect(scroll).toHaveBeenCalledTimes(1)
  })

  it('moves again for the next conversation that is opened', async () => {
    await open(messages(1, 2))
    serve(13, [message(5)])
    scroll.mockClear()

    fireEvent.click(screen.getByRole('link', { name: 'go to 13' }))
    await settle()

    expect(scroll).toHaveBeenCalledTimes(1)
  })

  it('moves to a question when it is sent, even from further up', async () => {
    await open(messages(1, 2))
    askQuestion.mockReturnValueOnce(deferred().promise)
    scroll.mockClear()
    endTop = FAR_BELOW

    await send('question 3')

    expect(scroll).toHaveBeenCalledTimes(1)
  })

  it.each([
    ['follows the answer when the reader is at the end', 0, 1],
    ['follows it at the edge of the allowed distance', window.innerHeight + 120, 1],
    ['stays one pixel beyond that distance', window.innerHeight + 121, 0],
    ['stays when the reader has scrolled up to read', FAR_BELOW, 0],
    ['follows when the reader is below the messages, at the question box', -500, 1],
  ])('%s', async (_, top, moves) => {
    await open(messages(1, 2))
    const answer = deferred()
    askQuestion.mockReturnValueOnce(answer.promise)
    await send('question 3')
    scroll.mockClear()
    endTop = top

    await act(async () => answer.resolve(storedPair(3)))

    expect(storedTexts()).toContain('answer 4')
    expect(scroll).toHaveBeenCalledTimes(moves)
  })

  it.each([
    ['does not move after a reload when the reader scrolled up while it was loading', 0, FAR_BELOW, 0],
    ['moves after a reload when the reader came back down while it was loading', FAR_BELOW, 0, 1],
    ['moves after a reload when the reader stayed at the end', 0, 0, 1],
  ])('%s', async (_, atClick, atArrival, moves) => {
    await open(messages(1, 2))
    const next = holdNextLoad()
    scroll.mockClear()
    endTop = atClick
    pressReload()
    await settle()
    expect(scroll).not.toHaveBeenCalled()
    endTop = atArrival

    await act(async () => next.resolve(messages(1, 4)))

    expect(scroll).toHaveBeenCalledTimes(moves)
  })

  it('does not move when a reload fails', async () => {
    await open(messages(1, 2))
    getConversation.mockResolvedValueOnce(meta(12))
    listMessages.mockRejectedValueOnce(network())
    scroll.mockClear()

    pressReload()
    await settle()

    expect(scroll).not.toHaveBeenCalled()
  })

  it('does not move for "Load more messages"', async () => {
    serveCapped(12)
    renderAt('/conversations/12')
    await settle()
    listMessages.mockResolvedValueOnce(messages(991, 992))
    scroll.mockClear()

    fireEvent.click(screen.getByRole('button', { name: 'Load more messages' }))
    await settle()

    expect(storedTexts()).toContain('message 992')
    expect(scroll).not.toHaveBeenCalled()
  })

  it('does not move when a source is opened', async () => {
    getCitationSpan.mockReturnValueOnce(deferred().promise)
    await open([message(2, { content: 'cited [1]', citations: [citation(1, 1)] })])
    scroll.mockClear()

    fireEvent.click(document.querySelector('button[data-citation-source-ordinal="1"]'))
    await settle()

    expect(scroll).not.toHaveBeenCalled()
  })
})
