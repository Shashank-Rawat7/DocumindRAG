// Deleting a conversation from the list: confirmation, one request at a time, the reload from the
// first page afterwards, and answers that arrive late. api.js is replaced here.
import { act, fireEvent, render, screen } from '@testing-library/react'
import { StrictMode } from 'react'
import { Link, MemoryRouter, Route, Routes, useLocation, useNavigate } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { deleteConversation, listConversations } from './api'
import { ApiError } from './apiErrors'
import Conversations from './Conversations'

vi.mock('./api', () => ({ deleteConversation: vi.fn(), listConversations: vi.fn() }))

const UPDATED = '2026-01-01T12:00:00Z'
const conversation = (id) => ({ id, title: null, created_at: UPDATED, updated_at: UPDATED })
const range = (first, last) => Array.from({ length: last - first + 1 }, (_, index) => first + index)
const conversations = (first, last) => range(first, last).map(conversation)

function deferred() {
  let resolve
  let reject
  const promise = new Promise((promiseResolve, promiseReject) => {
    resolve = promiseResolve
    reject = promiseReject
  })
  return { promise, resolve, reject }
}

const notFound = () => new ApiError('Conversation not found', 404, { kind: 'not_found' })
const server = () => new ApiError('Internal server error', 500, { kind: 'server_error' })
const aborted = () => new ApiError('Request cancelled.', 0, { kind: 'aborted' })

// A server that holds these conversations, pages them and removes what is deleted.
function serve(ids) {
  const store = ids.map(conversation)

  listConversations.mockImplementation((skip, limit) =>
    Promise.resolve(store.slice(skip, skip + limit)),
  )
  deleteConversation.mockImplementation((id) => {
    store.splice(
      store.findIndex((item) => item.id === id),
      1,
    )
    return Promise.resolve(null)
  })
}

const page = () => (
  <MemoryRouter initialEntries={['/conversations']}>
    <Conversations />
  </MemoryRouter>
)

async function renderPage() {
  const view = render(page())
  await act(async () => {})
  return view
}

const shownIds = () =>
  screen
    .queryAllByRole('link', { name: /^Conversation #\d+$/ })
    .map((link) => Number(link.textContent.split('#')[1]))

const button = (name) => screen.getByRole('button', { name })
const deleteButton = (id) => button(`Delete conversation #${id}`)
const click = (element) => act(async () => fireEvent.click(element))

let confirm

beforeEach(() => {
  vi.mocked(listConversations).mockReset()
  vi.mocked(deleteConversation).mockReset()
  confirm = vi.spyOn(window, 'confirm').mockReturnValue(true)
})

describe('the delete control', () => {
  it('is on every row and names its conversation', async () => {
    serve([1, 2])

    await renderPage()

    expect(deleteButton(1)).toHaveTextContent('Delete')
    expect(deleteButton(2)).toBeEnabled()
  })

  it('asks first, and cancelling sends nothing and changes nothing', async () => {
    serve([1, 2])
    confirm.mockReturnValue(false)
    await renderPage()

    await click(deleteButton(2))

    expect(confirm).toHaveBeenCalledWith(
      'Delete conversation #2? Its messages will be permanently deleted.',
    )
    expect(deleteConversation).not.toHaveBeenCalled()
    expect(listConversations).toHaveBeenCalledTimes(1)
    expect(shownIds()).toEqual([1, 2])
    expect(deleteButton(2)).toBeEnabled()
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
  })

  it('sends one request however often it is clicked, and shows progress', async () => {
    serve([1, 2])
    const answer = deferred()
    deleteConversation.mockReturnValue(answer.promise)
    await renderPage()
    const first = deleteButton(1)
    const second = deleteButton(2)

    // All in one act: the page has not rendered again between these clicks.
    await act(async () => {
      first.click()
      first.click()
      second.click()
    })

    expect(confirm).toHaveBeenCalledTimes(1)
    expect(deleteConversation).toHaveBeenCalledTimes(1)
    expect(deleteConversation).toHaveBeenCalledWith(1)
    expect(button('Deleting conversation #1')).toHaveTextContent('Deleting...')
    expect(button('Deleting conversation #1')).toBeDisabled()
    expect(second).toBeDisabled()

    await act(async () => answer.resolve(null))

    expect(deleteButton(2)).toBeEnabled()
  })
})

describe('after a deletion', () => {
  it('reads the first page again and says what was deleted', async () => {
    serve([1, 2, 3])
    await renderPage()

    await click(deleteButton(2))

    expect(listConversations.mock.calls).toEqual([
      [0, 21],
      [0, 21],
    ])
    expect(shownIds()).toEqual([1, 3])
    expect(screen.getByRole('status')).toHaveTextContent('Conversation #2 was deleted.')
  })

  it('shows the empty state after the last one', async () => {
    serve([7])
    await renderPage()

    await click(deleteButton(7))

    expect(screen.getByText('No conversations yet.')).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('Conversation #7 was deleted.')
  })

  it('returns to page one and skips nothing when more pages had been loaded', async () => {
    serve(range(1, 45))
    await renderPage()
    await click(button('Load more'))
    expect(shownIds()).toEqual(range(1, 40))

    await click(deleteButton(5))

    const remaining = range(1, 45).filter((id) => id !== 5)
    expect(shownIds()).toEqual(remaining.slice(0, 20))
    await click(button('Load more'))
    await click(button('Load more'))
    expect(shownIds()).toEqual(remaining)
    expect(screen.queryByRole('button', { name: 'Load more' })).not.toBeInTheDocument()
  })

  it('fills the page from the next one instead of showing it as empty', async () => {
    serve(range(1, 21))
    await renderPage()

    await click(deleteButton(1))

    expect(shownIds()).toEqual(range(2, 21))
    expect(screen.queryByRole('button', { name: 'Load more' })).not.toBeInTheDocument()
  })

  it('keeps the message when reading the list again fails', async () => {
    serve([1, 2])
    await renderPage()
    listConversations.mockRejectedValueOnce(server())

    await click(deleteButton(1))

    expect(screen.getByRole('status')).toHaveTextContent('Conversation #1 was deleted.')
    expect(screen.getByText('Internal server error')).toBeInTheDocument()
    expect(shownIds()).toEqual([])
  })

  it('the Reload button clears the message', async () => {
    serve([1, 2])
    await renderPage()
    await click(deleteButton(1))

    await click(button('Reload'))

    expect(screen.queryByRole('status')).not.toBeInTheDocument()
    expect(shownIds()).toEqual([2])
  })

  it('works under StrictMode', async () => {
    serve([1, 2])
    render(<StrictMode>{page()}</StrictMode>)
    await act(async () => {})

    await click(deleteButton(1))

    expect(shownIds()).toEqual([2])
    expect(screen.getByRole('status')).toHaveTextContent('Conversation #1 was deleted.')
  })
})

// The conversation page sends the reader here with this history state after a 404.
describe('arriving after a conversation was found to be gone', () => {
  const MESSAGE = 'This conversation no longer exists.'

  function Probe() {
    const location = useLocation()
    const navigate = useNavigate()
    return (
      <>
        <p data-testid="location">
          {location.pathname + location.search} {JSON.stringify(location.state)}
        </p>
        <Link to="/elsewhere">go elsewhere</Link>
        <button type="button" onClick={() => navigate(-1)}>
          go back
        </button>
        <button type="button" onClick={() => navigate(1)}>
          go forward
        </button>
      </>
    )
  }

  async function arrive(state, { strict = false, search = '' } = {}) {
    const tree = (
      <MemoryRouter
        initialEntries={['/start', { pathname: '/conversations', search, state }]}
        initialIndex={1}
      >
        <Probe />
        <Routes>
          <Route path="/start" element={<p>START PAGE</p>} />
          <Route path="/elsewhere" element={<p>OTHER PAGE</p>} />
          <Route path="/conversations" element={<Conversations />} />
        </Routes>
      </MemoryRouter>
    )
    render(strict ? <StrictMode>{tree}</StrictMode> : tree)
    await act(async () => {})
  }

  const where = () => screen.getByTestId('location').textContent

  it('says so above the list, which is read once', async () => {
    serve([1, 2])

    await arrive({ conversationMissing: true })

    expect(screen.getByRole('status')).toHaveTextContent(MESSAGE)
    expect(shownIds()).toEqual([1, 2])
    expect(listConversations).toHaveBeenCalledTimes(1)
  })

  it('says so while the list is still loading', async () => {
    listConversations.mockReturnValue(new Promise(() => {}))

    await arrive({ conversationMissing: true })

    expect(screen.getByRole('status')).toHaveTextContent(MESSAGE)
    expect(screen.getByText('Loading conversations...')).toBeInTheDocument()
  })

  it('removes the history state without changing the address', async () => {
    serve([1])

    await arrive({ conversationMissing: true }, { search: '?x=1' })

    expect(where()).toBe('/conversations?x=1 null')
  })

  it('adds no history entry, and does not say it again on Back and Forward', async () => {
    serve([1])
    await arrive({ conversationMissing: true })

    await click(button('go back'))
    expect(screen.getByText('START PAGE')).toBeInTheDocument()
    await click(button('go forward'))

    expect(shownIds()).toEqual([1])
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
  })

  it('moves nobody who has already left', async () => {
    listConversations.mockReturnValue(new Promise(() => {}))
    await arrive({ conversationMissing: true })

    await click(screen.getByRole('link', { name: 'go elsewhere' }))

    expect(screen.getByText('OTHER PAGE')).toBeInTheDocument()
  })

  it('the Reload button clears the message', async () => {
    serve([1])
    await arrive({ conversationMissing: true })

    await click(button('Reload'))

    expect(screen.queryByRole('status')).not.toBeInTheDocument()
  })

  it('a later deletion replaces the message', async () => {
    serve([1, 2])
    await arrive({ conversationMissing: true })

    await click(deleteButton(1))

    expect(screen.getByRole('status')).toHaveTextContent('Conversation #1 was deleted.')
    expect(screen.queryByText(MESSAGE)).not.toBeInTheDocument()
  })

  it('works under StrictMode', async () => {
    serve([1])

    await arrive({ conversationMissing: true }, { strict: true })

    expect(screen.getByRole('status')).toHaveTextContent(MESSAGE)
    expect(where()).toBe('/conversations null')
  })

  it.each([
    ['no state', null],
    ['other state', { something: 'else' }],
    ['a value that is not true', { conversationMissing: 'yes' }],
  ])('says nothing with %s', async (_name, state) => {
    serve([1])

    await arrive(state)

    expect(screen.queryByRole('status')).not.toBeInTheDocument()
    expect(where()).toBe(`/conversations ${JSON.stringify(state)}`)
  })
})

describe('an older reload cannot overwrite a newer one', () => {
  // Two reloads are on their way at once. Only the second one may count.
  async function twoReloads() {
    serve([1, 2, 3])
    await renderPage()
    const older = deferred()
    const newer = deferred()
    listConversations.mockReturnValueOnce(older.promise).mockReturnValueOnce(newer.promise)
    // A reload (the older one), and, before the page renders again, a second one.
    const reload = button('Reload')
    await act(async () => {
      reload.click()
      reload.click()
    })
    expect(listConversations).toHaveBeenCalledTimes(3)
    return { older, newer }
  }

  it('an older answer that arrives last is ignored', async () => {
    const { older, newer } = await twoReloads()

    await act(async () => newer.resolve(conversations(2, 3)))
    await act(async () => older.resolve(conversations(1, 3)))

    expect(shownIds()).toEqual([2, 3])
  })

  it('an older failure that arrives last shows nothing', async () => {
    const { older, newer } = await twoReloads()

    await act(async () => newer.resolve(conversations(2, 3)))
    await act(async () => older.reject(server()))

    expect(shownIds()).toEqual([2, 3])
    expect(screen.queryByText('Internal server error')).not.toBeInTheDocument()
  })

  it('an older failure that arrives first leaves the newer one loading', async () => {
    const { older, newer } = await twoReloads()

    await act(async () => older.reject(server()))

    expect(screen.getByText('Loading conversations...')).toBeInTheDocument()
    expect(screen.queryByText('Internal server error')).not.toBeInTheDocument()

    await act(async () => newer.resolve(conversations(2, 3)))
    expect(shownIds()).toEqual([2, 3])
  })

  it("a deletion's reload wins over a Reload that fails after it", async () => {
    serve([1, 2])
    await renderPage()
    const answer = deferred()
    const stale = deferred()
    deleteConversation.mockReturnValue(answer.promise)
    listConversations
      .mockReturnValueOnce(stale.promise)
      .mockResolvedValueOnce(conversations(2, 2))

    await click(deleteButton(1))
    await click(button('Reload'))
    await act(async () => answer.resolve(null))
    await act(async () => stale.reject(server()))

    expect(shownIds()).toEqual([2])
    expect(screen.queryByText('Internal server error')).not.toBeInTheDocument()
  })
})

describe('late answers cannot bring a deleted conversation back', () => {
  it('a "load more" that answers after the reload is ignored, and paging still works', async () => {
    serve(range(1, 45))
    await renderPage()
    const stale = deferred()
    listConversations.mockReturnValueOnce(stale.promise)
    await click(button('Load more'))

    await click(deleteButton(3))
    // Read before the deletion: it still holds rows that no longer line up.
    await act(async () => stale.resolve([conversation(3), ...conversations(21, 40)]))

    expect(shownIds()).toEqual(range(1, 21).filter((id) => id !== 3))
    await click(button('Load more'))
    expect(listConversations).toHaveBeenLastCalledWith(20, 21)
    expect(shownIds()).toEqual(range(1, 41).filter((id) => id !== 3))
  })

  it('a "load more" that fails after the reload shows no error', async () => {
    serve(range(1, 25))
    await renderPage()
    const stale = deferred()
    listConversations.mockReturnValueOnce(stale.promise)
    await click(button('Load more'))

    await click(deleteButton(3))
    await act(async () => stale.reject(server()))

    expect(screen.queryByText('Internal server error')).not.toBeInTheDocument()
    expect(shownIds()).toHaveLength(20)
  })

  it.each([
    ['before', true],
    ['after', false],
  ])(
    'a Reload started during the deletion that answers %s the final one is ignored',
    async (_name, staleFirst) => {
      serve([1, 2])
      await renderPage()
      const answer = deferred()
      const stale = deferred()
      const fresh = deferred()
      deleteConversation.mockReturnValue(answer.promise)
      listConversations.mockReturnValueOnce(stale.promise).mockReturnValueOnce(fresh.promise)

      await click(deleteButton(1))
      await click(button('Reload'))
      await act(async () => answer.resolve(null))
      const old = () => act(async () => stale.resolve(conversations(1, 2)))
      const current = () => act(async () => fresh.resolve(conversations(2, 2)))

      if (staleFirst) {
        await old()
        expect(shownIds()).toEqual([])
        await current()
      } else {
        await current()
        await old()
      }

      expect(shownIds()).toEqual([2])
    },
  )
})

describe('a deletion that fails', () => {
  it('a 404 says it no longer exists and reads the list again', async () => {
    serve([2])
    deleteConversation.mockRejectedValue(notFound())
    listConversations.mockResolvedValueOnce(conversations(1, 2))
    await renderPage()

    await click(deleteButton(1))

    expect(screen.getByRole('status')).toHaveTextContent('This conversation no longer exists.')
    expect(listConversations).toHaveBeenCalledTimes(2)
    expect(shownIds()).toEqual([2])
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('another error keeps the list, shows an alert and can be retried', async () => {
    serve([1, 2])
    await renderPage()
    deleteConversation.mockRejectedValueOnce(server())

    await click(deleteButton(1))

    expect(screen.getByRole('alert')).toHaveTextContent('Internal server error')
    expect(shownIds()).toEqual([1, 2])
    expect(listConversations).toHaveBeenCalledTimes(1)
    expect(deleteButton(1)).toBeEnabled()

    await click(deleteButton(1))

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(shownIds()).toEqual([2])
  })

  it('a new deletion clears the earlier success message', async () => {
    serve([1, 2])
    await renderPage()
    await click(deleteButton(1))
    deleteConversation.mockRejectedValueOnce(server())

    await click(deleteButton(2))

    expect(screen.queryByRole('status')).not.toBeInTheDocument()
    expect(screen.getByRole('alert')).toHaveTextContent('Internal server error')
  })

  it('an aborted request shows nothing and does not stay busy', async () => {
    serve([1, 2])
    deleteConversation.mockRejectedValue(aborted())
    await renderPage()

    await click(deleteButton(1))

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
    expect(listConversations).toHaveBeenCalledTimes(1)
    expect(deleteButton(1)).toBeEnabled()
  })
})

describe('leaving the page while a deletion runs', () => {
  it.each([
    ['success', (answer) => answer.resolve(null)],
    ['404', (answer) => answer.reject(notFound())],
  ])('a late %s starts no further request', async (_name, finish) => {
    serve([1, 2])
    const answer = deferred()
    deleteConversation.mockReturnValue(answer.promise)
    const { unmount } = await renderPage()
    await click(deleteButton(1))

    unmount()
    await act(async () => finish(answer))

    expect(listConversations).toHaveBeenCalledTimes(1)
  })
})
