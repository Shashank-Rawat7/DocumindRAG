// The conversation list page: its states, its paging, and what happens to answers that arrive late
// or are cancelled. The page talks to the server only through api.js, which is replaced here.
import { act, fireEvent, render, screen, within } from '@testing-library/react'
import { StrictMode } from 'react'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { listConversations } from './api'
import { ApiError } from './apiErrors'
import Conversations from './Conversations'

vi.mock('./api', () => ({ listConversations: vi.fn() }))

const UPDATED = '2026-01-01T12:00:00Z'

const conversation = (id, extra = {}) => ({
  id,
  title: null,
  created_at: UPDATED,
  updated_at: UPDATED,
  ...extra,
})

// Conversations with ids from `first` to `last` inclusive.
const conversations = (first, last) =>
  Array.from({ length: last - first + 1 }, (_, index) => conversation(first + index))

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

function renderPage() {
  return render(
    <MemoryRouter initialEntries={['/conversations']}>
      <Conversations />
    </MemoryRouter>,
  )
}

// The links to conversations only: the page also has a "New conversation" link (F1.5).
const links = () =>
  screen.queryAllByRole('link').filter((link) => /^\/conversations\/\d+$/.test(link.getAttribute('href')))

describe('the conversation list', () => {
  beforeEach(() => {
    vi.mocked(listConversations).mockReset()
  })

  it('shows a loading message, then each conversation as a link to its page', async () => {
    const pending = deferred()
    listConversations.mockReturnValue(pending.promise)

    renderPage()
    expect(screen.getByText('Loading conversations...')).toBeInTheDocument()

    await act(async () => {
      pending.resolve(conversations(1, 3))
    })

    expect(screen.queryByText('Loading conversations...')).not.toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Conversation #1' })).toHaveAttribute(
      'href',
      '/conversations/1',
    )
    expect(links()).toHaveLength(3)
  })

  it('offers "New conversation" at once, and it leads to the new-conversation page', async () => {
    const pending = deferred()
    listConversations.mockReturnValue(pending.promise)

    renderPage()

    expect(screen.getByRole('link', { name: 'New conversation' })).toHaveAttribute(
      'href',
      '/conversations/new',
    )

    await act(async () => {
      pending.resolve(conversations(1, 2))
    })

    expect(screen.getByRole('link', { name: 'New conversation' })).toBeInTheDocument()
    expect(links()).toHaveLength(2) // the new-conversation link is not one of the conversations
  })

  it('offers "New conversation" when there are no conversations and when loading fails', async () => {
    listConversations.mockResolvedValueOnce([])
    const { unmount } = renderPage()

    expect(await screen.findByText('No conversations yet.')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'New conversation' })).toBeInTheDocument()
    unmount()

    listConversations.mockRejectedValueOnce(
      new ApiError('Unable to connect to the server.', 0, { kind: 'network' }),
    )
    renderPage()

    expect(await screen.findByText('Unable to connect to the server.')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'New conversation' })).toBeInTheDocument()
  })

  it('asks for the first 21 (20 to show and one lookahead)', async () => {
    listConversations.mockResolvedValue([])

    renderPage()
    await settle()

    expect(listConversations).toHaveBeenCalledTimes(1)
    expect(listConversations).toHaveBeenCalledWith(0, 21)
  })

  it('says so when there are no conversations', async () => {
    listConversations.mockResolvedValue([])

    renderPage()

    expect(await screen.findByText('No conversations yet.')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Load more' })).not.toBeInTheDocument()
  })

  it('shows the error and no list when loading fails', async () => {
    listConversations.mockRejectedValue(new ApiError('Unable to connect to the server.', 0, { kind: 'network' }))

    renderPage()

    expect(await screen.findByText('Unable to connect to the server.')).toBeInTheDocument()
    expect(links()).toHaveLength(0)
  })

  it('Reload asks again once per click, and nothing is retried by itself', async () => {
    listConversations.mockRejectedValueOnce(new ApiError('Something went wrong.', 500, { kind: 'server_error' }))
    renderPage()
    await screen.findByText('Something went wrong.')

    // Time passing does not cause another request.
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 60))
    })
    expect(listConversations).toHaveBeenCalledTimes(1)

    listConversations.mockResolvedValueOnce(conversations(1, 2))
    fireEvent.click(screen.getByRole('button', { name: 'Reload' }))

    expect(await screen.findByRole('link', { name: 'Conversation #2' })).toBeInTheDocument()
    expect(listConversations).toHaveBeenCalledTimes(2)
    expect(listConversations).toHaveBeenLastCalledWith(0, 21)
    expect(screen.queryByText('Something went wrong.')).not.toBeInTheDocument()
  })

  it('21 received: shows 20 and offers "Load more"', async () => {
    listConversations.mockResolvedValue(conversations(1, 21))

    renderPage()
    await screen.findByRole('link', { name: 'Conversation #1' })

    expect(links()).toHaveLength(20)
    expect(screen.queryByRole('link', { name: 'Conversation #21' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Load more' })).toBeEnabled()
  })

  it('20 received: shows 20 and no "Load more"', async () => {
    listConversations.mockResolvedValue(conversations(1, 20))

    renderPage()
    await screen.findByRole('link', { name: 'Conversation #1' })

    expect(links()).toHaveLength(20)
    expect(screen.queryByRole('button', { name: 'Load more' })).not.toBeInTheDocument()
  })

  it('"Load more" asks from offset 20 and appends, including the lookahead item', async () => {
    listConversations.mockResolvedValueOnce(conversations(1, 21))
    renderPage()
    await screen.findByRole('link', { name: 'Conversation #1' })

    listConversations.mockResolvedValueOnce(conversations(21, 30))
    fireEvent.click(screen.getByRole('button', { name: 'Load more' }))
    await screen.findByRole('link', { name: 'Conversation #21' })

    expect(listConversations).toHaveBeenLastCalledWith(20, 21)
    expect(links()).toHaveLength(30)
    expect(screen.queryByRole('button', { name: 'Load more' })).not.toBeInTheDocument()
  })

  it('shows a conversation only once when the order shifted between pages', async () => {
    listConversations.mockResolvedValueOnce(conversations(1, 21))
    renderPage()
    await screen.findByRole('link', { name: 'Conversation #1' })

    // Conversation 5 was updated meanwhile and came back on the next page.
    listConversations.mockResolvedValueOnce([conversation(5), ...conversations(21, 30)])
    fireEvent.click(screen.getByRole('button', { name: 'Load more' }))
    await screen.findByRole('link', { name: 'Conversation #30' })

    expect(screen.getAllByRole('link', { name: 'Conversation #5' })).toHaveLength(1)
    expect(links()).toHaveLength(30)
  })

  it('a second click on "Load more" before the answer starts no second request', async () => {
    listConversations.mockResolvedValueOnce(conversations(1, 21))
    renderPage()
    await screen.findByRole('link', { name: 'Conversation #1' })
    const pending = deferred()
    listConversations.mockReturnValueOnce(pending.promise)

    const button = screen.getByRole('button', { name: 'Load more' })
    fireEvent.click(button)
    fireEvent.click(button)

    expect(listConversations).toHaveBeenCalledTimes(2) // the first page and one "load more"
    expect(screen.getByRole('button', { name: 'Loading...' })).toBeDisabled()

    await act(async () => {
      pending.resolve([])
    })
    expect(listConversations).toHaveBeenCalledTimes(2)
  })

  it('a failed "Load more" keeps the loaded items, shows the error, and can be clicked again', async () => {
    listConversations.mockResolvedValueOnce(conversations(1, 21))
    renderPage()
    await screen.findByRole('link', { name: 'Conversation #1' })

    listConversations.mockRejectedValueOnce(new ApiError('Unable to connect to the server.', 0, { kind: 'network' }))
    fireEvent.click(screen.getByRole('button', { name: 'Load more' }))

    expect(await screen.findByText('Unable to connect to the server.')).toBeInTheDocument()
    expect(links()).toHaveLength(20)
    expect(screen.getByRole('button', { name: 'Load more' })).toBeEnabled()

    listConversations.mockResolvedValueOnce(conversations(21, 25))
    fireEvent.click(screen.getByRole('button', { name: 'Load more' }))

    expect(await screen.findByRole('link', { name: 'Conversation #25' })).toBeInTheDocument()
    expect(screen.queryByText('Unable to connect to the server.')).not.toBeInTheDocument()
  })

  it('a cancelled first load shows no error', async () => {
    listConversations.mockRejectedValue(new ApiError('Request cancelled.', 0, { kind: 'aborted' }))

    renderPage()
    await settle()

    expect(screen.queryByText('Request cancelled.')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Reload' })).not.toBeInTheDocument()
  })

  it('a cancelled "Load more" shows no error, keeps the items and can be clicked again', async () => {
    listConversations.mockResolvedValueOnce(conversations(1, 21))
    renderPage()
    await screen.findByRole('link', { name: 'Conversation #1' })

    listConversations.mockRejectedValueOnce(new ApiError('Request cancelled.', 0, { kind: 'aborted' }))
    fireEvent.click(screen.getByRole('button', { name: 'Load more' }))
    await settle()

    expect(screen.queryByText('Request cancelled.')).not.toBeInTheDocument()
    expect(links()).toHaveLength(20)
    expect(screen.getByRole('button', { name: 'Load more' })).toBeEnabled()
  })

  it('an answer that arrives after the page was left changes nothing and causes no error', async () => {
    const errorLog = vi.spyOn(console, 'error').mockImplementation(() => {})
    const pending = deferred()
    listConversations.mockReturnValue(pending.promise)
    const { unmount } = renderPage()

    unmount()
    await act(async () => {
      pending.resolve(conversations(1, 3))
    })

    expect(errorLog).not.toHaveBeenCalled()
    expect(links()).toHaveLength(0)
  })

  it('an older "Load more" answer that arrives after Reload is ignored', async () => {
    listConversations.mockResolvedValueOnce(conversations(1, 21))
    renderPage()
    await screen.findByRole('link', { name: 'Conversation #1' })
    const olderMore = deferred()
    listConversations.mockReturnValueOnce(olderMore.promise)
    fireEvent.click(screen.getByRole('button', { name: 'Load more' }))

    listConversations.mockResolvedValueOnce(conversations(100, 102))
    fireEvent.click(screen.getByRole('button', { name: 'Reload' }))
    await screen.findByRole('link', { name: 'Conversation #100' })
    await act(async () => {
      olderMore.resolve(conversations(21, 40))
    })

    expect(links().map((link) => link.textContent)).toEqual([
      'Conversation #100',
      'Conversation #101',
      'Conversation #102',
    ])
  })

  it('shows an offset-aware time in the reader\'s locale and a time without an offset as received', async () => {
    listConversations.mockResolvedValue([
      conversation(1, { updated_at: '2026-01-01T12:00:00+05:30' }),
      conversation(2, { updated_at: '2026-01-01T12:00:00' }),
    ])

    renderPage()
    await screen.findByRole('link', { name: 'Conversation #1' })

    const items = screen.getAllByRole('listitem')
    expect(
      within(items[0]).getByText(`Updated ${new Date('2026-01-01T12:00:00+05:30').toLocaleString()}`),
    ).toBeInTheDocument()
    expect(within(items[1]).getByText('Updated 2026-01-01T12:00:00')).toBeInTheDocument()
  })

  it('always shows "Conversation #id", whatever title the server sent', async () => {
    listConversations.mockResolvedValue([conversation(7, { title: 'A secret title' })])

    renderPage()

    expect(await screen.findByRole('link', { name: 'Conversation #7' })).toBeInTheDocument()
    expect(screen.queryByText('A secret title')).not.toBeInTheDocument()
  })
  // React StrictMode runs the page's first-load effect twice in a row (mount, clean up, mount).
  // Both runs start with the same generation, so only the effect's own cleanup can tell the older
  // request from the newer one.
  describe('under StrictMode (the first request is started twice)', () => {
    function renderStrict() {
      return render(
        <StrictMode>
          <MemoryRouter initialEntries={['/conversations']}>
            <Conversations />
          </MemoryRouter>
        </StrictMode>,
      )
    }

    it('the older request answering last cannot overwrite the newer answer', async () => {
      const older = deferred()
      const newer = deferred()
      listConversations.mockReturnValueOnce(older.promise).mockReturnValueOnce(newer.promise)

      renderStrict()
      expect(listConversations).toHaveBeenCalledTimes(2) // the replay really happened

      await act(async () => {
        newer.resolve(conversations(10, 11))
      })
      await act(async () => {
        older.resolve(conversations(1, 2))
      })

      expect(links().map((link) => link.textContent)).toEqual([
        'Conversation #10',
        'Conversation #11',
      ])
    })

    it('a failure of the older request arriving after the newer answer shows no error', async () => {
      const older = deferred()
      const newer = deferred()
      listConversations.mockReturnValueOnce(older.promise).mockReturnValueOnce(newer.promise)

      renderStrict()
      await act(async () => {
        newer.resolve(conversations(10, 11))
      })
      await act(async () => {
        older.reject(new ApiError('Unable to connect to the server.', 0, { kind: 'network' }))
      })

      expect(screen.queryByText('Unable to connect to the server.')).not.toBeInTheDocument()
      expect(links()).toHaveLength(2)
    })
  })
})
