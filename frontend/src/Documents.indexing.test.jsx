// The read-only indexing line on the Documents page: shown only for completed documents, asked once
// per completed document, never polled or retried, never started from here (no POST).
// The page talks to the server only through api.js, which is replaced here.
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ApiError } from './apiErrors'
import {
  deleteDocument,
  getDocument,
  getIndexingStatus,
  listDocuments,
  updateDocument,
  uploadDocument,
} from './api'
import Documents from './Documents'

vi.mock('./api', () => ({
  deleteDocument: vi.fn(),
  getDocument: vi.fn(),
  getIndexingStatus: vi.fn(),
  listDocuments: vi.fn(),
  updateDocument: vi.fn(),
  uploadDocument: vi.fn(),
}))

const CHECKING = 'Checking index status...'
const COULD_NOT_CHECK = 'Index status could not be checked. Refresh the page to check again.'
const REFRESH_NOTE = 'This is the status when last checked. Refresh the page to check again.'

const row = (id, status, extra = {}) => ({
  id,
  filename: `file${id}.txt`,
  description: '',
  processing_status: status,
  processing_error: null,
  ...extra,
})

const answer = (id, extra = {}) => ({
  document_id: id,
  indexing_status: 'indexed',
  indexing_error: null,
  indexing_attempt: 1,
  indexed_at: '2026-01-01T12:00:00Z',
  index_current: true,
  published_chunks_present: true,
  in_progress: false,
  ...extra,
})

const QUEUED = { indexing_status: 'pending', indexed_at: null, index_current: false, published_chunks_present: false }
const INDEXING = {
  indexing_status: 'indexing',
  indexed_at: null,
  index_current: false,
  published_chunks_present: false,
  in_progress: true,
}
const STALLED = { ...INDEXING, in_progress: false }
const NOT_QUEUED = {
  indexing_status: null,
  indexed_at: null,
  index_current: false,
  published_chunks_present: false,
  indexing_attempt: 0,
}

const settle = () => act(async () => {})
const tick = (ms) =>
  act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })

function deferred() {
  let resolve
  let reject
  const promise = new Promise((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

const indexingCalls = () => getIndexingStatus.mock.calls
const idsAsked = () => indexingCalls().map(([id]) => id)

beforeEach(() => {
  getIndexingStatus.mockImplementation((id) => Promise.resolve(answer(id)))
  vi.spyOn(window, 'confirm').mockReturnValue(true)
})

afterEach(() => {
  vi.useRealTimers()
})

describe('completed documents', () => {
  it('an initially completed document is asked once and shows its label', async () => {
    listDocuments.mockResolvedValue([row(1, 'completed')])

    render(<Documents />)

    expect(await screen.findByText('Index status: Indexed')).toBeInTheDocument()
    expect(idsAsked()).toEqual([1])
    expect(indexingCalls()[0][1].signal).toBeInstanceOf(AbortSignal)
    expect(screen.queryByText(CHECKING)).not.toBeInTheDocument()
  })

  it('shows "Checking index status..." until the answer arrives', async () => {
    const pending = deferred()
    getIndexingStatus.mockReturnValue(pending.promise)
    listDocuments.mockResolvedValue([row(1, 'completed')])

    render(<Documents />)
    expect(await screen.findByText(CHECKING)).toBeInTheDocument()

    await act(async () => pending.resolve(answer(1)))

    expect(screen.queryByText(CHECKING)).not.toBeInTheDocument()
    expect(screen.getByText('Index status: Indexed')).toBeInTheDocument()
  })

  it.each([['pending'], ['processing'], ['failed'], [null]])(
    'a document whose extraction status is %j shows no indexing line and is not asked about',
    async (status) => {
      listDocuments.mockResolvedValue([row(1, status, { processing_error: status === 'failed' ? 'bad file' : null })])

      render(<Documents />)
      await screen.findByText('file1.txt')
      await settle()

      expect(getIndexingStatus).not.toHaveBeenCalled()
      expect(screen.queryByText(/Index status/)).not.toBeInTheDocument()
      expect(screen.queryByText(CHECKING)).not.toBeInTheDocument()
    },
  )

  it('each completed document gets its own line', async () => {
    getIndexingStatus.mockImplementation((id) => Promise.resolve(id === 2 ? answer(2, QUEUED) : answer(id)))
    listDocuments.mockResolvedValue([row(1, 'completed'), row(2, 'completed'), row(3, 'pending')])

    render(<Documents />)

    expect(await screen.findByText('Index status: Waiting to be indexed')).toBeInTheDocument()
    expect(screen.getByText('Index status: Indexed')).toBeInTheDocument()
    expect(idsAsked().sort()).toEqual([1, 2])
  })
})

describe('what the answer says', () => {
  it('a malformed body shows unknown, never Indexed', async () => {
    getIndexingStatus.mockResolvedValue({ unexpected: true })
    listDocuments.mockResolvedValue([row(1, 'completed')])

    render(<Documents />)

    expect(await screen.findByText('Index status: Index status unknown')).toBeInTheDocument()
    expect(screen.queryByText(/Indexed/)).not.toBeInTheDocument()
  })

  it('an unfamiliar future status shows unknown', async () => {
    getIndexingStatus.mockResolvedValue(answer(1, { indexing_status: 'archived' }))
    listDocuments.mockResolvedValue([row(1, 'completed')])

    render(<Documents />)

    expect(await screen.findByText('Index status: Index status unknown')).toBeInTheDocument()
    expect(screen.queryByText('Index status: Indexed')).not.toBeInTheDocument()
  })

  it('error text that looks like HTML is shown literally, as text', async () => {
    const hostile = '<img src=x onerror=alert(1)> **bold** <b>not bold</b>'
    getIndexingStatus.mockResolvedValue(
      answer(1, { indexing_status: 'failed', indexing_error: hostile, index_current: false, published_chunks_present: false }),
    )
    listDocuments.mockResolvedValue([row(1, 'completed')])

    const { container } = render(<Documents />)

    expect(await screen.findByText('Index status: Indexing failed')).toBeInTheDocument()
    expect(screen.getByText(new RegExp(hostile.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')))).toBeInTheDocument()
    expect(container.querySelector('img')).toBeNull()
    expect(container.querySelector('b')).toBeNull()
  })

  it('a failed request shows the exact message, and nothing is asked again', async () => {
    vi.useFakeTimers()
    getIndexingStatus.mockRejectedValue(new ApiError('boom', 500, { kind: 'server_error' }))
    listDocuments.mockResolvedValue([row(1, 'completed')])

    render(<Documents />)
    await tick(0)

    expect(screen.getByText(COULD_NOT_CHECK)).toBeInTheDocument()
    expect(screen.queryByText('boom')).not.toBeInTheDocument()

    await tick(600_000)

    expect(getIndexingStatus).toHaveBeenCalledTimes(1)
  })

  it('one document failing does not affect the others', async () => {
    getIndexingStatus.mockImplementation((id) =>
      id === 2 ? Promise.reject(new ApiError('boom', 500, { kind: 'server_error' })) : Promise.resolve(answer(id)),
    )
    listDocuments.mockResolvedValue([row(1, 'completed'), row(2, 'completed'), row(3, 'completed')])

    render(<Documents />)

    expect(await screen.findByText(COULD_NOT_CHECK)).toBeInTheDocument()
    expect(screen.getAllByText('Index status: Indexed')).toHaveLength(2)
    expect(screen.getAllByText(COULD_NOT_CHECK)).toHaveLength(1)
  })

  it.each([
    ['queued', QUEUED, 'Index status: Waiting to be indexed'],
    ['indexing', INDEXING, 'Index status: Indexing in progress'],
    ['stalled', STALLED, 'Index status: Indexing seems to have stopped'],
  ])('%s shows the refresh note', async (name, extra, label) => {
    getIndexingStatus.mockResolvedValue(answer(1, extra))
    listDocuments.mockResolvedValue([row(1, 'completed')])

    render(<Documents />)

    expect(await screen.findByText(label)).toBeInTheDocument()
    expect(screen.getByText(REFRESH_NOTE)).toBeInTheDocument()
  })

  it.each([
    ['not queued', NOT_QUEUED, 'Index status: Not indexed yet'],
    ['indexed', {}, 'Index status: Indexed'],
  ])('%s shows no refresh note', async (name, extra, label) => {
    getIndexingStatus.mockResolvedValue(answer(1, extra))
    listDocuments.mockResolvedValue([row(1, 'completed')])

    render(<Documents />)

    expect(await screen.findByText(label)).toBeInTheDocument()
    expect(screen.queryByText(REFRESH_NOTE)).not.toBeInTheDocument()
  })

  it('never says refreshing starts indexing, or that the document will be used by the chat', async () => {
    getIndexingStatus.mockResolvedValue(answer(1, NOT_QUEUED))
    listDocuments.mockResolvedValue([row(1, 'completed')])

    render(<Documents />)
    await screen.findByText('Index status: Not indexed yet')

    expect(screen.queryByText(/refresh/i)).not.toBeInTheDocument()
    expect(screen.queryByText(/cited|retriev|guarantee/i)).not.toBeInTheDocument()
  })
})

describe('extraction polling', () => {
  async function mountPending(documents = [row(1, 'pending')]) {
    vi.useFakeTimers()
    listDocuments.mockResolvedValue(documents)
    render(<Documents />)
    await tick(0)
  }

  it('existing polling is unchanged: it asks getDocument every 3 s and shows the extraction status', async () => {
    getDocument.mockResolvedValue(row(1, 'processing'))
    await mountPending()
    expect(screen.getByText('Status: Pending')).toBeInTheDocument()

    await tick(3000)

    expect(getDocument).toHaveBeenCalledTimes(1)
    expect(getDocument).toHaveBeenCalledWith(1)
    expect(screen.getByText('Status: Processing')).toBeInTheDocument()
    expect(getIndexingStatus).not.toHaveBeenCalled()
  })

  it('polling that reaches completed triggers exactly one indexing request', async () => {
    getDocument.mockResolvedValueOnce(row(1, 'processing')).mockResolvedValue(row(1, 'completed'))
    await mountPending()

    await tick(3000)
    expect(getIndexingStatus).not.toHaveBeenCalled()
    await tick(3000)

    expect(screen.getByText('Status: Completed')).toBeInTheDocument()
    expect(screen.getByText('Index status: Indexed')).toBeInTheDocument()
    expect(idsAsked()).toEqual([1])
  })

  it('a poll timeout (5 minutes) triggers no indexing request', async () => {
    getDocument.mockResolvedValue(row(1, 'processing'))
    await mountPending()

    await tick(6 * 60 * 1000)

    expect(screen.getByText(/Status updates paused after five minutes/)).toBeInTheDocument()
    expect(getIndexingStatus).not.toHaveBeenCalled()
    expect(screen.queryByText(/Index status/)).not.toBeInTheDocument()
  })

  it('giving up after three failed polls triggers no indexing request', async () => {
    getDocument.mockRejectedValue(new ApiError('boom', 500, { kind: 'server_error' }))
    await mountPending()

    await tick(3000 * 4)

    expect(screen.getByText(/Some document statuses could not be updated/)).toBeInTheDocument()
    expect(getIndexingStatus).not.toHaveBeenCalled()
    expect(screen.queryByText(/Index status/)).not.toBeInTheDocument()
  })

  it('does not ask again however long it waits, and never sends a POST', async () => {
    getDocument.mockResolvedValue(row(1, 'completed'))
    getIndexingStatus.mockResolvedValue(answer(1, QUEUED))
    await mountPending()
    await tick(3000)
    expect(getIndexingStatus).toHaveBeenCalledTimes(1)

    await tick(600_000)

    expect(getIndexingStatus).toHaveBeenCalledTimes(1)
    expect(getDocument).toHaveBeenCalledTimes(1)
    expect(screen.getByText('Index status: Waiting to be indexed')).toBeInTheDocument()
    expect(uploadDocument).not.toHaveBeenCalled()
    expect(updateDocument).not.toHaveBeenCalled()
    expect(deleteDocument).not.toHaveBeenCalled()
  })
})

describe('no request ever changes the server', () => {
  it('the only requests are GET-style api calls: nothing but getIndexingStatus is called by the indexing line', async () => {
    const fetchSpy = vi.fn(() => Promise.reject(new Error('no network in this test')))
    vi.stubGlobal('fetch', fetchSpy)
    listDocuments.mockResolvedValue([row(1, 'completed'), row(2, 'completed')])

    render(<Documents />)
    await screen.findAllByText('Index status: Indexed')

    expect(fetchSpy).not.toHaveBeenCalled()
    expect(Object.keys(getIndexingStatus.mock)).not.toContain('post')
    expect(indexingCalls().every((call) => call.length === 2 && typeof call[0] === 'number')).toBe(true)
    expect(screen.queryByRole('button', { name: /index/i })).not.toBeInTheDocument()
  })
})

describe('changes to the list', () => {
  it('deleting a document mid-flight aborts its request and removes its line', async () => {
    const pending = deferred()
    getIndexingStatus.mockImplementation((id) => (id === 1 ? pending.promise : Promise.resolve(answer(id))))
    deleteDocument.mockResolvedValue(undefined)
    listDocuments.mockResolvedValue([row(1, 'completed'), row(2, 'completed')])
    const user = userEvent.setup()

    render(<Documents />)
    expect(await screen.findByText(CHECKING)).toBeInTheDocument()
    const signal = indexingCalls().find(([id]) => id === 1)[1].signal
    expect(signal.aborted).toBe(false)

    await user.click(screen.getAllByRole('button', { name: 'Delete' })[0])
    await settle()

    expect(deleteDocument).toHaveBeenCalledWith(1)
    expect(signal.aborted).toBe(true)
    expect(screen.queryByText('file1.txt')).not.toBeInTheDocument()
    expect(screen.queryByText(CHECKING)).not.toBeInTheDocument()

    await act(async () => pending.resolve(answer(1)))

    expect(screen.getAllByText('Index status: Indexed')).toHaveLength(1) // only document 2
    // The other document's request was not aborted.
    expect(indexingCalls().find(([id]) => id === 2)[1].signal.aborted).toBe(false)
  })

  it('completed → pending through a PUT response aborts the request and hides the old status', async () => {
    const pending = deferred()
    getIndexingStatus.mockReturnValue(pending.promise)
    updateDocument.mockResolvedValue(row(1, 'pending', { filename: 'renamed.txt' }))
    getDocument.mockResolvedValue(row(1, 'pending'))
    listDocuments.mockResolvedValue([row(1, 'completed')])
    const user = userEvent.setup()

    render(<Documents />)
    expect(await screen.findByText(CHECKING)).toBeInTheDocument()
    const signal = indexingCalls()[0][1].signal

    await user.click(screen.getByRole('button', { name: 'Edit' }))
    await user.click(screen.getByRole('button', { name: 'Save' }))
    await settle()

    expect(signal.aborted).toBe(true)
    expect(screen.getByText('Status: Pending')).toBeInTheDocument()
    expect(screen.queryByText(CHECKING)).not.toBeInTheDocument()

    await act(async () => pending.resolve(answer(1)))

    expect(screen.queryByText(/Index status/)).not.toBeInTheDocument()
  })

  it('an edit that keeps the document completed does not ask again', async () => {
    updateDocument.mockResolvedValue(row(1, 'completed', { filename: 'renamed.txt' }))
    listDocuments.mockResolvedValue([row(1, 'completed')])
    const user = userEvent.setup()

    render(<Documents />)
    await screen.findByText('Index status: Indexed')

    await user.click(screen.getByRole('button', { name: 'Edit' }))
    await user.click(screen.getByRole('button', { name: 'Save' }))
    await settle()

    expect(await screen.findByText('renamed.txt')).toBeInTheDocument()
    expect(screen.getByText('Index status: Indexed')).toBeInTheDocument()
    expect(getIndexingStatus).toHaveBeenCalledTimes(1)
  })

  it('returning to completed asks again, once, and shows the fresh answer', async () => {
    vi.useFakeTimers()
    updateDocument.mockResolvedValue(row(1, 'pending'))
    getDocument.mockResolvedValue(row(1, 'completed'))
    getIndexingStatus.mockResolvedValueOnce(answer(1)).mockResolvedValue(answer(1, QUEUED))
    listDocuments.mockResolvedValue([row(1, 'completed')])

    render(<Documents />)
    await tick(0)
    expect(screen.getByText('Index status: Indexed')).toBeInTheDocument()

    // fireEvent: userEvent waits on timers, which are faked in this test.
    fireEvent.click(screen.getByRole('button', { name: 'Edit' }))
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await tick(0)
    expect(screen.queryByText(/Index status/)).not.toBeInTheDocument()
    expect(getIndexingStatus).toHaveBeenCalledTimes(1)

    await tick(3000) // polling sees it completed again

    expect(getIndexingStatus).toHaveBeenCalledTimes(2)
    expect(screen.getByText('Index status: Waiting to be indexed')).toBeInTheDocument()
    expect(screen.queryByText('Index status: Indexed')).not.toBeInTheDocument()

    await tick(600_000)

    expect(getIndexingStatus).toHaveBeenCalledTimes(2)
  })

  it('a document uploaded already completed is asked once', async () => {
    uploadDocument.mockResolvedValue(row(2, 'completed', { filename: 'up.txt' }))
    listDocuments.mockResolvedValue([row(1, null)])
    const user = userEvent.setup()

    render(<Documents />)
    await screen.findByText('file1.txt')
    expect(getIndexingStatus).not.toHaveBeenCalled()

    await user.upload(screen.getByLabelText('File'), new File(['hello'], 'up.txt', { type: 'text/plain' }))
    await user.click(screen.getByRole('button', { name: 'Upload Document' }))

    expect(await screen.findByText('Index status: Indexed')).toBeInTheDocument()
    expect(idsAsked()).toEqual([2])
  })
})

// F-A: the backend's `searchable` summary. A badge for true only, a targeted re-read of ONE
// document when indexing has reached a terminal outcome the row disagrees with, nothing gated.
describe('the "Index ready" badge and the targeted refresh', () => {
  const BADGE = 'Index ready'
  const FAILED_ANSWER = {
    indexing_status: 'failed',
    indexing_error: 'The index could not be saved',
    indexed_at: null,
    index_current: false,
    published_chunks_present: false,
  }

  it('searchable true shows the badge next to the detailed status, and reads nothing again', async () => {
    listDocuments.mockResolvedValue([row(1, 'completed', { searchable: true })])

    render(<Documents />)

    expect(await screen.findByText(BADGE)).toBeInTheDocument()
    expect(await screen.findByText('Index status: Indexed')).toBeInTheDocument()
    await settle()
    expect(getDocument).not.toHaveBeenCalled()
  })

  it('searchable false shows no badge and no negative claim, only the detailed status', async () => {
    getIndexingStatus.mockImplementation((id) => Promise.resolve(answer(id, QUEUED)))
    listDocuments.mockResolvedValue([row(1, 'completed', { searchable: false })])

    render(<Documents />)

    expect(await screen.findByText('Index status: Waiting to be indexed')).toBeInTheDocument()
    await settle()
    expect(screen.queryByText(BADGE)).not.toBeInTheDocument()
    expect(screen.queryByText(/not searchable|unavailable|searchable/i)).not.toBeInTheDocument()
    expect(getDocument).not.toHaveBeenCalled()
  })

  it('a missing searchable is not treated as false: no badge, no extra request', async () => {
    listDocuments.mockResolvedValue([row(1, 'completed')])

    render(<Documents />)

    expect(await screen.findByText('Index status: Indexed')).toBeInTheDocument()
    await settle()
    expect(screen.queryByText(BADGE)).not.toBeInTheDocument()
    expect(getDocument).not.toHaveBeenCalled()
  })

  it('a non-boolean searchable is ignored in the same way', async () => {
    listDocuments.mockResolvedValue([row(1, 'completed', { searchable: 'true' })])

    render(<Documents />)

    expect(await screen.findByText('Index status: Indexed')).toBeInTheDocument()
    await settle()
    expect(screen.queryByText(BADGE)).not.toBeInTheDocument()
    expect(getDocument).not.toHaveBeenCalled()
  })

  it('an indexed status while the row says false reads that one document and shows the badge', async () => {
    getDocument.mockResolvedValue(row(1, 'completed', { searchable: true }))
    listDocuments.mockResolvedValue([row(1, 'completed', { searchable: false }), row(2, 'completed', { searchable: true })])

    render(<Documents />)

    await waitFor(() => expect(screen.getAllByText(BADGE)).toHaveLength(2))
    expect(getDocument).toHaveBeenCalledTimes(1)
    expect(getDocument).toHaveBeenCalledWith(1)
    expect(listDocuments).toHaveBeenCalledTimes(1)
  })

  it('only searchable is copied: the rest of the row, such as an edit, is kept', async () => {
    getDocument.mockResolvedValue(row(1, 'completed', { searchable: true, filename: 'server-name.txt' }))
    listDocuments.mockResolvedValue([row(1, 'completed', { searchable: false })])

    render(<Documents />)

    expect(await screen.findByText(BADGE)).toBeInTheDocument()
    expect(screen.getByText('file1.txt')).toBeInTheDocument()
    expect(screen.queryByText('server-name.txt')).not.toBeInTheDocument()
  })

  it('one outcome costs one request, even when the answer still disagrees and the page re-renders', async () => {
    getDocument.mockResolvedValue(row(1, 'completed', { searchable: false }))
    listDocuments.mockResolvedValue([row(1, 'completed', { searchable: false })])

    render(<Documents />)

    expect(await screen.findByText('Index status: Indexed')).toBeInTheDocument()
    await settle()
    await settle()
    await settle()

    expect(getDocument).toHaveBeenCalledTimes(1)
    expect(screen.queryByText(BADGE)).not.toBeInTheDocument()
  })

  it('a failed outcome while the row says true reads the document, and the badge goes away', async () => {
    getIndexingStatus.mockImplementation((id) => Promise.resolve(answer(id, FAILED_ANSWER)))
    getDocument.mockResolvedValue(row(1, 'completed', { searchable: false }))
    listDocuments.mockResolvedValue([row(1, 'completed', { searchable: true })])

    render(<Documents />)

    expect(await screen.findByText('Index status: Indexing failed')).toBeInTheDocument()

    await waitFor(() => expect(screen.queryByText(BADGE)).not.toBeInTheDocument())
    expect(getDocument).toHaveBeenCalledTimes(1)
  })

  it('a failed read leaves the page as it was: no error, no retry', async () => {
    getDocument.mockRejectedValue(new ApiError('The server exploded.', 500, { kind: 'unknown' }))
    listDocuments.mockResolvedValue([row(1, 'completed', { searchable: false })])

    render(<Documents />)

    expect(await screen.findByText('Index status: Indexed')).toBeInTheDocument()
    await settle()
    await settle()

    expect(getDocument).toHaveBeenCalledTimes(1)
    expect(screen.queryByText('The server exploded.')).not.toBeInTheDocument()
    expect(screen.queryByText(BADGE)).not.toBeInTheDocument()
  })

  it('an answer that arrives after the page is gone changes nothing and does not throw', async () => {
    const pending = deferred()
    getDocument.mockReturnValue(pending.promise)
    listDocuments.mockResolvedValue([row(1, 'completed', { searchable: false })])

    const { unmount } = render(<Documents />)
    await screen.findByText('Index status: Indexed')
    await settle()
    expect(getDocument).toHaveBeenCalledTimes(1)

    unmount()
    await act(async () => pending.resolve(row(1, 'completed', { searchable: true })))

    expect(getDocument).toHaveBeenCalledTimes(1)
  })

  it('nothing is gated by searchable: the indexing action, upload, edit and delete stay usable', async () => {
    getIndexingStatus.mockImplementation((id) => Promise.resolve(answer(id, QUEUED)))
    getDocument.mockResolvedValue(row(1, 'completed', { searchable: true }))
    listDocuments.mockResolvedValue([row(1, 'completed', { searchable: true })])

    render(<Documents />)

    expect(await screen.findByText(BADGE)).toBeInTheDocument()
    expect(await screen.findByText('Index status: Waiting to be indexed')).toBeInTheDocument()
    await settle()
    expect(screen.getByRole('button', { name: 'Request indexing again (file1.txt)' })).toBeEnabled()
    expect(screen.getByRole('button', { name: 'Upload Document' })).toBeEnabled()
    expect(screen.getByRole('button', { name: 'Edit' })).toBeEnabled()
    expect(screen.getByRole('button', { name: 'Delete' })).toBeEnabled()
  })
})
