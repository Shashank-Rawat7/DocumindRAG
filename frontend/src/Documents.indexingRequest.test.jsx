// The "request indexing" action on the Documents page: which button each state gets, what a click
// does, and what the person sees afterwards. The page talks to the server only through api.js,
// which is replaced here. The texts are written out literally on purpose.
import { act, fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { StrictMode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ApiError, apiErrorFrom } from './apiErrors'
import {
  deleteDocument,
  getDocument,
  getIndexingStatus,
  listDocuments,
  requestDocumentIndexing,
  updateDocument,
} from './api'
import Documents from './Documents'

vi.mock('./api', () => ({
  deleteDocument: vi.fn(),
  getDocument: vi.fn(),
  getIndexingStatus: vi.fn(),
  listDocuments: vi.fn(),
  requestDocumentIndexing: vi.fn(),
  updateDocument: vi.fn(),
  uploadDocument: vi.fn(),
}))

const QUEUED_NOTE = 'Indexing was requested. This is the status when last checked. Refresh the page to check again.'
const RECOVERY_NOTE = 'If indexing seems stuck, you can request it again.'

const row = (id, status = 'completed', extra = {}) => ({
  id,
  filename: `file${id}.txt`,
  description: '',
  processing_status: status,
  processing_error: null,
  ...extra,
})

const snapshot = (id, extra = {}) => ({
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

const NOT_QUEUED = { indexing_status: null, indexed_at: null, index_current: false, published_chunks_present: false, indexing_attempt: 0 }
const PENDING = { indexing_status: 'pending', indexed_at: null, index_current: false, published_chunks_present: false }
const INDEXING = { indexing_status: 'indexing', indexed_at: null, index_current: false, published_chunks_present: false, in_progress: true }
const STALLED = { ...INDEXING, in_progress: false }
const FAILED = { indexing_status: 'failed', indexing_error: 'The index could not be saved', indexed_at: null, index_current: false, published_chunks_present: false }
const LAST_FAILED = { indexing_error: 'The index could not be saved' }
const OUT_OF_DATE = { index_current: false }

const reply = (id, outcome, extra = {}) => ({ outcome, indexing: snapshot(id, extra) })

function deferred() {
  let resolve
  let reject
  const promise = new Promise((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

const settle = () => act(async () => {})
const tick = (ms) =>
  act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })

// Each document's GET answers with snapshots[id] (a default for the ones not listed).
function answerStatuses(snapshots) {
  getIndexingStatus.mockImplementation((id) => Promise.resolve(snapshot(id, snapshots[id] ?? {})))
}

const button = (name) => screen.getByRole('button', { name })
const maybeButton = (name) => screen.queryByRole('button', { name })

beforeEach(() => {
  vi.spyOn(window, 'confirm').mockReturnValue(true)
})

afterEach(() => {
  vi.useRealTimers()
})

describe('which action each state gets', () => {
  it('offers the approved action for each state, and none for the others', async () => {
    answerStatuses({
      1: NOT_QUEUED,
      2: FAILED,
      3: LAST_FAILED,
      4: OUT_OF_DATE,
      5: STALLED,
      6: PENDING,
      7: INDEXING,
      8: {},
      9: { index_current: 'yes' }, // malformed
      10: { indexing_status: 'archived', indexed_at: null }, // unfamiliar
    })
    // Document 11's own GET fails; every other document is answered from the table above.
    const answered = getIndexingStatus.getMockImplementation()
    getIndexingStatus.mockImplementation((id, options) =>
      id === 11 ? Promise.reject(new ApiError('boom', 500, { kind: 'server_error' })) : answered(id, options),
    )
    listDocuments.mockResolvedValue([
      row(11),
      row(1),
      row(2),
      row(3),
      row(4),
      row(5),
      row(6),
      row(7),
      row(8),
      row(9),
      row(10),
      row(12, 'pending'),
      row(13, 'processing'),
      row(14, 'failed'),
      row(15, null),
    ])

    render(<Documents />)
    await screen.findByText('file8.txt')
    await settle()

    // Document 11's GET failed: no button, and the failure text instead.
    expect(maybeButton(/\(file11\.txt\)/)).not.toBeInTheDocument()
    expect(screen.getByText('Index status could not be checked. Refresh the page to check again.')).toBeInTheDocument()

    expect(button('Index now (file1.txt)')).toBeEnabled()
    expect(button('Retry indexing (file2.txt)')).toBeEnabled()
    expect(button('Retry indexing (file3.txt)')).toBeEnabled()
    expect(button('Re-index (file4.txt)')).toBeEnabled()
    expect(button('Retry indexing (file5.txt)')).toBeEnabled()
    expect(button('Request indexing again (file6.txt)')).toBeEnabled()

    for (const id of [7, 8, 9, 10, 12, 13, 14, 15]) {
      expect(maybeButton(new RegExp(`\\(file${id}\\.txt\\)`))).not.toBeInTheDocument()
    }

    // The visible text is the label (the filename is only in the accessible name).
    expect(screen.getByText('Index now')).toBeInTheDocument()
    expect(screen.getAllByText('Retry indexing')).toHaveLength(3)
    expect(screen.getByText('Re-index')).toBeInTheDocument()
  })

  it('while the status is still being checked there is no button', async () => {
    getIndexingStatus.mockReturnValue(new Promise(() => {}))
    listDocuments.mockResolvedValue([row(1)])

    render(<Documents />)
    await screen.findByText('Checking index status...')

    expect(screen.queryByRole('button', { name: /\(file1\.txt\)/ })).not.toBeInTheDocument()
  })

  it('the queued state says that requesting again is a recovery action', async () => {
    answerStatuses({ 1: PENDING })
    listDocuments.mockResolvedValue([row(1)])

    render(<Documents />)

    expect(await screen.findByText(RECOVERY_NOTE)).toBeInTheDocument()
    expect(screen.getByText('Index status: Waiting to be indexed')).toBeInTheDocument()
  })

  it('no POST is sent on load, however long the page waits', async () => {
    vi.useFakeTimers()
    answerStatuses({ 1: NOT_QUEUED, 2: PENDING })
    listDocuments.mockResolvedValue([row(1), row(2)])

    render(<Documents />)
    await tick(0)
    await tick(600_000)

    expect(requestDocumentIndexing).not.toHaveBeenCalled()
    expect(getIndexingStatus).toHaveBeenCalledTimes(2)
  })
})

describe('a click', () => {
  async function showNotQueued(extra = {}) {
    answerStatuses({ 1: NOT_QUEUED, ...extra })
    listDocuments.mockResolvedValue([row(1)])
    const user = userEvent.setup()
    render(<Documents />)
    await screen.findByRole('button', { name: 'Index now (file1.txt)' })
    return user
  }

  it('sends one POST, and the button stays mounted, disabled and busy, saying "Requesting..."', async () => {
    const pending = deferred()
    requestDocumentIndexing.mockReturnValue(pending.promise)
    const user = await showNotQueued()
    const original = button('Index now (file1.txt)')

    await user.click(original)

    expect(requestDocumentIndexing).toHaveBeenCalledTimes(1)
    expect(requestDocumentIndexing).toHaveBeenCalledWith(1, { signal: expect.any(AbortSignal) })
    const busy = button('Requesting... (file1.txt)')
    expect(busy).toBe(original) // the same element: nothing was unmounted
    expect(busy).toBeDisabled()
    expect(busy).toHaveAttribute('aria-busy', 'true')
    expect(busy).toHaveTextContent('Requesting...')
    expect(document.activeElement === busy || document.activeElement === document.body).toBe(true)
  })

  it('a double click sends one POST', async () => {
    requestDocumentIndexing.mockReturnValue(new Promise(() => {}))
    const user = await showNotQueued()

    await user.dblClick(button('Index now (file1.txt)'))

    expect(requestDocumentIndexing).toHaveBeenCalledTimes(1)
  })

  it('queued: the snapshot is shown through the readiness text, with the fixed request message', async () => {
    requestDocumentIndexing.mockResolvedValue(reply(1, 'queued', PENDING))
    const user = await showNotQueued()

    await user.click(button('Index now (file1.txt)'))

    expect(await screen.findByText('Index status: Waiting to be indexed')).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent(QUEUED_NOTE)
    expect(button('Request indexing again (file1.txt)')).toBeEnabled()
    expect(screen.queryByText(/started|finished|completed indexing/i)).not.toBeInTheDocument()
    expect(getIndexingStatus).toHaveBeenCalledTimes(1) // a good answer needs no GET
  })

  it.each([
    ['indexing', INDEXING, 'Index status: Indexing in progress'],
    ['indexed', {}, 'Index status: Indexed'],
    ['failed', FAILED, 'Index status: Indexing failed'],
  ])('queued with a snapshot that already shows %s is shown as that', async (name, extra, text) => {
    requestDocumentIndexing.mockResolvedValue(reply(1, 'queued', extra))
    const user = await showNotQueued()

    await user.click(button('Index now (file1.txt)'))

    expect(await screen.findByText(text)).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent(QUEUED_NOTE)
  })

  it('already_running: its message, the status, and no button', async () => {
    requestDocumentIndexing.mockResolvedValue(reply(1, 'already_running', INDEXING))
    const user = await showNotQueued()

    await user.click(button('Index now (file1.txt)'))

    expect(await screen.findByText('Index status: Indexing in progress')).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('Indexing is already in progress.')
    expect(screen.queryByRole('button', { name: /\(file1\.txt\)/ })).not.toBeInTheDocument()
  })

  it('already_indexed: its message, the status, and no button', async () => {
    requestDocumentIndexing.mockResolvedValue(reply(1, 'already_indexed'))
    const user = await showNotQueued()

    await user.click(button('Index now (file1.txt)'))

    expect(await screen.findByText('Index status: Indexed')).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('This document is already indexed.')
    expect(screen.queryByRole('button', { name: /\(file1\.txt\)/ })).not.toBeInTheDocument()
  })

  it('never claims retrieval or guarantees', async () => {
    requestDocumentIndexing.mockResolvedValue(reply(1, 'already_indexed'))
    const user = await showNotQueued()
    await user.click(button('Index now (file1.txt)'))
    await screen.findByText('This document is already indexed.')

    expect(screen.queryByText(/cited|retriev|guarantee|will be used/i)).not.toBeInTheDocument()
  })
})

describe('failures show fixed text, never the backend text', () => {
  async function clickAndFail(error, extra = {}) {
    answerStatuses({ 1: NOT_QUEUED, ...extra })
    requestDocumentIndexing.mockRejectedValue(error)
    listDocuments.mockResolvedValue([row(1)])
    const user = userEvent.setup()
    render(<Documents />)
    await user.click(await screen.findByRole('button', { name: 'Index now (file1.txt)' }))
    await settle()
  }

  it('404', async () => {
    await clickAndFail(apiErrorFrom(404, { detail: 'Document not found' }))

    expect(screen.getByRole('alert')).toHaveTextContent(
      'This document no longer exists. Refresh the page to update the list.',
    )
    expect(getIndexingStatus).toHaveBeenCalledTimes(1)
    expect(button('Index now (file1.txt)')).toBeEnabled()
  })

  it.each([
    ['Text extraction has not finished yet', 'Text extraction has not finished. Refresh the page and check the document status.'],
    ['Text extraction failed for this document', 'Text extraction failed. Check the document before requesting indexing again.'],
    ['This document has no extracted text', 'No extracted text is available. Check the document before requesting indexing again.'],
  ])('409 %j', async (detail, text) => {
    await clickAndFail(apiErrorFrom(409, { detail }))

    expect(screen.getByRole('alert')).toHaveTextContent(text)
    expect(screen.queryByText(detail)).not.toBeInTheDocument()
    expect(getIndexingStatus).toHaveBeenCalledTimes(1)
  })

  it('409 "state changed": the fixed text, exactly one more GET, and its answer shown', async () => {
    // The first GET (on load) says not queued; the one after the 409 says indexing.
    getIndexingStatus
      .mockResolvedValueOnce(snapshot(1, NOT_QUEUED))
      .mockResolvedValue(snapshot(1, INDEXING))
    requestDocumentIndexing.mockRejectedValue(apiErrorFrom(409, { detail: 'Indexing state changed; please retry' }))
    listDocuments.mockResolvedValue([row(1)])
    const user = userEvent.setup()
    render(<Documents />)
    await user.click(await screen.findByRole('button', { name: 'Index now (file1.txt)' }))
    await settle()
    await settle()

    expect(screen.getByRole('alert')).toHaveTextContent(
      'The indexing state changed while sending the request. Its latest status is being checked.',
    )
    expect(getIndexingStatus).toHaveBeenCalledTimes(2)
    expect(await screen.findByText('Index status: Indexing in progress')).toBeInTheDocument()
    expect(requestDocumentIndexing).toHaveBeenCalledTimes(1) // never retried
  })

  it('409 with a text it does not know', async () => {
    await clickAndFail(apiErrorFrom(409, { detail: '<img src=x onerror=alert(1)> surprise' }))

    expect(screen.getByRole('alert')).toHaveTextContent('The document is not in a state where indexing can be requested.')
    expect(screen.queryByText(/surprise/)).not.toBeInTheDocument()
    expect(document.querySelector('img')).toBeNull()
  })

  it('429, without a promised wait and without a retry', async () => {
    vi.useFakeTimers()
    answerStatuses({ 1: NOT_QUEUED })
    requestDocumentIndexing.mockRejectedValue(apiErrorFrom(429, { error: 'Rate limit exceeded: 5 per 1 minute' }))
    listDocuments.mockResolvedValue([row(1)])
    render(<Documents />)
    await tick(0)

    fireEvent.click(button('Index now (file1.txt)'))
    await tick(0)
    await tick(600_000)

    expect(screen.getByRole('alert')).toHaveTextContent(
      'Too many indexing requests have been made. Please try again later.',
    )
    expect(screen.queryByText(/\d+ (seconds|minutes)|5 per/)).not.toBeInTheDocument()
    expect(requestDocumentIndexing).toHaveBeenCalledTimes(1)
    expect(getIndexingStatus).toHaveBeenCalledTimes(1)
  })

  it.each([
    ['a network error', new ApiError('Unable to connect to the server.', 0, { kind: 'network' })],
    ['a 500 with a hostile body', apiErrorFrom(500, { detail: '<b>internal</b> <img src=x onerror=alert(1)>' })],
    ['a non-JSON success body', new ApiError('Something went wrong.', 202, { kind: 'unknown' })],
  ])('%s: unconfirmed, then exactly one GET', async (name, error) => {
    await clickAndFail(error)

    expect(screen.getByRole('alert')).toHaveTextContent(
      "The indexing request could not be confirmed. The document's status is being checked.",
    )
    expect(screen.queryByText(/internal/)).not.toBeInTheDocument()
    expect(document.querySelector('img')).toBeNull()
    expect(getIndexingStatus).toHaveBeenCalledTimes(2)
  })

  it('a malformed success body is unconfirmed too, and is not applied', async () => {
    answerStatuses({ 1: NOT_QUEUED })
    requestDocumentIndexing.mockResolvedValue({ outcome: 'already_indexed', indexing: snapshot(1, PENDING) })
    listDocuments.mockResolvedValue([row(1)])
    const user = userEvent.setup()
    render(<Documents />)
    await user.click(await screen.findByRole('button', { name: 'Index now (file1.txt)' }))
    await settle()

    expect(screen.getByRole('alert')).toHaveTextContent('The indexing request could not be confirmed.')
    expect(screen.queryByText('This document is already indexed.')).not.toBeInTheDocument()
    expect(getIndexingStatus).toHaveBeenCalledTimes(2)
  })

  it('unconfirmed and the GET fails too: the last snapshot and the message stay', async () => {
    // The first GET (on load) answers; the one after the failed POST fails too.
    getIndexingStatus
      .mockResolvedValueOnce(snapshot(1, NOT_QUEUED))
      .mockRejectedValue(apiErrorFrom(500, { detail: 'Internal server error' }))
    requestDocumentIndexing.mockRejectedValue(apiErrorFrom(500, { detail: 'Internal server error' }))
    listDocuments.mockResolvedValue([row(1)])
    const user = userEvent.setup()
    render(<Documents />)
    await user.click(await screen.findByRole('button', { name: 'Index now (file1.txt)' }))
    await settle()
    await settle()

    expect(screen.getByText('Index status: Not indexed yet')).toBeInTheDocument()
    expect(screen.getByRole('alert')).toHaveTextContent('could not be confirmed')
    expect(screen.queryByText(/could not be checked/)).not.toBeInTheDocument()
    expect(button('Index now (file1.txt)')).toBeEnabled()
    expect(getIndexingStatus).toHaveBeenCalledTimes(2)
  })

  it('anything else', async () => {
    await clickAndFail(apiErrorFrom(403, { detail: 'Forbidden' }))

    expect(screen.getByRole('alert')).toHaveTextContent('Indexing could not be requested.')
    expect(screen.queryByText('Forbidden')).not.toBeInTheDocument()
  })

  it('a 401 is silent: no message, the button is usable again, the session layer does the rest', async () => {
    await clickAndFail(new ApiError('Invalid token', 401, { kind: 'unauthorized' }))

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.getByRole('status')).toBeEmptyDOMElement()
    expect(button('Index now (file1.txt)')).toBeEnabled()
    expect(getIndexingStatus).toHaveBeenCalledTimes(1)
  })

  it('a failure message goes away when the person clicks again', async () => {
    answerStatuses({ 1: NOT_QUEUED })
    requestDocumentIndexing.mockRejectedValueOnce(apiErrorFrom(429, { error: 'x' })).mockReturnValue(new Promise(() => {}))
    listDocuments.mockResolvedValue([row(1)])
    const user = userEvent.setup()
    render(<Documents />)
    await user.click(await screen.findByRole('button', { name: 'Index now (file1.txt)' }))
    await settle()
    expect(screen.getByRole('alert')).toBeInTheDocument()

    await user.click(button('Index now (file1.txt)'))

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(button('Requesting... (file1.txt)')).toBeDisabled()
  })
})

describe('several documents', () => {
  it('post independently: each button has its own name, state and result', async () => {
    const first = deferred()
    answerStatuses({ 1: NOT_QUEUED, 2: FAILED })
    requestDocumentIndexing.mockImplementation((id) =>
      id === 1 ? first.promise : Promise.resolve(reply(2, 'queued', PENDING)),
    )
    listDocuments.mockResolvedValue([row(1), row(2)])
    const user = userEvent.setup()
    render(<Documents />)
    await screen.findByRole('button', { name: 'Index now (file1.txt)' })

    await user.click(button('Index now (file1.txt)'))
    await user.click(button('Retry indexing (file2.txt)'))
    await settle()

    expect(requestDocumentIndexing.mock.calls.map(([id]) => id).sort()).toEqual([1, 2])
    expect(button('Requesting... (file1.txt)')).toBeDisabled()
    expect(button('Request indexing again (file2.txt)')).toBeEnabled()
    expect(screen.getByText('Index status: Waiting to be indexed')).toBeInTheDocument()

    await act(async () => first.resolve(reply(1, 'already_indexed')))

    expect(screen.getByText('Index status: Indexed')).toBeInTheDocument()
    expect(screen.getByText('Index status: Waiting to be indexed')).toBeInTheDocument()
  })
})

describe('the document changes while a POST is in flight', () => {
  it('deleting it aborts the POST, and its late answer shows nothing', async () => {
    const pending = deferred()
    answerStatuses({ 1: NOT_QUEUED, 2: NOT_QUEUED })
    requestDocumentIndexing.mockReturnValue(pending.promise)
    deleteDocument.mockResolvedValue(undefined)
    listDocuments.mockResolvedValue([row(1), row(2)])
    const user = userEvent.setup()
    render(<Documents />)
    await user.click(await screen.findByRole('button', { name: 'Index now (file1.txt)' }))
    const signal = requestDocumentIndexing.mock.calls[0][1].signal
    expect(signal.aborted).toBe(false)

    await user.click(screen.getAllByRole('button', { name: 'Delete' })[0])
    await settle()
    expect(signal.aborted).toBe(true)
    await act(async () => pending.resolve(reply(1, 'queued', PENDING)))

    expect(screen.queryByText('file1.txt')).not.toBeInTheDocument()
    expect(screen.queryByText(QUEUED_NOTE)).not.toBeInTheDocument()
    expect(button('Index now (file2.txt)')).toBeEnabled()
  })

  it('completed → pending through a PATCH response aborts the POST and hides the button and message', async () => {
    const pending = deferred()
    answerStatuses({ 1: NOT_QUEUED })
    requestDocumentIndexing.mockReturnValue(pending.promise)
    updateDocument.mockResolvedValue(row(1, 'pending', { filename: 'renamed.txt' }))
    getDocument.mockResolvedValue(row(1, 'pending'))
    listDocuments.mockResolvedValue([row(1)])
    const user = userEvent.setup()
    render(<Documents />)
    await user.click(await screen.findByRole('button', { name: 'Index now (file1.txt)' }))
    const signal = requestDocumentIndexing.mock.calls[0][1].signal

    await user.click(screen.getByRole('button', { name: 'Edit' }))
    await user.click(screen.getByRole('button', { name: 'Save' }))
    await settle()
    expect(signal.aborted).toBe(true)
    await act(async () => pending.resolve(reply(1, 'queued', PENDING)))

    expect(screen.getByText('Status: Pending')).toBeInTheDocument()
    expect(screen.queryByText(/Index status/)).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /\((renamed|file1)\.txt\)/ })).not.toBeInTheDocument()
    expect(screen.queryByText(QUEUED_NOTE)).not.toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('leaving the page aborts the POST and reports nothing', async () => {
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
    const pending = deferred()
    answerStatuses({ 1: NOT_QUEUED })
    requestDocumentIndexing.mockReturnValue(pending.promise)
    listDocuments.mockResolvedValue([row(1)])
    const user = userEvent.setup()
    const { unmount } = render(<Documents />)
    await user.click(await screen.findByRole('button', { name: 'Index now (file1.txt)' }))
    const signal = requestDocumentIndexing.mock.calls[0][1].signal

    unmount()
    await act(async () => pending.resolve(reply(1, 'queued', PENDING)))

    expect(signal.aborted).toBe(true)
    expect(errorSpy).not.toHaveBeenCalled()
  })

  it('an edit that keeps it completed does not disturb the POST', async () => {
    const pending = deferred()
    answerStatuses({ 1: NOT_QUEUED })
    requestDocumentIndexing.mockReturnValue(pending.promise)
    updateDocument.mockResolvedValue(row(1, 'completed', { filename: 'renamed.txt' }))
    listDocuments.mockResolvedValue([row(1)])
    const user = userEvent.setup()
    render(<Documents />)
    await user.click(await screen.findByRole('button', { name: 'Index now (file1.txt)' }))
    const signal = requestDocumentIndexing.mock.calls[0][1].signal

    await user.click(screen.getByRole('button', { name: 'Edit' }))
    await user.click(screen.getByRole('button', { name: 'Save' }))
    await settle()

    expect(signal.aborted).toBe(false)
    expect(await screen.findByText('renamed.txt')).toBeInTheDocument()
    expect(button('Requesting... (renamed.txt)')).toBeDisabled()
    await act(async () => pending.resolve(reply(1, 'queued', PENDING)))
    expect(screen.getByText(QUEUED_NOTE).closest('[role="status"]')).not.toBeNull()
  })
})

describe('accessibility and StrictMode', () => {
  it('has a polite status region and shows errors in an alert', async () => {
    answerStatuses({ 1: NOT_QUEUED })
    requestDocumentIndexing.mockResolvedValue(reply(1, 'queued', PENDING))
    listDocuments.mockResolvedValue([row(1)])
    const user = userEvent.setup()
    render(<Documents />)
    expect(await screen.findByRole('status')).toBeEmptyDOMElement()

    await user.click(await screen.findByRole('button', { name: 'Index now (file1.txt)' }))

    expect(await screen.findByText(QUEUED_NOTE)).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent(QUEUED_NOTE)
  })

  it('works under StrictMode: one live POST per click, and the answer is shown', async () => {
    answerStatuses({ 1: NOT_QUEUED })
    requestDocumentIndexing.mockResolvedValue(reply(1, 'queued', PENDING))
    listDocuments.mockResolvedValue([row(1)])
    const user = userEvent.setup()
    render(
      <StrictMode>
        <Documents />
      </StrictMode>,
    )

    await user.click(await screen.findByRole('button', { name: 'Index now (file1.txt)' }))

    expect(await screen.findByText('Index status: Waiting to be indexed')).toBeInTheDocument()
    expect(requestDocumentIndexing).toHaveBeenCalledTimes(1)
    expect(requestDocumentIndexing.mock.calls[0][1].signal.aborted).toBe(false)
  })
})

describe('searchable after a request', () => {
  it('an already_indexed answer to a click reads that one document and shows "Index ready"', async () => {
    answerStatuses({ 1: NOT_QUEUED })
    requestDocumentIndexing.mockResolvedValue(reply(1, 'already_indexed', {}))
    getDocument.mockResolvedValue(row(1, 'completed', { searchable: true }))
    listDocuments.mockResolvedValue([row(1, 'completed', { searchable: false })])
    const user = userEvent.setup()
    render(<Documents />)

    await user.click(await screen.findByRole('button', { name: 'Index now (file1.txt)' }))

    expect(await screen.findByText('Index ready')).toBeInTheDocument()
    expect(getDocument).toHaveBeenCalledTimes(1)
    expect(getDocument).toHaveBeenCalledWith(1)
    expect(listDocuments).toHaveBeenCalledTimes(1)
  })

  it('a queued answer is not terminal: nothing is read again and there is no badge', async () => {
    answerStatuses({ 1: NOT_QUEUED })
    requestDocumentIndexing.mockResolvedValue(reply(1, 'queued', PENDING))
    listDocuments.mockResolvedValue([row(1, 'completed', { searchable: false })])
    const user = userEvent.setup()
    render(<Documents />)

    await user.click(await screen.findByRole('button', { name: 'Index now (file1.txt)' }))

    expect(await screen.findByText('Index status: Waiting to be indexed')).toBeInTheDocument()
    expect(getDocument).not.toHaveBeenCalled()
    expect(screen.queryByText('Index ready')).not.toBeInTheDocument()
  })
})

describe('searchable: an older read never overwrites a newer one', () => {
  it('outcome A is asked about, then outcome B; B answers first, A answers later and is discarded', async () => {
    // A: failed, attempt 1. The row says true, so A (expects false) disagrees and starts read 1.
    const FAILED_A = { ...FAILED, indexing_attempt: 1 }
    // B: failed again, attempt 2 (a new outcome with a new key). The row still says true, so read 2.
    const FAILED_B = { ...FAILED, indexing_attempt: 2 }
    const readA = deferred()
    const readB = deferred()
    getDocument.mockReturnValueOnce(readA.promise).mockReturnValueOnce(readB.promise)
    answerStatuses({ 1: FAILED_A })
    requestDocumentIndexing.mockResolvedValue(reply(1, 'queued', FAILED_B))
    listDocuments.mockResolvedValue([row(1, 'completed', { searchable: true })])
    const user = userEvent.setup()
    render(<Documents />)

    expect(await screen.findByText('Index ready')).toBeInTheDocument()
    await user.click(await screen.findByRole('button', { name: 'Retry indexing (file1.txt)' }))
    await settle()
    expect(getDocument).toHaveBeenCalledTimes(2)

    // B answers first: searchable is false, so the badge goes away.
    await act(async () => readB.resolve(row(1, 'completed', { searchable: false })))
    expect(screen.queryByText('Index ready')).not.toBeInTheDocument()

    // A answers last with the opposite value; it is stale and must not bring the badge back.
    await act(async () => readA.resolve(row(1, 'completed', { searchable: true })))
    await settle()

    expect(screen.queryByText('Index ready')).not.toBeInTheDocument()
    expect(getDocument).toHaveBeenCalledTimes(2)
  })
})
