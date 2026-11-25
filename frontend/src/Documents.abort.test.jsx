// A request that was cancelled on purpose (the session ended, kind "aborted") is not a failure:
// the Documents page must show no error for it and must not stay busy. These tests cover all six
// places in Documents.jsx that handle a failed request (list, create, upload, update, delete and
// the status polling), and check that a genuine failure at each of them is still shown.
import { act, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ApiError } from './apiErrors'
import {
  createDocument,
  deleteDocument,
  getDocument,
  listDocuments,
  updateDocument,
  uploadDocument,
} from './api'
import Documents from './Documents'

// The page talks to the server only through api.js, which is replaced here. The errors are built
// from the real ApiError, so the page's own isAbortError check is what is being exercised.
vi.mock('./api', () => ({
  createDocument: vi.fn(),
  deleteDocument: vi.fn(),
  getDocument: vi.fn(),
  getIndexingStatus: vi.fn(),
  listDocuments: vi.fn(),
  requestDocumentIndexing: vi.fn(),
  updateDocument: vi.fn(),
  uploadDocument: vi.fn(),
}))

const CANCELLED = 'Request cancelled.'
const GENUINE = 'The server exploded.'

const aborted = () => new ApiError(CANCELLED, 0, { kind: 'aborted' })
const genuine = () => new ApiError(GENUINE, 500, { kind: 'unknown' })

const existing = { id: 1, filename: 'report.txt', description: 'old', processing_status: null }

// Lets pending promises and the state updates they cause finish.
const settle = () => act(async () => {})

beforeEach(() => {
  listDocuments.mockResolvedValue([existing])
  vi.spyOn(window, 'confirm').mockReturnValue(true)
})

afterEach(() => {
  vi.useRealTimers()
})

// For each place that can fail: how to make the user trigger it, the api function it calls, and
// the text that shows the page is busy with it.
const SITES = [
  {
    name: 'create',
    mock: createDocument,
    busy: 'Creating...',
    idle: 'Create Document',
    trigger: async (user) => {
      await user.type(screen.getByLabelText('Filename'), 'new.txt')
      await user.click(screen.getByRole('button', { name: 'Create Document' }))
    },
  },
  {
    name: 'upload',
    mock: uploadDocument,
    busy: 'Uploading...',
    idle: 'Upload Document',
    trigger: async (user) => {
      await user.upload(screen.getByLabelText('File'), new File(['hello'], 'a.txt', { type: 'text/plain' }))
      await user.click(screen.getByRole('button', { name: 'Upload Document' }))
    },
  },
  {
    name: 'update',
    mock: updateDocument,
    busy: 'Saving...',
    idle: 'Save',
    trigger: async (user) => {
      await user.click(await screen.findByRole('button', { name: 'Edit' }))
      await user.click(screen.getByRole('button', { name: 'Save' }))
    },
  },
  {
    name: 'delete',
    mock: deleteDocument,
    busy: 'Deleting...',
    idle: 'Delete',
    trigger: async (user) => {
      await user.click(await screen.findByRole('button', { name: 'Delete' }))
    },
  },
]

describe('a cancelled request is not shown as an error', () => {
  it('loading the list: no error, and the loading message goes away', async () => {
    listDocuments.mockRejectedValue(aborted())

    render(<Documents />)
    await settle()

    expect(screen.queryByText(CANCELLED)).not.toBeInTheDocument()
    expect(screen.queryByText('Loading documents...')).not.toBeInTheDocument()
  })

  it.each(SITES)('$name: no error, and the button is usable again', async (site) => {
    site.mock.mockRejectedValue(aborted())
    const user = userEvent.setup()
    render(<Documents />)
    await screen.findByText('report.txt')

    await site.trigger(user)
    await settle()

    expect(site.mock).toHaveBeenCalledTimes(1)
    expect(screen.queryByText(CANCELLED)).not.toBeInTheDocument()
    expect(screen.queryByText(site.busy)).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: site.idle })).toBeEnabled()
  })
})

describe('a genuine failure is still shown', () => {
  it('loading the list', async () => {
    listDocuments.mockRejectedValue(genuine())

    render(<Documents />)

    expect(await screen.findByText(GENUINE)).toBeInTheDocument()
  })

  it.each(SITES)('$name', async (site) => {
    site.mock.mockRejectedValue(genuine())
    const user = userEvent.setup()
    render(<Documents />)
    await screen.findByText('report.txt')

    await site.trigger(user)

    expect(await screen.findByText(GENUINE)).toBeInTheDocument()
    expect(screen.queryByText(site.busy)).not.toBeInTheDocument()
  })
})

describe('status polling', () => {
  const POLL_FAILURE_NOTE =
    'Some document statuses could not be updated. Refresh the page to check again.'
  const pending = { id: 1, filename: 'report.txt', description: '', processing_status: 'pending' }
  const completed = { ...pending, processing_status: 'completed', processing_error: null }

  // Mounts the page with one pending document under fake timers, ready to be ticked.
  async function mountWithPendingDocument() {
    vi.useFakeTimers()
    listDocuments.mockResolvedValue([pending])
    render(<Documents />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(screen.getByText('Status: Pending')).toBeInTheDocument()
  }

  const tick = () =>
    act(async () => {
      await vi.advanceTimersByTimeAsync(3000)
    })

  it('does not count cancelled requests as failures, and keeps polling', async () => {
    // More cancelled answers than the three failures that would stop polling.
    getDocument
      .mockRejectedValueOnce(aborted())
      .mockRejectedValueOnce(aborted())
      .mockRejectedValueOnce(aborted())
      .mockRejectedValueOnce(aborted())
      .mockRejectedValueOnce(aborted())
      .mockResolvedValue(completed)
    await mountWithPendingDocument()

    for (let i = 0; i < 6; i += 1) {
      await tick()
    }

    expect(getDocument).toHaveBeenCalledTimes(6)
    expect(screen.getByText('Status: Completed')).toBeInTheDocument()
    expect(screen.queryByText(POLL_FAILURE_NOTE)).not.toBeInTheDocument()
    expect(screen.queryByText(CANCELLED)).not.toBeInTheDocument()
  })

  it('gives up after three genuine failures in a row, with a note, and stops asking', async () => {
    getDocument.mockRejectedValue(genuine())
    await mountWithPendingDocument()

    for (let i = 0; i < 6; i += 1) {
      await tick()
    }

    expect(getDocument).toHaveBeenCalledTimes(3)
    expect(screen.getByText(POLL_FAILURE_NOTE)).toBeInTheDocument()
  })

  it('shows nothing for one genuine failure below the limit', async () => {
    getDocument.mockRejectedValueOnce(genuine()).mockResolvedValue(completed)
    await mountWithPendingDocument()

    await tick()
    expect(screen.queryByText(POLL_FAILURE_NOTE)).not.toBeInTheDocument()
    await tick()

    expect(getDocument).toHaveBeenCalledTimes(2)
    expect(screen.getByText('Status: Completed')).toBeInTheDocument()
    expect(screen.queryByText(POLL_FAILURE_NOTE)).not.toBeInTheDocument()
    expect(screen.queryByText(GENUINE)).not.toBeInTheDocument()
  })
})
