// FI-3.2: the actions of the Documents page (delete, edit, upload) and what the page says about
// them. Each test is named after the acceptance criterion it checks. Tests marked "guard" describe
// behaviour that already holds and must keep holding.
import { act, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  deleteDocument,
  getDocument,
  listDocuments,
  updateDocument,
  uploadDocument,
} from './api'
import { ApiError } from './apiErrors'
import Documents from './Documents'

// The page talks to the server only through api.js, which is replaced here.
vi.mock('./api', () => ({
  deleteDocument: vi.fn(),
  getDocument: vi.fn(),
  getIndexingStatus: vi.fn(),
  listDocuments: vi.fn(),
  requestDocumentIndexing: vi.fn(),
  updateDocument: vi.fn(),
  uploadDocument: vi.fn(),
}))

// The texts the page must show. The implementation has to match them exactly.
const GONE_NOTICE = 'This document no longer exists and was removed from the list.'
const EMPTY_LIST = 'You have no documents yet.'
const BLANK_FILENAME = 'Filename cannot be empty.'

const UPDATED = 'Document updated successfully!'
const UPLOADED = 'Document uploaded successfully!'
const LOADING = 'Loading documents...'
const FAILED = 'The server exploded.'

// processing_status null: no polling and no indexing requests, and so no per-row live regions.
const row = (id, filename, extra = {}) => ({
  id,
  filename,
  description: '',
  processing_status: null,
  processing_error: null,
  ...extra,
})
const alpha = row(1, 'alpha.txt', { description: 'first notes' })
const beta = row(2, 'beta.txt', { description: 'second notes' })
const gamma = row(3, 'gamma.txt')

const failure = (status = 500, message = FAILED, kind = 'server_error') =>
  new ApiError(message, status, { kind })
const notFound = () => failure(404, 'Document not found', 'not_found')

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

const heading = (filename) => screen.queryByRole('heading', { level: 2, name: filename })
const rowOf = (filename) => within(heading(filename).parentElement)
const button = (filename, name) => rowOf(filename).getByRole('button', { name })

const editorTitle = () => screen.queryByRole('heading', { name: 'Edit Document' })
const filenameField = () => screen.getByLabelText('Filename')
const descriptionField = () => screen.getByLabelText('Description', { selector: '#edit-description' })

async function openPage(documents = [alpha, beta, gamma]) {
  listDocuments.mockResolvedValue(documents)
  const user = userEvent.setup()
  render(<Documents />)
  await settle()
  return user
}

const openEditor = (user, filename) => user.click(button(filename, 'Edit'))
const save = (user) => user.click(screen.getByRole('button', { name: 'Save' }))
const remove = (user, filename) => user.click(button(filename, 'Delete'))

async function upload(user, name = 'new.txt') {
  await user.upload(screen.getByLabelText('File'), new File(['hello'], name, { type: 'text/plain' }))
  await user.click(screen.getByRole('button', { name: 'Upload Document' }))
}

beforeEach(() => {
  // clearMocks only forgets calls; implementations have to be reset here.
  for (const mock of [deleteDocument, getDocument, listDocuments, updateDocument, uploadDocument]) {
    mock.mockReset()
  }
  vi.spyOn(window, 'confirm').mockReturnValue(true)
})

afterEach(() => {
  vi.useRealTimers()
})

describe('D1: one deletion at a time', () => {
  it('shows "Deleting..." on the target row only, and disables the other Delete buttons', async () => {
    deleteDocument.mockReturnValue(deferred().promise)
    const user = await openPage()

    await remove(user, 'beta.txt')

    expect(button('beta.txt', 'Deleting...')).toBeDisabled()
    expect(screen.getAllByRole('button', { name: 'Deleting...' })).toHaveLength(1)
    expect(button('alpha.txt', 'Delete')).toBeDisabled()
    expect(button('gamma.txt', 'Delete')).toBeDisabled()
  })

  it('guard: no second deletion can be started while one is active', async () => {
    deleteDocument.mockReturnValue(deferred().promise)
    const user = await openPage()

    await remove(user, 'alpha.txt')
    // Whatever the other row's button is called at this moment, clicking it must do nothing.
    await user.click(rowOf('beta.txt').getByRole('button', { name: /^Delet/ }))

    expect(window.confirm).toHaveBeenCalledTimes(1)
    expect(deleteDocument).toHaveBeenCalledTimes(1)
    expect(deleteDocument).toHaveBeenCalledWith(1)
  })

  it.each([
    ['succeeds', (request) => request.resolve(null)],
    ['fails', (request) => request.reject(failure())],
  ])('guard: every remaining Delete button works again after the deletion %s', async (_, finish) => {
    const request = deferred()
    deleteDocument.mockReturnValue(request.promise)
    const user = await openPage()

    await remove(user, 'alpha.txt')
    await act(async () => finish(request))

    expect(screen.queryByRole('button', { name: 'Deleting...' })).not.toBeInTheDocument()
    for (const deleteButton of screen.getAllByRole('button', { name: 'Delete' })) {
      expect(deleteButton).toBeEnabled()
    }
  })
})

describe('D2: a new action clears the earlier success and action messages', () => {
  it('a failed delete removes the earlier "updated" message', async () => {
    updateDocument.mockResolvedValue(alpha)
    deleteDocument.mockRejectedValue(failure())
    const user = await openPage()
    await openEditor(user, 'alpha.txt')
    await save(user)
    expect(screen.getByText(UPDATED)).toBeInTheDocument()

    await remove(user, 'beta.txt')

    expect(await screen.findByText(FAILED)).toBeInTheDocument()
    expect(screen.queryByText(UPDATED)).not.toBeInTheDocument()
  })

  it('a successful delete removes the earlier "updated" message', async () => {
    updateDocument.mockResolvedValue(alpha)
    deleteDocument.mockResolvedValue(null)
    const user = await openPage()
    await openEditor(user, 'alpha.txt')
    await save(user)

    await remove(user, 'beta.txt')

    expect(heading('beta.txt')).not.toBeInTheDocument()
    expect(screen.queryByText(UPDATED)).not.toBeInTheDocument()
  })

  it('a failed save removes the earlier "uploaded" message', async () => {
    uploadDocument.mockResolvedValue(row(9, 'new.txt'))
    updateDocument.mockRejectedValue(failure())
    const user = await openPage()
    await upload(user)
    expect(screen.getByText(UPLOADED)).toBeInTheDocument()

    await openEditor(user, 'alpha.txt')
    await save(user)

    expect(await screen.findByText(FAILED)).toBeInTheDocument()
    expect(screen.queryByText(UPLOADED)).not.toBeInTheDocument()
  })

  it.each([
    ['delete', (user) => remove(user, 'beta.txt'), deleteDocument],
    [
      'save',
      async (user) => {
        await openEditor(user, 'beta.txt')
        await save(user)
      },
      updateDocument,
    ],
    ['upload', (user) => upload(user), uploadDocument],
  ])('a new %s removes an earlier action error before the answer arrives', async (_, start, mock) => {
    deleteDocument.mockRejectedValueOnce(failure())
    const user = await openPage()
    await remove(user, 'alpha.txt')
    expect(screen.getByText(FAILED)).toBeInTheDocument()

    mock.mockReturnValue(deferred().promise)
    await start(user)

    expect(screen.queryByText(FAILED)).not.toBeInTheDocument()
  })

  const UPLOAD_REFUSED = 'The upload was refused.'

  // Leaves the page showing the error of a failed upload.
  async function openPageWithUploadError() {
    uploadDocument.mockRejectedValueOnce(failure(500, UPLOAD_REFUSED))
    const user = await openPage()
    await upload(user)
    expect(screen.getByText(UPLOAD_REFUSED)).toBeInTheDocument()
    return user
  }

  it.each([
    ['delete', (user) => remove(user, 'beta.txt'), deleteDocument],
    [
      'save',
      async (user) => {
        await openEditor(user, 'beta.txt')
        await save(user)
      },
      updateDocument,
    ],
  ])('a new %s removes an earlier upload error before the answer arrives', async (_, start, mock) => {
    const user = await openPageWithUploadError()
    mock.mockReturnValue(deferred().promise)

    await start(user)

    expect(mock).toHaveBeenCalledTimes(1)
    expect(screen.queryByText(UPLOAD_REFUSED)).not.toBeInTheDocument()
  })

  it('guard: a new upload removes an earlier upload error before the answer arrives', async () => {
    const user = await openPageWithUploadError()
    uploadDocument.mockReturnValue(deferred().promise)

    await upload(user)

    expect(uploadDocument).toHaveBeenCalledTimes(2)
    expect(screen.queryByText(UPLOAD_REFUSED)).not.toBeInTheDocument()
  })

  // Stale messages go when the next action STARTS: each is checked while the answer is still
  // outstanding, and the new result is checked after it arrives.
  const STALE_MESSAGES = [
    [
      'an action error',
      FAILED,
      async (user) => {
        deleteDocument.mockRejectedValueOnce(failure())
        await remove(user, 'gamma.txt')
      },
    ],
    [
      'a success message',
      UPDATED,
      async (user) => {
        updateDocument.mockResolvedValueOnce(gamma)
        await openEditor(user, 'gamma.txt')
        await save(user)
      },
    ],
  ]

  describe.each(STALE_MESSAGES)('with %s on the page', (_, staleText, produce) => {
    it('a delayed delete removes it before the answer, then removes the row', async () => {
      const user = await openPage()
      await produce(user)
      expect(screen.getByText(staleText)).toBeInTheDocument()
      const request = deferred()
      deleteDocument.mockReturnValueOnce(request.promise)

      await remove(user, 'beta.txt')

      expect(deleteDocument).toHaveBeenLastCalledWith(2)
      expect(button('beta.txt', 'Deleting...')).toBeDisabled()
      expect(screen.queryByText(staleText)).not.toBeInTheDocument()

      await act(async () => request.resolve(null))

      expect(heading('beta.txt')).not.toBeInTheDocument()
      expect(heading('alpha.txt')).toBeInTheDocument()
      expect(screen.queryByText(FAILED)).not.toBeInTheDocument()
    })

    it('a delayed save removes it before the answer, then shows the saved result', async () => {
      const user = await openPage()
      await produce(user)
      expect(screen.getByText(staleText)).toBeInTheDocument()
      const request = deferred()
      updateDocument.mockReturnValueOnce(request.promise)

      await openEditor(user, 'beta.txt')
      await save(user)

      expect(updateDocument).toHaveBeenLastCalledWith(2, 'beta.txt', 'second notes')
      expect(screen.getByRole('button', { name: 'Saving...' })).toBeDisabled()
      expect(screen.queryByText(staleText)).not.toBeInTheDocument()

      await act(async () => request.resolve({ ...beta, filename: 'beta-renamed.txt' }))

      expect(heading('beta-renamed.txt')).toBeInTheDocument()
      expect(screen.getByText(UPDATED)).toBeInTheDocument()
      expect(editorTitle()).not.toBeInTheDocument()
      expect(screen.queryByText(FAILED)).not.toBeInTheDocument()
    })
  })

  // A message is cleared by any new action, whichever kind of action produced it.
  const EARLIER_MESSAGES = [
    [
      'the "no longer exists" notice',
      GONE_NOTICE,
      async (user) => {
        deleteDocument.mockRejectedValueOnce(notFound())
        await remove(user, 'gamma.txt')
      },
    ],
    [
      'the blank-filename error',
      BLANK_FILENAME,
      async (user) => {
        // Answered, so that a request which should not have been sent cannot crash the page.
        updateDocument.mockResolvedValueOnce(alpha)
        await openEditor(user, 'alpha.txt')
        await user.clear(filenameField())
        await save(user)
      },
    ],
  ]

  describe.each(EARLIER_MESSAGES)('with %s on the page', (_, staleText, produce) => {
    it('a delete removes it as soon as it starts', async () => {
      const user = await openPage()
      await produce(user)
      expect(screen.getByText(staleText)).toBeInTheDocument()
      const request = deferred()
      deleteDocument.mockReturnValueOnce(request.promise)

      await remove(user, 'beta.txt')

      expect(deleteDocument).toHaveBeenLastCalledWith(2)
      expect(screen.queryByText(staleText)).not.toBeInTheDocument()

      await act(async () => request.resolve(null))

      expect(heading('beta.txt')).not.toBeInTheDocument()
      expect(screen.queryByText(staleText)).not.toBeInTheDocument()
    })

    it('an upload removes it as soon as it starts', async () => {
      const user = await openPage()
      await produce(user)
      expect(screen.getByText(staleText)).toBeInTheDocument()
      const request = deferred()
      uploadDocument.mockReturnValueOnce(request.promise)

      await upload(user)

      expect(uploadDocument).toHaveBeenCalledTimes(1)
      expect(screen.queryByText(staleText)).not.toBeInTheDocument()

      await act(async () => request.resolve(row(9, 'new.txt')))

      expect(heading('new.txt')).toBeInTheDocument()
      expect(screen.getByText(UPLOADED)).toBeInTheDocument()
      expect(screen.queryByText(staleText)).not.toBeInTheDocument()
    })
  })

  it('guard: a delayed upload removes an earlier success message before the answer, then reports success', async () => {
    updateDocument.mockResolvedValue(alpha)
    const user = await openPage()
    await openEditor(user, 'alpha.txt')
    await save(user)
    expect(screen.getByText(UPDATED)).toBeInTheDocument()
    const request = deferred()
    uploadDocument.mockReturnValue(request.promise)

    await upload(user)

    expect(uploadDocument).toHaveBeenCalledTimes(1)
    expect(screen.getByRole('button', { name: 'Uploading...' })).toBeDisabled()
    expect(screen.queryByText(UPDATED)).not.toBeInTheDocument()
    expect(screen.queryByText(UPLOADED)).not.toBeInTheDocument()

    await act(async () => request.resolve(row(9, 'new.txt')))

    expect(heading('new.txt')).toBeInTheDocument()
    expect(screen.getByText(UPLOADED)).toBeInTheDocument()
    expect(screen.queryByText(UPDATED)).not.toBeInTheDocument()
  })

  it('guard: declining the delete confirmation is not an action and keeps the message', async () => {
    updateDocument.mockResolvedValue(alpha)
    const user = await openPage()
    await openEditor(user, 'alpha.txt')
    await save(user)

    window.confirm.mockReturnValue(false)
    await remove(user, 'beta.txt')

    expect(deleteDocument).not.toHaveBeenCalled()
    expect(screen.getByText(UPDATED)).toBeInTheDocument()
  })
})

describe('D3: a save closes only its own editor', () => {
  // Saves alpha, leaves the answer outstanding, opens beta's editor and types into it.
  async function saveAlphaThenEditBeta() {
    const request = deferred()
    updateDocument.mockReturnValueOnce(request.promise)
    const user = await openPage()
    await openEditor(user, 'alpha.txt')
    await save(user)
    await openEditor(user, 'beta.txt')
    await user.clear(descriptionField())
    await user.type(descriptionField(), 'half-typed')
    return request
  }

  it('a late successful save leaves the editor of another document open, with what was typed', async () => {
    const request = await saveAlphaThenEditBeta()

    await act(async () => request.resolve({ ...alpha, filename: 'alpha-renamed.txt' }))

    expect(heading('alpha-renamed.txt')).toBeInTheDocument()
    expect(editorTitle()).toBeInTheDocument()
    expect(filenameField()).toHaveValue('beta.txt')
    expect(descriptionField()).toHaveValue('half-typed')
  })

  it('guard: a late failed save leaves the editor of another document open', async () => {
    const request = await saveAlphaThenEditBeta()

    await act(async () => request.reject(failure()))

    expect(screen.getByText(FAILED)).toBeInTheDocument()
    expect(filenameField()).toHaveValue('beta.txt')
    expect(descriptionField()).toHaveValue('half-typed')
  })

  // The same document, but a new editor: the document's id alone cannot tell the two apart.
  it.each([
    ['cancelling it', (user) => user.click(screen.getByRole('button', { name: 'Cancel' }))],
    ['switching to another document', (user) => openEditor(user, 'beta.txt')],
  ])('a late save leaves the reopened editor of the same document open (left by %s)', async (_, leave) => {
    const request = deferred()
    updateDocument.mockReturnValueOnce(request.promise)
    const user = await openPage()
    await openEditor(user, 'alpha.txt')
    await save(user)
    await leave(user)
    await openEditor(user, 'alpha.txt')
    await user.clear(descriptionField())
    await user.type(descriptionField(), 'second visit')

    await act(async () => request.resolve({ ...alpha, description: 'saved the first time' }))

    // The answer of the first save is applied to the row...
    expect(screen.getByText('saved the first time')).toBeInTheDocument()
    // ...and the editor opened afterwards is left alone.
    expect(editorTitle()).toBeInTheDocument()
    expect(filenameField()).toHaveValue('alpha.txt')
    expect(descriptionField()).toHaveValue('second visit')
  })

  it('guard: a successful save closes its own editor', async () => {
    updateDocument.mockResolvedValue({ ...alpha, filename: 'alpha-renamed.txt' })
    const user = await openPage()

    await openEditor(user, 'alpha.txt')
    await save(user)

    expect(editorTitle()).not.toBeInTheDocument()
    expect(heading('alpha-renamed.txt')).toBeInTheDocument()
  })

  it('guard: a failed save keeps its own editor open, with what was typed', async () => {
    updateDocument.mockRejectedValue(failure())
    const user = await openPage()
    await openEditor(user, 'alpha.txt')
    await user.clear(filenameField())
    await user.type(filenameField(), 'wanted.txt')

    await save(user)

    expect(screen.getByText(FAILED)).toBeInTheDocument()
    expect(filenameField()).toHaveValue('wanted.txt')
  })
})

describe('D4: a document that no longer exists on the server', () => {
  it('delete answered 404: the row is removed and a notice says why', async () => {
    deleteDocument.mockRejectedValue(notFound())
    const user = await openPage()

    await remove(user, 'beta.txt')

    expect(heading('beta.txt')).not.toBeInTheDocument()
    expect(screen.getByText(GONE_NOTICE)).toBeInTheDocument()
    expect(screen.queryByText('Document not found')).not.toBeInTheDocument()
    expect(heading('alpha.txt')).toBeInTheDocument()
    expect(heading('gamma.txt')).toBeInTheDocument()
    expect(button('alpha.txt', 'Delete')).toBeEnabled()
  })

  it('save answered 404: the row and its editor are removed and a notice says why', async () => {
    updateDocument.mockRejectedValue(notFound())
    const user = await openPage()

    await openEditor(user, 'beta.txt')
    await save(user)

    expect(heading('beta.txt')).not.toBeInTheDocument()
    expect(editorTitle()).not.toBeInTheDocument()
    expect(screen.getByText(GONE_NOTICE)).toBeInTheDocument()
    expect(screen.queryByText('Document not found')).not.toBeInTheDocument()
    expect(heading('alpha.txt')).toBeInTheDocument()
  })

  it('late save answered 404: that row is removed, the editor of another document stays', async () => {
    const request = deferred()
    updateDocument.mockReturnValueOnce(request.promise)
    const user = await openPage()
    await openEditor(user, 'alpha.txt')
    await save(user)
    await openEditor(user, 'beta.txt')

    await act(async () => request.reject(notFound()))

    expect(heading('alpha.txt')).not.toBeInTheDocument()
    expect(screen.getByText(GONE_NOTICE)).toBeInTheDocument()
    expect(filenameField()).toHaveValue('beta.txt')
  })

  it('the notice is cleared by the next action', async () => {
    deleteDocument.mockRejectedValueOnce(notFound())
    updateDocument.mockReturnValue(deferred().promise)
    const user = await openPage()
    await remove(user, 'beta.txt')
    expect(screen.getByText(GONE_NOTICE)).toBeInTheDocument()

    await openEditor(user, 'alpha.txt')
    await save(user)

    expect(screen.queryByText(GONE_NOTICE)).not.toBeInTheDocument()
  })

  it.each([
    ['a server error', failure()],
    ['a network failure', failure(0, 'Unable to connect to the server.', 'network')],
  ])('guard: delete failing with %s keeps the row and shows the error', async (_, error) => {
    deleteDocument.mockRejectedValue(error)
    const user = await openPage()

    await remove(user, 'beta.txt')

    expect(screen.getByText(error.message)).toBeInTheDocument()
    expect(heading('beta.txt')).toBeInTheDocument()
    expect(screen.queryByText(GONE_NOTICE)).not.toBeInTheDocument()
  })

  it.each([
    ['a validation error', failure(422, 'That name is not allowed.', 'validation')],
    ['a server error', failure()],
    ['a network failure', failure(0, 'Unable to connect to the server.', 'network')],
  ])('guard: save failing with %s keeps the row and the editor', async (_, error) => {
    updateDocument.mockRejectedValue(error)
    const user = await openPage()

    await openEditor(user, 'beta.txt')
    await save(user)

    expect(screen.getByText(error.message)).toBeInTheDocument()
    expect(heading('beta.txt')).toBeInTheDocument()
    expect(editorTitle()).toBeInTheDocument()
    expect(screen.queryByText(GONE_NOTICE)).not.toBeInTheDocument()
  })
})

describe('D5: the empty library message', () => {
  it('is shown after a successful load with no documents', async () => {
    await openPage([])

    expect(screen.getByText(EMPTY_LIST)).toBeInTheDocument()
  })

  it('appears when the last document is deleted', async () => {
    deleteDocument.mockResolvedValue(null)
    const user = await openPage([alpha])
    expect(screen.queryByText(EMPTY_LIST)).not.toBeInTheDocument()

    await remove(user, 'alpha.txt')

    expect(screen.getByText(EMPTY_LIST)).toBeInTheDocument()
  })

  it('disappears when a document is uploaded', async () => {
    uploadDocument.mockResolvedValue(row(9, 'new.txt'))
    const user = await openPage([])
    expect(screen.getByText(EMPTY_LIST)).toBeInTheDocument()

    await upload(user)

    expect(heading('new.txt')).toBeInTheDocument()
    expect(screen.queryByText(EMPTY_LIST)).not.toBeInTheDocument()
  })

  it('guard: is not shown while the list is loading', () => {
    listDocuments.mockReturnValue(deferred().promise)
    render(<Documents />)

    expect(screen.getByText(LOADING)).toBeInTheDocument()
    expect(screen.queryByText(EMPTY_LIST)).not.toBeInTheDocument()
  })

  it('guard: is not shown when the list could not be loaded', async () => {
    listDocuments.mockRejectedValue(failure())
    render(<Documents />)
    await settle()

    expect(screen.getByText(FAILED)).toBeInTheDocument()
    expect(screen.queryByText(EMPTY_LIST)).not.toBeInTheDocument()
  })

  it('guard: is not shown when there are documents', async () => {
    await openPage()

    expect(screen.queryByText(EMPTY_LIST)).not.toBeInTheDocument()
  })
})

describe('D6: editing the filename and description', () => {
  it.each([
    ['empty', ''],
    ['only spaces', '   '],
  ])('a filename that is %s sends no request, says so, and keeps the editor', async (_, value) => {
    // Answered, so that a request which should not have been sent cannot crash the page.
    updateDocument.mockResolvedValue(alpha)
    const user = await openPage()
    await openEditor(user, 'alpha.txt')
    await user.clear(filenameField())
    if (value !== '') {
      await user.type(filenameField(), value)
    }

    await save(user)

    expect(updateDocument).not.toHaveBeenCalled()
    expect(screen.getByText(BLANK_FILENAME)).toBeInTheDocument()
    expect(editorTitle()).toBeInTheDocument()
    expect(filenameField()).toHaveValue(value)
    expect(screen.getByRole('button', { name: 'Save' })).toBeEnabled()
    expect(heading('alpha.txt')).toBeInTheDocument()
  })

  it('a blank filename is an action attempt: old success goes, the error shows, nothing is sent', async () => {
    updateDocument.mockResolvedValue(beta)
    const user = await openPage()
    await openEditor(user, 'beta.txt')
    await save(user)
    expect(screen.getByText(UPDATED)).toBeInTheDocument()
    await openEditor(user, 'alpha.txt')
    await user.clear(filenameField())

    await save(user)

    expect(screen.queryByText(UPDATED)).not.toBeInTheDocument()
    expect(screen.getByText(BLANK_FILENAME)).toBeInTheDocument()
    // Only the earlier, valid save ever reached the server.
    expect(updateDocument).toHaveBeenCalledTimes(1)
  })

  it('a corrected filename is sent and the message goes away', async () => {
    updateDocument.mockResolvedValue({ ...alpha, filename: 'fixed.txt' })
    const user = await openPage()
    await openEditor(user, 'alpha.txt')
    await user.clear(filenameField())
    await save(user)
    expect(screen.getByText(BLANK_FILENAME)).toBeInTheDocument()

    await user.type(filenameField(), 'fixed.txt')
    await save(user)

    expect(updateDocument).toHaveBeenCalledTimes(1)
    expect(updateDocument).toHaveBeenCalledWith(1, 'fixed.txt', 'first notes')
    expect(screen.queryByText(BLANK_FILENAME)).not.toBeInTheDocument()
    expect(heading('fixed.txt')).toBeInTheDocument()
  })

  it('guard: an empty description is sent and clears the existing one', async () => {
    updateDocument.mockResolvedValue({ ...alpha, description: '' })
    const user = await openPage()
    expect(screen.getByText('first notes')).toBeInTheDocument()
    await openEditor(user, 'alpha.txt')
    await user.clear(descriptionField())

    await save(user)

    expect(updateDocument).toHaveBeenCalledWith(1, 'alpha.txt', '')
    expect(screen.queryByText('first notes')).not.toBeInTheDocument()
    expect(editorTitle()).not.toBeInTheDocument()
  })
})

describe('delete confirmation', () => {
  it.each([
    ['alpha.txt', 'beta.txt'],
    ['beta.txt', 'alpha.txt'],
  ])('names the file being deleted (%s)', async (target, other) => {
    window.confirm.mockReturnValue(false)
    const user = await openPage()

    await remove(user, target)

    expect(window.confirm).toHaveBeenCalledTimes(1)
    const question = window.confirm.mock.calls[0][0]
    expect(question).toContain(target)
    expect(question).not.toContain(other)
    expect(deleteDocument).not.toHaveBeenCalled()
  })
})

// Errors are announced as alerts, success and information messages as status messages. Several
// status regions may be on the page at once (each completed row has its own). The page-level
// regions exist only while they have a message, so an idle page adds no empty region: tests in
// Documents.indexingRequest.test.jsx still look up the single status region of such a page.
describe('message roles', () => {
  const alertWith = (text) => {
    expect(screen.getByRole('alert')).toHaveTextContent(text)
  }
  const statusWith = (text) => {
    expect(screen.getByRole('status')).toHaveTextContent(text)
  }

  it('guard: with nothing to say there is no alert and no status region', async () => {
    await openPage()

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
  })

  it('a list that could not be loaded is an alert', async () => {
    listDocuments.mockRejectedValue(failure())
    render(<Documents />)
    await settle()

    alertWith(FAILED)
  })

  it('an upload refused by the page is an alert', async () => {
    const user = await openPage()

    await user.click(screen.getByRole('button', { name: 'Upload Document' }))

    alertWith('Please choose a file.')
  })

  it('an upload refused by the server is an alert', async () => {
    uploadDocument.mockRejectedValue(failure())
    const user = await openPage()

    await upload(user)

    alertWith(FAILED)
  })

  it('a failed delete is an alert', async () => {
    deleteDocument.mockRejectedValue(failure())
    const user = await openPage()

    await remove(user, 'alpha.txt')

    alertWith(FAILED)
  })

  it('a failed save is an alert', async () => {
    updateDocument.mockRejectedValue(failure())
    const user = await openPage()
    await openEditor(user, 'alpha.txt')

    await save(user)

    alertWith(FAILED)
  })

  it('a blank filename is an alert', async () => {
    updateDocument.mockResolvedValue(alpha)
    const user = await openPage()
    await openEditor(user, 'alpha.txt')
    await user.clear(filenameField())

    await save(user)

    alertWith(BLANK_FILENAME)
  })

  it('a successful upload is a status message', async () => {
    uploadDocument.mockResolvedValue(row(9, 'new.txt'))
    const user = await openPage()

    await upload(user)

    statusWith(UPLOADED)
  })

  it('a successful save is a status message', async () => {
    updateDocument.mockResolvedValue(alpha)
    const user = await openPage()
    await openEditor(user, 'alpha.txt')

    await save(user)

    statusWith(UPDATED)
  })

  it('the "no longer exists" notice is a status message', async () => {
    deleteDocument.mockRejectedValue(notFound())
    const user = await openPage()

    await remove(user, 'alpha.txt')

    statusWith(GONE_NOTICE)
  })

  it('the empty library message is a status message', async () => {
    await openPage([])

    statusWith(EMPTY_LIST)
  })

  it('the note about paused status updates is a status message', async () => {
    vi.useFakeTimers()
    listDocuments.mockResolvedValue([row(1, 'alpha.txt', { processing_status: 'pending' })])
    getDocument.mockRejectedValue(failure())
    render(<Documents />)
    await settle()

    // Three failed polls, three seconds apart, make the page give up.
    for (let tick = 0; tick < 3; tick += 1) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(3000)
      })
    }

    statusWith('Some document statuses could not be updated. Refresh the page to check again.')
  })
})

describe('older responses never replace the feedback of a newer action', () => {
  const OLD = 'The older request failed.'
  const NEW = 'The newer request failed.'

  const succeed = (value) => (request) => act(async () => request.resolve(value))
  const fail = (error) => (request) => act(async () => request.reject(error))

  // alpha's save is sent and left unanswered.
  async function pendingSave(user) {
    const request = deferred()
    updateDocument.mockReturnValueOnce(request.promise)
    await openEditor(user, 'alpha.txt')
    await save(user)
    return request
  }

  async function pendingDelete(user, filename) {
    const request = deferred()
    deleteDocument.mockReturnValueOnce(request.promise)
    await remove(user, filename)
    return request
  }

  async function pendingUpload(user) {
    const request = deferred()
    uploadDocument.mockReturnValueOnce(request.promise)
    await upload(user)
    return request
  }

  async function newerFailedDelete(user) {
    deleteDocument.mockRejectedValueOnce(failure(500, NEW))
    await remove(user, 'beta.txt')
  }

  it('an older failed save does not add its error to a newer failed delete', async () => {
    const user = await openPage()
    const older = await pendingSave(user)
    await newerFailedDelete(user)

    await fail(failure(500, OLD))(older)

    expect(screen.getByRole('alert')).toHaveTextContent(NEW)
    expect(screen.queryByText(OLD)).not.toBeInTheDocument()
    // The failed save still leaves its editor open and usable.
    expect(filenameField()).toHaveValue('alpha.txt')
    expect(screen.getByRole('button', { name: 'Save' })).toBeEnabled()
  })

  it('an older successful save updates its row and editor but reports nothing', async () => {
    const user = await openPage()
    const older = await pendingSave(user)
    await newerFailedDelete(user)

    await succeed(row(1, 'renamed.txt'))(older)

    expect(screen.getByRole('alert')).toHaveTextContent(NEW)
    expect(screen.queryByText(UPDATED)).not.toBeInTheDocument()
    expect(heading('renamed.txt')).toBeInTheDocument()
    expect(editorTitle()).not.toBeInTheDocument()
  })

  it('an older failed delete does not add its error to a newer successful save', async () => {
    updateDocument.mockResolvedValue(alpha)
    const user = await openPage()
    const older = await pendingDelete(user, 'beta.txt')
    await openEditor(user, 'alpha.txt')
    await save(user)

    await fail(failure(500, OLD))(older)

    expect(screen.getByText(UPDATED)).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(heading('beta.txt')).toBeInTheDocument()
    expect(button('beta.txt', 'Delete')).toBeEnabled()
  })

  it('an older successful upload adds its row and resets the form but reports nothing', async () => {
    const user = await openPage()
    const older = await pendingUpload(user)
    await newerFailedDelete(user)

    await succeed(row(9, 'new.txt'))(older)

    expect(screen.getByRole('alert')).toHaveTextContent(NEW)
    expect(screen.queryByText(UPLOADED)).not.toBeInTheDocument()
    expect(heading('new.txt')).toBeInTheDocument()
    expect(screen.getByLabelText('File').files).toHaveLength(0)
    expect(screen.getByRole('button', { name: 'Upload Document' })).toBeEnabled()
  })

  it('an older failed upload does not add its error to a newer failed delete', async () => {
    const user = await openPage()
    const older = await pendingUpload(user)
    await newerFailedDelete(user)

    await fail(failure(500, OLD))(older)

    expect(screen.getByRole('alert')).toHaveTextContent(NEW)
    expect(screen.queryByText(OLD)).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Upload Document' })).toBeEnabled()
  })

  it('a rejected upload attempt counts as the newer action', async () => {
    const user = await openPage()
    const older = await pendingSave(user)
    await user.click(screen.getByRole('button', { name: 'Upload Document' }))

    await fail(failure(500, OLD))(older)

    expect(screen.getByRole('alert')).toHaveTextContent('Please choose a file.')
    expect(screen.queryByText(OLD)).not.toBeInTheDocument()
  })

  it('a rejected blank filename counts as the newer action', async () => {
    const user = await openPage()
    const older = await pendingDelete(user, 'beta.txt')
    await openEditor(user, 'alpha.txt')
    await user.clear(filenameField())
    await save(user)

    await fail(failure(500, OLD))(older)

    expect(screen.getByRole('alert')).toHaveTextContent(BLANK_FILENAME)
    expect(screen.queryByText(OLD)).not.toBeInTheDocument()
  })

  it('an older save answered 404 removes the row without a notice', async () => {
    const user = await openPage()
    const older = await pendingSave(user)
    await newerFailedDelete(user)

    await fail(notFound())(older)

    expect(heading('alpha.txt')).not.toBeInTheDocument()
    expect(editorTitle()).not.toBeInTheDocument()
    expect(screen.queryByText(GONE_NOTICE)).not.toBeInTheDocument()
    expect(screen.getByRole('alert')).toHaveTextContent(NEW)
  })

  it('an older delete answered 404 removes the row without a notice', async () => {
    updateDocument.mockResolvedValue(alpha)
    const user = await openPage()
    const older = await pendingDelete(user, 'beta.txt')
    await openEditor(user, 'alpha.txt')
    await save(user)

    await fail(notFound())(older)

    expect(heading('beta.txt')).not.toBeInTheDocument()
    expect(screen.queryByText(GONE_NOTICE)).not.toBeInTheDocument()
    expect(screen.getByText(UPDATED)).toBeInTheDocument()
  })

  it.each([
    ['succeeds', succeed(row(1, 'renamed.txt'))],
    ['is answered 404', fail(notFound())],
    ['fails', fail(failure(500, OLD))],
  ])(
    'a pending save that %s after its document was deleted changes nothing',
    async (_, finishSave) => {
      const user = await openPage()
      const pending = await pendingSave(user)
      const deletion = await pendingDelete(user, 'alpha.txt')
      await succeed(null)(deletion)

      await finishSave(pending)

      expect(heading('alpha.txt')).not.toBeInTheDocument()
      expect(heading('renamed.txt')).not.toBeInTheDocument()
      expect(editorTitle()).not.toBeInTheDocument()
      expect(screen.queryByRole('status')).not.toBeInTheDocument()
      expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    }
  )

  it('a save answered while its document is still being deleted reports no success', async () => {
    const user = await openPage()
    const pending = await pendingSave(user)
    const deletion = await pendingDelete(user, 'alpha.txt')

    await succeed(alpha)(pending)
    expect(screen.queryByText(UPDATED)).not.toBeInTheDocument()
    await succeed(null)(deletion)

    expect(heading('alpha.txt')).not.toBeInTheDocument()
    expect(screen.queryByText(UPDATED)).not.toBeInTheDocument()
  })

  it('a document cannot be saved while it is being deleted', async () => {
    updateDocument.mockResolvedValue(alpha)
    const user = await openPage()
    const deletion = await pendingDelete(user, 'alpha.txt')
    await openEditor(user, 'alpha.txt')

    expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled()
    await user.type(filenameField(), '{Enter}')
    expect(updateDocument).not.toHaveBeenCalled()

    // The deletion fails, so the document is still there and can be saved again.
    await fail(failure())(deletion)
    await save(user)
    expect(updateDocument).toHaveBeenCalledTimes(1)
  })

  it('guard: another document can be saved while one is being deleted', async () => {
    updateDocument.mockResolvedValue(alpha)
    const user = await openPage()
    await pendingDelete(user, 'beta.txt')
    await openEditor(user, 'alpha.txt')

    await save(user)

    expect(updateDocument).toHaveBeenCalledTimes(1)
  })

  it('guard: only one save can be pending, whichever editor is open', async () => {
    const user = await openPage()
    await pendingSave(user)
    await openEditor(user, 'beta.txt')

    expect(screen.getByRole('button', { name: 'Saving...' })).toBeDisabled()
    await user.type(filenameField(), '{Enter}')

    expect(updateDocument).toHaveBeenCalledTimes(1)
  })
})
