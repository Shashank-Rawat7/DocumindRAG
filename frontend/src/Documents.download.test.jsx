// Downloading a document from the Documents page. The real api.js, session.js and downloadFile.js
// are used; fetch is replaced by a small server, and the browser's save (object URLs and the link
// click, which jsdom cannot perform) is recorded.
import { act, fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { API_BASE_URL } from './api'
import Documents from './Documents'
import { establishSession, getActionGeneration, logout, setSessionExpiredHandler } from './session'

const row = (id, extra = {}) => ({
  id,
  filename: `file${id}.txt`,
  description: '',
  processing_status: null,
  processing_error: null,
  ...extra,
})

const json = (body, status = 200) =>
  new Response(status === 204 ? null : JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })

const file = (content = 'file content') => new Response(content, { status: 200 })

function deferred() {
  let resolve
  const promise = new Promise((res) => {
    resolve = res
  })
  return { promise, resolve }
}

// `routes` answers everything but the list. Like a real fetch, a request rejects when aborted.
function startServer({ library = [row(1), row(2)], routes = {} } = {}) {
  const server = { calls: [] }

  vi.stubGlobal(
    'fetch',
    vi.fn((url, init) => {
      const path = new URL(url).pathname.slice(new URL(API_BASE_URL).pathname.length)

      if (init.method === 'GET' && path === '/documents') {
        return Promise.resolve(json(library))
      }

      const key = `${init.method} ${path}`
      server.calls.push({ key, url, init })

      if (!Object.hasOwn(routes, key)) {
        return Promise.reject(new Error(`Unexpected request in a test: ${key}`))
      }

      return new Promise((resolve, reject) => {
        init.signal.addEventListener('abort', () => reject(new DOMException('x', 'AbortError')))
        Promise.resolve(routes[key]()).then(resolve, reject)
      })
    }),
  )

  server.keys = () => server.calls.map((call) => call.key)

  return server
}

const settle = () => act(async () => {})

// What was handed to the browser to save.
let saved

beforeEach(() => {
  saved = []
  const blobs = new Map()

  URL.createObjectURL = vi.fn((blob) => {
    const url = `blob:test-${blobs.size + 1}`
    blobs.set(url, blob)
    return url
  })
  URL.revokeObjectURL = vi.fn()
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function click() {
    saved.push({ name: this.download, blob: blobs.get(this.getAttribute('href')) })
  })
  vi.spyOn(window, 'confirm').mockReturnValue(true)
  setSessionExpiredHandler(() => {})
  establishSession('tok-test', getActionGeneration())
})

afterEach(async () => {
  // The helper releases its URL in a later task; let it run while the stub is still there.
  await new Promise((resolve) => setTimeout(resolve, 0))
  delete URL.createObjectURL
  delete URL.revokeObjectURL
})

async function renderLoaded() {
  render(<Documents />)
  await screen.findByRole('heading', { name: 'file1.txt' })
}

const rowOf = (filename) => within(screen.getByRole('heading', { name: filename }).parentElement)
// The button is named after its file: "Download report.pdf", or "Downloading report.pdf" while
// its request runs.
const downloadButton = (filename) =>
  rowOf(filename).getByRole('button', {
    name: (name) => name === `Download ${filename}` || name === `Downloading ${filename}`,
  })
const click = (element) => act(async () => fireEvent.click(element))
// The file's body is read in later tasks, so its effects are waited for.
const savedCount = (count) => vi.waitFor(() => expect(saved).toHaveLength(count))
const idle = (filename) => vi.waitFor(() => expect(downloadButton(filename)).toHaveTextContent(/^Download$/))
const failure = (filename, message) => `Could not download "${filename}". ${message}`

describe('the Download button', () => {
  it('is on every row, whatever the processing status, and names its file to screen readers', async () => {
    const statuses = [null, 'pending', 'processing', 'completed', 'failed']
    startServer({
      library: statuses.map((status, index) => row(index + 1, { processing_status: status })),
      routes: { 'GET /documents/4/indexing': () => json({ detail: 'x' }, 404) },
    })

    await renderLoaded()

    statuses.forEach((_, index) => {
      const button = downloadButton(`file${index + 1}.txt`)
      expect(button).toBeEnabled()
      expect(button).toHaveAccessibleName(`Download file${index + 1}.txt`)
      expect(button).toHaveTextContent(/^Download$/)
    })
  })

  it('has a name that finds it from anywhere on the page', async () => {
    startServer({ library: [row(1, { filename: 'report.pdf' }), row(2)] })
    render(<Documents />)

    expect(await screen.findByRole('button', { name: 'Download report.pdf' })).toBeEnabled()
    expect(screen.getByRole('button', { name: 'Download file2.txt' })).toBeEnabled()
    // The other buttons keep the names they had.
    expect(screen.getAllByRole('button', { name: 'Edit' })).toHaveLength(2)
    expect(screen.getAllByRole('button', { name: 'Delete' })).toHaveLength(2)
  })
})

describe('a successful download', () => {
  it('saves the received bytes under the filename of the row', async () => {
    const server = startServer({ routes: { 'GET /documents/2/download': () => file('héllo — 日本') } })
    await renderLoaded()

    await click(downloadButton('file2.txt'))
    await savedCount(1)

    expect(saved[0].name).toBe('file2.txt')
    expect(await saved[0].blob.text()).toBe('héllo — 日本')
    expect(server.keys()).toEqual(['GET /documents/2/download'])
    expect(server.calls[0].url).toBe(`${API_BASE_URL}/documents/2/download`)
    expect(server.calls[0].init.headers).toEqual({ Authorization: 'Bearer tok-test' })
    await vi.waitFor(() => expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:test-1'))
    expect(document.querySelector('a[download]')).toBeNull()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'file2.txt' })).toBeInTheDocument()
  })

  it('uses the new name after a rename on this page', async () => {
    startServer({
      routes: {
        'PATCH /documents/1': () => json(row(1, { filename: 'renamed.txt' })),
        'GET /documents/1/download': () => file(),
      },
    })
    const user = userEvent.setup()
    await renderLoaded()

    await user.click(rowOf('file1.txt').getByRole('button', { name: 'Edit' }))
    await user.click(screen.getByRole('button', { name: 'Save' }))
    await screen.findByRole('heading', { name: 'renamed.txt' })
    await user.click(downloadButton('renamed.txt'))
    await savedCount(1)

    expect(saved[0].name).toBe('renamed.txt')
    expect(screen.queryByRole('button', { name: 'Download file1.txt' })).not.toBeInTheDocument()
  })
})

describe('while a download runs', () => {
  it('shows progress, and further clicks on any row send nothing', async () => {
    const answer = deferred()
    const server = startServer({ routes: { 'GET /documents/1/download': () => answer.promise } })
    await renderLoaded()
    const first = downloadButton('file1.txt')
    const second = downloadButton('file2.txt')

    // All in one act: the page has not rendered again between these clicks.
    await act(async () => {
      first.click()
      first.click()
      second.click()
    })

    expect(server.keys()).toEqual(['GET /documents/1/download'])
    expect(first).toHaveTextContent('Downloading...')
    expect(first).toHaveAccessibleName('Downloading file1.txt')
    expect(second).toHaveAccessibleName('Download file2.txt')
    expect(first).toBeDisabled()
    expect(second).toBeDisabled()
    expect(second).toHaveTextContent(/^Download$/)

    await act(async () => answer.resolve(file()))
    await savedCount(1)
    await idle('file1.txt')

    expect(first).toBeEnabled()
    expect(second).toBeEnabled()
  })

  it('another download can start once the first has ended', async () => {
    const server = startServer({
      routes: {
        'GET /documents/1/download': () => file('one'),
        'GET /documents/2/download': () => file('two'),
      },
    })
    await renderLoaded()

    await click(downloadButton('file1.txt'))
    await savedCount(1)
    await idle('file1.txt')
    await click(downloadButton('file2.txt'))
    await savedCount(2)

    expect(saved.map((entry) => entry.name)).toEqual(['file1.txt', 'file2.txt'])
    expect(server.calls).toHaveLength(2)
  })

  it('the document being deleted cannot be downloaded, others can', async () => {
    const answer = deferred()
    startServer({ routes: { 'DELETE /documents/1': () => answer.promise } })
    await renderLoaded()

    await click(rowOf('file1.txt').getByRole('button', { name: 'Delete' }))

    expect(downloadButton('file1.txt')).toBeDisabled()
    expect(downloadButton('file2.txt')).toBeEnabled()

    await act(async () => answer.resolve(json(null, 204)))
  })
})

describe('a failed download', () => {
  it.each([
    ['a 404', () => json({ detail: 'File not found' }, 404), 'File not found'],
    ['a 500', () => json({ detail: 'Internal server error' }, 500), 'Internal server error'],
    ['a 403', () => json({ detail: 'Not allowed' }, 403), 'Not allowed'],
    ['an error page', () => new Response('<html></html>', { status: 502 }), 'Something went wrong.'],
    ['a network failure', () => Promise.reject(new TypeError('x')), 'Unable to connect to the server.'],
  ])('%s: names the document, saves nothing and keeps the row', async (_name, answer, message) => {
    startServer({ routes: { 'GET /documents/1/download': answer } })
    await renderLoaded()

    await click(downloadButton('file1.txt'))

    expect(await screen.findByRole('alert')).toHaveTextContent(failure('file1.txt', message))
    expect(saved).toEqual([])
    expect(URL.createObjectURL).not.toHaveBeenCalled()
    expect(screen.getByRole('heading', { name: 'file1.txt' })).toBeInTheDocument()
    expect(downloadButton('file1.txt')).toBeEnabled()
  })

  it.each([
    ['a 404', () => json({ detail: 'File not found' }, 404)],
    ['a 500', () => json({ detail: 'Internal server error' }, 500)],
    ['a network failure', () => Promise.reject(new TypeError('x'))],
    [
      'a body that breaks off',
      () => ({ ok: true, status: 200, blob: () => Promise.reject(new TypeError('x')) }),
    ],
  ])('can be retried after %s, and the retry clears the message', async (_name, failFirst) => {
    let attempt = 0
    const server = startServer({
      routes: {
        'GET /documents/1/download': () => {
          attempt += 1
          return attempt === 1 ? failFirst() : file('second try')
        },
      },
    })
    await renderLoaded()

    await click(downloadButton('file1.txt'))
    await screen.findByRole('alert')
    expect(saved).toEqual([])
    expect(downloadButton('file2.txt')).toBeEnabled()
    await click(downloadButton('file1.txt'))
    await savedCount(1)

    expect(await saved[0].blob.text()).toBe('second try')
    expect(server.calls).toHaveLength(2)
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('can be retried when the browser could not start the save', async () => {
    const server = startServer({ routes: { 'GET /documents/1/download': () => file() } })
    URL.createObjectURL.mockImplementationOnce(() => {
      throw new Error('blocked')
    })
    await renderLoaded()

    await click(downloadButton('file1.txt'))

    expect(await screen.findByRole('alert')).toHaveTextContent(failure('file1.txt', 'blocked'))
    expect(saved).toEqual([])
    await idle('file1.txt')
    expect(downloadButton('file1.txt')).toBeEnabled()

    await click(downloadButton('file1.txt'))
    await savedCount(1)

    expect(server.calls).toHaveLength(2)
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('has its message cleared by the next action', async () => {
    startServer({
      routes: {
        'GET /documents/1/download': () => json({ detail: 'File not found' }, 404),
        'DELETE /documents/2': () => json(null, 204),
      },
    })
    await renderLoaded()

    await click(downloadButton('file1.txt'))
    await screen.findByRole('alert')
    await click(rowOf('file2.txt').getByRole('button', { name: 'Delete' }))

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('a 401 ends the session and shows no download message', async () => {
    const expired = vi.fn()
    setSessionExpiredHandler(expired)
    startServer({ routes: { 'GET /documents/1/download': () => json({ detail: 'no' }, 401) } })
    await renderLoaded()

    await click(downloadButton('file1.txt'))
    await vi.waitFor(() => expect(expired).toHaveBeenCalledTimes(1))
    await settle()

    expect(saved).toEqual([])
    expect(localStorage.getItem('access_token')).toBeNull()
  })

  it('a download cancelled because the session ended shows nothing and does not stay busy', async () => {
    startServer({ routes: { 'GET /documents/1/download': () => new Promise(() => {}) } })
    await renderLoaded()

    await click(downloadButton('file1.txt'))
    await act(async () => {
      logout()
    })
    await idle('file1.txt')

    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(saved).toEqual([])
  })
})

describe('a download leaves the messages of other actions alone', () => {
  it('keeps the message that is already shown', async () => {
    startServer({
      routes: {
        'DELETE /documents/2': () => json({ detail: 'Document not found' }, 404),
        'GET /documents/1/download': () => file(),
      },
    })
    await renderLoaded()
    const note = 'This document no longer exists and was removed from the list.'

    await click(rowOf('file2.txt').getByRole('button', { name: 'Delete' }))
    await screen.findByText(note)
    await click(downloadButton('file1.txt'))
    await savedCount(1)

    expect(screen.getByText(note)).toBeInTheDocument()
  })

  it('does not suppress the answer of a save that is still running', async () => {
    const answer = deferred()
    startServer({
      routes: {
        'PATCH /documents/1': () => answer.promise,
        'GET /documents/2/download': () => file(),
      },
    })
    const user = userEvent.setup()
    await renderLoaded()

    await user.click(rowOf('file1.txt').getByRole('button', { name: 'Edit' }))
    await user.click(screen.getByRole('button', { name: 'Save' }))
    await user.click(downloadButton('file2.txt'))
    await savedCount(1)
    await act(async () => answer.resolve(json({ detail: 'Save broke' }, 500)))

    expect(await screen.findByText('Save broke')).toBeInTheDocument()
  })
})
