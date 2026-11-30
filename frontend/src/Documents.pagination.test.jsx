// The complete document list: read page by page (100 at a time, at most 10 pages), shown only when
// whole, and kept apart from the failures of edit and delete.
// The real api.js and session.js are used; only fetch is replaced, by a small in-memory server.
import { StrictMode } from 'react'
import { act, fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { API_BASE_URL } from './api'
import AppRoutes from './AppRoutes'
import Documents from './Documents'
import { establishSession, getActionGeneration } from './session'

const LOADING = 'Loading documents...'
const CAP_NOTE =
  'This page loads at most 1,000 documents, starting with the oldest. Additional documents may ' +
  'exist but not be listed, and a newly uploaded document may disappear from this list after a ' +
  'refresh.'
const SERVER_DOWN = 'The list could not be read.'

const row = (id, extra = {}) => ({
  id,
  filename: `file${id}.txt`,
  description: '',
  processing_status: null,
  processing_error: null,
  ...extra,
})

const rows = (count) => Array.from({ length: count }, (_, index) => row(index + 1))
const range = (count) => Array.from({ length: count }, (_, index) => index + 1)

const json = (body, status = 200) =>
  new Response(status === 204 ? null : JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })

function deferred() {
  let resolve
  const promise = new Promise((res) => {
    resolve = res
  })
  return { promise, resolve }
}

// The in-memory server. `library` is what it stores. `onList(skip, limit, callNumber)` may return
// a Response (or a promise of one) in place of the normal page; `routes` answers everything else.
function startServer({ library = [], onList, routes = {} } = {}) {
  const server = { library, listCalls: [], otherCalls: [] }

  server.page = (skip, limit) => json(server.library.slice(skip, skip + limit))

  vi.stubGlobal(
    'fetch',
    vi.fn(async (url, init) => {
      const { pathname, searchParams, search } = new URL(url)
      const path = pathname.slice(new URL(API_BASE_URL).pathname.length)

      if (init.method === 'GET' && path === '/documents') {
        const skip = Number(searchParams.get('skip'))
        const limit = Number(searchParams.get('limit') ?? 10)
        server.listCalls.push(search)

        return onList?.(skip, limit, server.listCalls.length) ?? server.page(skip, limit)
      }

      const key = `${init.method} ${path}`
      server.otherCalls.push(key)

      if (!Object.hasOwn(routes, key)) {
        throw new Error(`Unexpected request in a test: ${key}`)
      }

      return routes[key](init)
    }),
  )

  return server
}

const shownIds = (container) =>
  [...container.querySelectorAll('h2')]
    .map((heading) => /^file(\d+)\.txt$/.exec(heading.textContent))
    .filter(Boolean)
    .map((match) => Number(match[1]))

const rowOf = (filename) => within(screen.getByRole('heading', { name: filename }).parentElement)

const loaded = () =>
  vi.waitFor(() => expect(screen.queryByText(LOADING)).not.toBeInTheDocument(), { timeout: 10_000 })

const settle = () => act(async () => {})

const queries = (count) => range(count).map((page) => `?skip=${(page - 1) * 100}&limit=100`)

async function upload(user, name) {
  await user.upload(screen.getByLabelText('File'), new File(['hello'], name, { type: 'text/plain' }))
  await user.click(screen.getByRole('button', { name: 'Upload Document' }))
  await screen.findByText('Document uploaded successfully!')
}

beforeEach(() => {
  establishSession('tok-test', getActionGeneration())
  vi.spyOn(window, 'confirm').mockReturnValue(true)
})

afterEach(() => {
  vi.useRealTimers()
})

describe('loading every page', () => {
  it.each([
    [0, 1],
    [10, 1],
    [11, 1],
    [99, 1],
    [100, 2],
    [101, 2],
    [200, 3],
    [250, 3],
  ])('%i documents are all shown once, in id order, using %i request(s)', async (count, calls) => {
    const server = startServer({ library: rows(count) })

    const { container } = render(<Documents />)
    await loaded()

    expect(shownIds(container)).toEqual(range(count))
    expect(server.listCalls).toEqual(queries(calls))
    expect(screen.queryByText(CAP_NOTE)).not.toBeInTheDocument()
  })

  it('asks for the next page only after the previous one has arrived, and shows nothing partial', async () => {
    const second = deferred()
    const server = startServer({
      library: rows(150),
      onList: (skip) => (skip === 100 ? second.promise : undefined),
    })

    const { container } = render(<Documents />)
    await vi.waitFor(() => expect(server.listCalls).toHaveLength(2))
    await settle()

    expect(server.listCalls).toHaveLength(2)
    expect(screen.getByText(LOADING)).toBeInTheDocument()
    expect(shownIds(container)).toEqual([])

    await act(async () => second.resolve(server.page(100, 100)))
    await loaded()

    expect(shownIds(container)).toEqual(range(150))
  })

  it('drops repeated ids and keeps ascending order', async () => {
    const first = range(100).map((id) => row(id)).reverse()
    startServer({
      onList: (skip) => json(skip === 0 ? first : [row(100), row(102), row(101)]),
    })

    const { container } = render(<Documents />)
    await loaded()

    expect(shownIds(container)).toEqual(range(102))
  })
})

describe('the cap of 10 pages', () => {
  it('999 documents: ten requests and no note', async () => {
    const server = startServer({ library: rows(999) })

    const { container } = render(<Documents />)
    await loaded()

    expect(server.listCalls).toEqual(queries(10))
    expect(shownIds(container)).toHaveLength(999)
    expect(screen.queryByText(CAP_NOTE)).not.toBeInTheDocument()
  }, 30_000)

  it.each([1000, 1005])(
    '%i documents: the oldest 1,000, no eleventh request, and the limitation is stated',
    async (count) => {
      const server = startServer({ library: rows(count) })

      const { container } = render(<Documents />)
      await loaded()
      await settle()

      expect(server.listCalls).toEqual(queries(10))
      expect(shownIds(container)).toEqual(range(1000))
      expect(screen.getByText(CAP_NOTE)).toBeInTheDocument()
    },
    30_000,
  )
})

describe('a failed page', () => {
  it.each([
    ['the first page', 1],
    ['a later page', 2],
  ])('%s: an error and Reload, no partial list; Reload starts over', async (_name, failing) => {
    const server = startServer({
      library: rows(150),
      onList: (_skip, _limit, call) =>
        call === failing ? json({ detail: SERVER_DOWN }, 500) : undefined,
    })
    const user = userEvent.setup()

    const { container } = render(<Documents />)
    await screen.findByText(SERVER_DOWN)

    expect(shownIds(container)).toEqual([])
    expect(screen.queryByText(LOADING)).not.toBeInTheDocument()
    expect(server.listCalls).toHaveLength(failing)

    // Deleted meanwhile: nothing read before the failure may bring it back.
    server.library = server.library.filter((document) => document.id !== 3)
    await user.click(screen.getByRole('button', { name: 'Reload' }))
    await loaded()

    expect(screen.queryByText(SERVER_DOWN)).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Reload' })).not.toBeInTheDocument()
    expect(shownIds(container)).toEqual(range(150).filter((id) => id !== 3))
    expect(server.listCalls.slice(failing)).toEqual(queries(2))
  })

  it('a Reload that fails again offers Reload again', async () => {
    const server = startServer({ onList: () => json({ detail: SERVER_DOWN }, 500) })
    const user = userEvent.setup()

    render(<Documents />)
    await user.click(await screen.findByRole('button', { name: 'Reload' }))

    expect(await screen.findByRole('button', { name: 'Reload' })).toBeInTheDocument()
    expect(screen.getByText(SERVER_DOWN)).toBeInTheDocument()
    expect(server.listCalls).toHaveLength(2)
  })
})

describe('an upload while the pages are being read', () => {
  // 150 stored documents; the second page is held back until the upload has finished.
  async function uploadDuringLoad({ storedBeforePageIsRead, response = row(151) }) {
    const second = deferred()
    const server = startServer({
      library: rows(150),
      onList: (skip) => (skip === 100 ? second.promise : undefined),
      routes: { 'POST /documents/upload': () => json(response, 201) },
    })
    const user = userEvent.setup()
    const view = render(<Documents />)
    await vi.waitFor(() => expect(server.listCalls).toHaveLength(2))

    await upload(user, 'file151.txt')

    if (storedBeforePageIsRead) {
      server.library = [...server.library, row(151)]
    }

    await act(async () => second.resolve(server.page(100, 100)))
    await loaded()

    return view
  }

  it.each([
    ['a page also holds it', true],
    ['no page holds it', false],
  ])('is shown exactly once when %s', async (_name, storedBeforePageIsRead) => {
    const { container } = await uploadDuringLoad({ storedBeforePageIsRead })

    expect(shownIds(container)).toEqual(range(151))
  })

  it('is shown once when its answer arrives after a list that already holds it', async () => {
    const answer = deferred()
    startServer({
      library: rows(3),
      routes: { 'POST /documents/upload': () => answer.promise },
    })
    const user = userEvent.setup()
    const { container } = render(<Documents />)
    await loaded()

    await user.upload(screen.getByLabelText('File'), new File(['x'], 'file3.txt', { type: 'text/plain' }))
    await user.click(screen.getByRole('button', { name: 'Upload Document' }))
    await act(async () => answer.resolve(json(row(3), 201)))
    await screen.findByText('Document uploaded successfully!')

    expect(shownIds(container)).toEqual([1, 2, 3])
  })

  it('a status that polling has finished is not replaced by an older page', async () => {
    vi.useFakeTimers()
    const page = deferred()
    const pending = row(1, { processing_status: 'pending' })
    startServer({
      onList: () => page.promise,
      routes: {
        'POST /documents/upload': () => json(pending, 201),
        'GET /documents/1': () => json(row(1, { processing_status: 'failed', processing_error: 'bad file' })),
      },
    })
    const tick = (ms) => act(async () => vi.advanceTimersByTimeAsync(ms))
    render(<Documents />)
    await tick(0)

    fireEvent.change(screen.getByLabelText('File'), {
      target: { files: [new File(['x'], 'file1.txt', { type: 'text/plain' })] },
    })
    fireEvent.click(screen.getByRole('button', { name: 'Upload Document' }))
    await tick(0)
    await tick(3000)
    await act(async () => page.resolve(json([pending])))
    await tick(0)

    expect(screen.getByText('Status: Failed')).toBeInTheDocument()
    expect(screen.queryByText('Status: Pending')).not.toBeInTheDocument()
  })

  it('after a failed load, Reload shows the uploaded document once', async () => {
    const server = startServer({
      library: rows(2),
      onList: (_skip, _limit, call) => (call === 1 ? json({ detail: SERVER_DOWN }, 500) : undefined),
      routes: { 'POST /documents/upload': () => json(row(3), 201) },
    })
    const user = userEvent.setup()
    const { container } = render(<Documents />)
    await screen.findByText(SERVER_DOWN)

    await upload(user, 'file3.txt')
    expect(shownIds(container)).toEqual([])

    server.library = rows(3)
    await user.click(screen.getByRole('button', { name: 'Reload' }))
    await loaded()

    expect(shownIds(container)).toEqual([1, 2, 3])
  })
})

describe('Reload starts from nothing', () => {
  it('a document uploaded after the failure and deleted elsewhere does not come back', async () => {
    const server = startServer({
      library: rows(2),
      onList: (_skip, _limit, call) => (call === 1 ? json({ detail: SERVER_DOWN }, 500) : undefined),
      routes: { 'POST /documents/upload': () => json(row(3), 201) },
    })
    const user = userEvent.setup()
    const { container } = render(<Documents />)
    await screen.findByText(SERVER_DOWN)
    await upload(user, 'file3.txt')

    // The server's library never gets (or has already lost) document 3.
    await user.click(screen.getByRole('button', { name: 'Reload' }))
    await loaded()

    expect(server.listCalls).toHaveLength(2)
    expect(shownIds(container)).toEqual([1, 2])
  })
})

describe('a load that is no longer wanted', () => {
  it('requests no further page after the page is left', async () => {
    const first = deferred()
    const server = startServer({ library: rows(250), onList: () => first.promise })

    const { unmount } = render(<Documents />)
    await vi.waitFor(() => expect(server.listCalls).toHaveLength(1))
    unmount()
    await act(async () => first.resolve(server.page(0, 100)))
    await settle()

    expect(server.listCalls).toHaveLength(1)
  })

  it.each([
    ['a late full page', () => json(rows(100).map((r) => ({ ...r, id: r.id + 5000 })))],
    ['a late failure', () => json({ detail: SERVER_DOWN }, 500)],
  ])('under StrictMode the replaced run changes nothing: %s', async (_name, lateAnswer) => {
    const replaced = deferred()
    const server = startServer({
      library: rows(150),
      onList: (_skip, _limit, call) => (call === 1 ? replaced.promise : undefined),
    })

    const { container } = render(
      <StrictMode>
        <Documents />
      </StrictMode>,
    )
    await loaded()
    await act(async () => replaced.resolve(lateAnswer()))
    await settle()

    // One request of the replaced run, then the two pages of the run that counts.
    expect(server.listCalls).toEqual([queries(1)[0], ...queries(2)])
    expect(shownIds(container)).toEqual(range(150))
    expect(screen.queryByText(SERVER_DOWN)).not.toBeInTheDocument()
  })

  it('session expiry on a later page goes to the login page with no further request or error', async () => {
    const server = startServer({
      library: rows(350),
      onList: (skip) => (skip === 100 ? json({ detail: 'Invalid or expired token' }, 401) : undefined),
    })

    render(
      <MemoryRouter initialEntries={['/documents']}>
        <AppRoutes />
      </MemoryRouter>,
    )

    expect(await screen.findByRole('heading', { name: 'Login to DocuMind' })).toBeInTheDocument()
    await settle()
    expect(server.listCalls).toEqual(queries(2))
    expect(screen.queryByText('Invalid or expired token')).not.toBeInTheDocument()
    expect(localStorage.getItem('access_token')).toBeNull()
  })

  it('a 401 on a page shows no error and no Reload', async () => {
    // Without the router the expired session's default redirect would try a full page load, which
    // jsdom cannot do; it never redirects away from the login page.
    window.history.replaceState({}, '', '/login')
    const server = startServer({ onList: () => json({ detail: 'Invalid or expired token' }, 401) })

    render(<Documents />)
    await loaded()

    expect(server.listCalls).toHaveLength(1)
    expect(screen.queryByText('Invalid or expired token')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Reload' })).not.toBeInTheDocument()
  })
})

describe('documents beyond the first ten', () => {
  it('survive a fresh load and can be edited, indexed and deleted', async () => {
    const library = [...rows(10), row(11, { processing_status: 'completed' })]
    const status = {
      document_id: 11,
      indexing_status: null,
      indexing_error: null,
      indexing_attempt: 0,
      indexed_at: null,
      index_current: false,
      published_chunks_present: false,
      in_progress: false,
    }
    const server = startServer({
      library,
      routes: {
        'GET /documents/11/indexing': () => json(status),
        'POST /documents/11/indexing': () =>
          json({ outcome: 'queued', indexing: { ...status, indexing_status: 'pending' } }, 202),
        'PATCH /documents/11': () => json({ ...library[10], filename: 'renamed.txt' }),
        'DELETE /documents/11': () => json(null, 204),
      },
    })
    const user = userEvent.setup()
    render(<Documents />)
    await loaded()

    await user.click(await screen.findByRole('button', { name: 'Index now (file11.txt)' }))
    await vi.waitFor(() => expect(server.otherCalls).toContain('POST /documents/11/indexing'))

    await user.click(rowOf('file11.txt').getByRole('button', { name: 'Edit' }))
    await user.click(screen.getByRole('button', { name: 'Save' }))
    await screen.findByRole('heading', { name: 'renamed.txt' })

    await user.click(rowOf('renamed.txt').getByRole('button', { name: 'Delete' }))
    await vi.waitFor(() =>
      expect(screen.queryByRole('heading', { name: 'renamed.txt' })).not.toBeInTheDocument(),
    )
    expect(screen.getByRole('heading', { name: 'file10.txt' })).toBeInTheDocument()
  })
})

describe('a failed edit or delete keeps the list', () => {
  const INVALID = 'String should have at least 1 character'

  it('edit: the rows and the open form stay, and a later save clears the message', async () => {
    let attempts = 0
    startServer({
      library: rows(2),
      routes: {
        'PATCH /documents/1': () => {
          attempts += 1
          return attempts === 1 ? json({ detail: [{ msg: INVALID }] }, 422) : json(row(1))
        },
      },
    })
    const user = userEvent.setup()
    const { container } = render(<Documents />)
    await loaded()

    await user.click(rowOf('file1.txt').getByRole('button', { name: 'Edit' }))
    await user.click(screen.getByRole('button', { name: 'Save' }))

    expect(await screen.findByText(INVALID)).toBeInTheDocument()
    expect(shownIds(container)).toEqual([1, 2])
    expect(screen.getByRole('heading', { name: 'Edit Document' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Save' })).toBeEnabled()
    expect(screen.queryByRole('button', { name: 'Reload' })).not.toBeInTheDocument()

    await user.clear(screen.getByLabelText('Filename'))
    await user.type(screen.getByLabelText('Filename'), 'corrected.txt')
    await user.click(screen.getByRole('button', { name: 'Save' }))

    expect(await screen.findByText('Document updated successfully!')).toBeInTheDocument()
    expect(screen.queryByText(INVALID)).not.toBeInTheDocument()
  })

  it('delete: the rows stay, and a later delete clears the message', async () => {
    let attempts = 0
    startServer({
      library: rows(2),
      routes: {
        'DELETE /documents/1': () => {
          attempts += 1
          return attempts === 1
            ? json({ detail: 'Internal server error' }, 500)
            : json(null, 204)
        },
      },
    })
    const user = userEvent.setup()
    const { container } = render(<Documents />)
    await loaded()

    await user.click(rowOf('file1.txt').getByRole('button', { name: 'Delete' }))

    expect(await screen.findByText('Internal server error')).toBeInTheDocument()
    expect(shownIds(container)).toEqual([1, 2])
    expect(screen.queryByRole('button', { name: 'Reload' })).not.toBeInTheDocument()

    await user.click(rowOf('file1.txt').getByRole('button', { name: 'Delete' }))
    await vi.waitFor(() => expect(shownIds(container)).toEqual([2]))

    expect(screen.queryByText('Internal server error')).not.toBeInTheDocument()
  })
})
