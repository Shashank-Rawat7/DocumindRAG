// SessionBridge connects the session to the router. These tests use the real session module (the
// shared instance the component imports) and a MemoryRouter, and look at where the user ends up and
// whether that was a replace (so Back never returns to a page the user can no longer use).
import { act, cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { StrictMode, useEffect } from 'react'
import { Link, MemoryRouter, useLocation, useNavigationType } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { DRAFT_PREFIX, readDraft, saveDraft } from './askDraft'
import SessionBridge from './SessionBridge'
import {
  endSession,
  logout,
  onSessionEnd,
  setSessionExpiredHandler,
  setToken,
} from './session'

// Shows where the router is, and how it got there (PUSH, REPLACE or POP).
function LocationProbe({ onKey }) {
  const location = useLocation()
  const navigationType = useNavigationType()

  useEffect(() => {
    onKey?.(location.key)
  }, [location.key, onKey])

  return (
    <div>
      <p data-testid="path">{location.pathname}</p>
      <p data-testid="search">{location.search}</p>
      <p data-testid="type">{navigationType}</p>
    </div>
  )
}

function renderBridge(initialEntry, { strict = false, onKey } = {}) {
  const tree = (
    <MemoryRouter initialEntries={[initialEntry]}>
      <SessionBridge />
      <LocationProbe onKey={onKey} />
      <Link to="/documents?y=2">go to documents</Link>
    </MemoryRouter>
  )

  return render(strict ? <StrictMode>{tree}</StrictMode> : tree)
}

const path = () => screen.getByTestId('path').textContent
const search = () => screen.getByTestId('search').textContent
const navigationType = () => screen.getByTestId('type').textContent

// The login URL's `next` parameter, decoded.
const nextParam = () => new URLSearchParams(search()).get('next')

function remoteLogout() {
  const oldValue = localStorage.getItem('access_token')
  localStorage.removeItem('access_token')
  window.dispatchEvent(
    new StorageEvent('storage', {
      key: 'access_token',
      oldValue,
      newValue: null,
      storageArea: localStorage,
    }),
  )
}

afterEach(() => {
  // The test file's own afterEach runs before the setup file's cleanup, so unmount first: the
  // bridge must be gone before the session is reset below.
  cleanup()
  setSessionExpiredHandler(null)
  logout()
})

describe('SessionBridge', () => {
  it('an expired session goes to the login page, remembering the page, as a REPLACE', async () => {
    renderBridge('/documents?x=1')
    setToken('tok-A')

    act(() => {
      endSession('expired')
    })

    expect(path()).toBe('/login')
    expect(nextParam()).toBe('/documents?x=1')
    expect(navigationType()).toBe('REPLACE')
  })

  it.each(['/login', '/register'])(
    'an expired session on %s does not navigate away',
    async (page) => {
      renderBridge(page)
      setToken('tok-A')

      act(() => {
        endSession('expired')
      })

      expect(path()).toBe(page)
      expect(search()).toBe('')
      expect(navigationType()).toBe('POP') // the initial entry, never navigated
    },
  )

  it('a logout goes to the login page as a REPLACE', async () => {
    renderBridge('/documents')
    setToken('tok-A')

    act(() => {
      logout()
    })

    expect(path()).toBe('/login')
    expect(search()).toBe('') // a deliberate logout does not remember the page
    expect(navigationType()).toBe('REPLACE')
  })

  it('a session replaced by another tab goes to "/" as a REPLACE, not to the login page', async () => {
    renderBridge('/documents')
    setToken('tok-A')

    act(() => {
      localStorage.setItem('access_token', 'tok-B')
      window.dispatchEvent(
        new StorageEvent('storage', {
          key: 'access_token',
          oldValue: 'tok-A',
          newValue: 'tok-B',
          storageArea: localStorage,
        }),
      )
    })

    expect(path()).toBe('/')
    expect(navigationType()).toBe('REPLACE')
  })

  it('puts the default expiry handler back when it unmounts', async () => {
    const { unmount } = renderBridge('/documents')
    unmount()
    const replace = vi.fn()
    vi.stubGlobal('location', {
      pathname: '/documents',
      search: '',
      hash: '',
      origin: 'http://localhost:5173',
      replace,
    })
    setToken('tok-A')

    endSession('expired')

    // The default handler is a full-page navigation to the login page.
    expect(replace).toHaveBeenCalledTimes(1)
    expect(replace.mock.calls[0][0]).toMatch(/^\/login/)
  })

  it('stops following other tabs and stops listening when it unmounts', async () => {
    const listener = vi.fn()
    const stopWatching = onSessionEnd(listener)
    const { unmount } = renderBridge('/documents')
    setToken('tok-A')
    unmount()

    remoteLogout()
    stopWatching()

    expect(listener).not.toHaveBeenCalled()
  })

  it('under StrictMode (mount, unmount, mount) it listens once and navigates once', async () => {
    const added = vi.spyOn(window, 'addEventListener')
    const removed = vi.spyOn(window, 'removeEventListener')
    const keys = new Set()

    renderBridge('/documents', { strict: true, onKey: (key) => keys.add(key) })
    setToken('tok-A')

    const count = (spy) => spy.mock.calls.filter(([type]) => type === 'storage').length
    expect(count(added) - count(removed)).toBe(1)

    const keysBefore = keys.size
    act(() => {
      remoteLogout()
    })

    expect(path()).toBe('/login')
    expect(keys.size - keysBefore).toBe(1) // one navigation, not one per listener
  })

  it('builds `next` from the latest router location', async () => {
    const user = userEvent.setup()
    renderBridge('/somewhere')
    setToken('tok-A')

    await user.click(screen.getByRole('link', { name: 'go to documents' }))
    expect(path()).toBe('/documents')

    act(() => {
      endSession('expired')
    })

    expect(path()).toBe('/login')
    expect(nextParam()).toBe('/documents?y=2')
  })
})

describe('SessionBridge and saved unsent questions', () => {
  const save = () =>
    saveDraft(12, 'a@example.com', {
      question: 'Unsent',
      key: 'k-1',
      keyQuestion: 'Unsent',
      keyConversationId: 12,
    })

  it('removes every saved draft on a logout', () => {
    renderBridge('/documents')
    setToken('tok-A')
    save()
    saveDraft('new', 'b@example.com', { question: 'Other', key: null, keyQuestion: null, keyConversationId: null })

    act(() => {
      logout()
    })

    expect(sessionStorage.getItem(`${DRAFT_PREFIX}12`)).toBeNull()
    expect(sessionStorage.getItem(`${DRAFT_PREFIX}new`)).toBeNull()
  })

  it('removes every saved draft when another tab replaces the session', () => {
    renderBridge('/documents')
    setToken('tok-A')
    save()

    act(() => {
      localStorage.setItem('access_token', 'tok-B')
      window.dispatchEvent(
        new StorageEvent('storage', {
          key: 'access_token',
          oldValue: 'tok-A',
          newValue: 'tok-B',
          storageArea: localStorage,
        }),
      )
    })

    expect(sessionStorage.getItem(`${DRAFT_PREFIX}12`)).toBeNull()
  })

  it('keeps the saved drafts when the session expires (that is what they are saved for)', () => {
    renderBridge('/documents')
    setToken('tok-A')
    save()

    act(() => {
      endSession('expired')
    })

    expect(readDraft(12, 'a@example.com')).not.toBeNull()
  })

  it('also clears them on a logout while the user is on the login page', () => {
    renderBridge('/login')
    setToken('tok-A')
    save()

    act(() => {
      logout()
    })

    expect(sessionStorage.getItem(`${DRAFT_PREFIX}12`)).toBeNull()
  })
})
