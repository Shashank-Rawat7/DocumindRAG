// Tests of session.js: token validity and generations, the "safe next path" rules, the exact order
// of ending a session, and who owns the in-flight request registry.
import { describe, expect, it, vi } from 'vitest'

// Every test gets its own copy of the module. Its state (generation, ended mark, listeners,
// registry, handler) is per module instance, so no test can affect another.
async function loadSession() {
  vi.resetModules()
  return import('./session.js')
}

function registerNewRequest(session) {
  const controller = new AbortController()
  session.registerRequest(controller)
  return controller
}

// Replaces window.location (the test environment cannot navigate) and returns the replace() spy.
function stubLocation(pathname, search = '', hash = '') {
  const replace = vi.fn()
  vi.stubGlobal('location', { pathname, search, hash, origin: 'http://localhost:5173', replace })
  return replace
}

describe('token and session generation', () => {
  it('stores and reads a valid token, and reads null when none is stored', async () => {
    const session = await loadSession()

    expect(session.getToken()).toBeNull()
    expect(session.setToken('tok-1')).toBe(true)
    expect(session.getToken()).toBe('tok-1')
    expect(localStorage.getItem('access_token')).toBe('tok-1')
  })

  it.each(['tok-1', 'a.b-c_d'])(
    'a valid token (%j) is stored, starts the next generation and re-arms an ended session',
    async (token) => {
      const session = await loadSession()
      session.endSession('logout')
      const before = session.captureSession().generation
      expect(session.isSessionEndedForTesting()).toBe(true)

      expect(session.setToken(token)).toBe(true)

      expect(session.getToken()).toBe(token)
      expect(session.captureSession().generation).toBe(before + 1)
      expect(session.isSessionEndedForTesting()).toBe(false)
    },
  )

  it.each([
    ['null', null],
    ['the empty string', ''],
    ['only whitespace', '   '],
    ['an inner space', 'has space'],
    ['a C0 control (U+0001)', '\u0001'],
    ['DEL (U+007F)', '\u007f'],
    ['a C1 control (U+0085)', '\u0085'],
  ])('an invalid token (%s) stores nothing, changes no generation and re-arms nothing', async (_name, token) => {
    const session = await loadSession()
    session.endSession('logout')
    const before = session.captureSession().generation

    expect(session.setToken(token)).toBe(false)

    expect(localStorage.getItem('access_token')).toBeNull()
    expect(session.captureSession().generation).toBe(before)
    expect(session.isSessionEndedForTesting()).toBe(true)
  })

  it('an invalid token does not clear a valid token that is already stored', async () => {
    const session = await loadSession()
    session.setToken('good-token')
    const before = session.captureSession().generation

    expect(session.setToken('')).toBe(false)
    expect(session.setToken(null)).toBe(false)

    expect(session.getToken()).toBe('good-token')
    expect(session.captureSession().generation).toBe(before)
  })

  it('an invalid token does not re-arm an ended session: nothing is notified again', async () => {
    const session = await loadSession()
    const listener = vi.fn()
    session.onSessionEnd(listener)
    session.setToken('tok-1')
    session.endSession('logout')
    expect(listener).toHaveBeenCalledTimes(1)

    session.setToken('')

    expect(session.isSessionEndedForTesting()).toBe(true)
    expect(session.endSession('logout')).toBe(false)
    expect(listener).toHaveBeenCalledTimes(1)
    expect(session.getToken()).toBeNull()
  })

  it('the generation only ever increases: valid tokens raise it, nothing else changes it', async () => {
    const session = await loadSession()
    const seen = [session.captureSession().generation]

    session.setToken('tok-1')
    seen.push(session.captureSession().generation)
    session.setToken('')
    session.setToken(null)
    seen.push(session.captureSession().generation)
    session.endSession('logout')
    seen.push(session.captureSession().generation)
    session.logout()
    seen.push(session.captureSession().generation)
    session.setToken('tok-1')
    seen.push(session.captureSession().generation)
    session.setToken('tok-1')
    seen.push(session.captureSession().generation)

    expect(seen).toEqual([0, 1, 1, 1, 1, 2, 3])
  })

  it.each([
    ['the same token and generation', () => {}, true],
    ['the token replaced behind its back', () => localStorage.setItem('access_token', 'tok-2'), false],
    [
      'the same token string issued again in a newer generation',
      (session) => {
        session.endSession('logout')
        session.setToken('tok-1')
      },
      false,
    ],
    ['after the session ended', (session) => session.endSession('logout'), false],
  ])('isCurrentSession is judged on token and generation together: %s', async (_name, change, expected) => {
    const session = await loadSession()
    session.setToken('tok-1')

    const capture = session.captureSession()
    expect(capture).toEqual({ token: 'tok-1', generation: 1 })

    change(session)

    expect(session.isCurrentSession(capture)).toBe(expected)
  })
})

describe('safeNextPath', () => {
  const label = (value) => {
    const text = JSON.stringify(value) ?? String(value)
    return text.length > 48 ? `${text.slice(0, 45)}...` : text
  }

  const ACCEPTED = [
    ['/documents', '/documents'],
    ['/conversations/12?x=1&y=a%20b#frag', '/conversations/12?x=1&y=a%20b#frag'],
    ['/documents?next=/login', '/documents?next=/login'],
    ['/a/../documents', '/documents'],
    ['/loginx', '/loginx'],
    ['/logins/page', '/logins/page'],
  ]

  it.each(ACCEPTED)('accepts %s as %s', async (raw, expected) => {
    const { safeNextPath } = await loadSession()

    expect(safeNextPath(raw)).toBe(expected)
  })

  const REJECTED = [
    // not a usable string
    '',
    null,
    5,
    'documents',
    // absolute URLs
    'https://evil.com',
    'http:/evil.com',
    'javascript:alert(1)',
    // protocol-relative
    '//evil.com',
    '///evil.com',
    // backslashes: raw, encoded, double-encoded
    '/\\evil.com',
    '/%5Cevil.com',
    '/%5cevil',
    '/%255Cevil',
    // encoded and double-encoded leading slashes
    '/%2Fevil.com',
    '/%2F%2Fevil.com',
    '/%252F%252Fevil.com',
    '/%25252525252F',
    // control characters: raw and encoded, in the path, the query and the fragment
    '/doc\nx',
    '/doc\tx',
    '/%0d%0aSet-Cookie:x',
    '/%09',
    '/%00',
    '/a%0Ab',
    '/x?q=%0d%0a',
    '/x?q=a\nb',
    '/x#%0d',
    // bidirectional-text override: raw and encoded
    '/\u202eabc',
    '/%E2%80%AEabc',
    // malformed percent-escapes
    '/%',
    '/%E0%A4%A',
    // too long
    `/${'a'.repeat(2001)}`,
    // redirect loops
    '/login',
    '/login/',
    '/LOGIN',
    '/Login?next=/documents',
    '/%6Cogin',
    '/%256Cogin',
    '/register',
    '/register/x',
    '/./login',
    '/x/../login',
    '/login#x',
  ]

  it.each(REJECTED.map((raw) => [label(raw), raw]))('rejects %s', async (_label, raw) => {
    const { safeNextPath } = await loadSession()

    expect(safeNextPath(raw)).toBeNull()
  })
})

describe('buildLoginUrl', () => {
  it('sends a normal page to the login page with that page as next', async () => {
    const { buildLoginUrl } = await loadSession()

    expect(buildLoginUrl({ pathname: '/documents', search: '', hash: '' })).toBe(
      '/login?next=%2Fdocuments',
    )
  })

  it('keeps the query string and the fragment in next', async () => {
    const { buildLoginUrl } = await loadSession()

    expect(buildLoginUrl({ pathname: '/documents', search: '?a=1', hash: '#top' })).toBe(
      '/login?next=%2Fdocuments%3Fa%3D1%23top',
    )
  })

  it('is plain /login from the login page', async () => {
    const { buildLoginUrl } = await loadSession()

    expect(buildLoginUrl({ pathname: '/login', search: '?next=%2Fdocuments', hash: '' })).toBe(
      '/login',
    )
  })

  it('is plain /login from the register page', async () => {
    const { buildLoginUrl } = await loadSession()

    expect(buildLoginUrl({ pathname: '/register', search: '', hash: '' })).toBe('/login')
  })
})

describe('endSession', () => {
  it('runs its steps in order: mark ended, clear token, abort, notify, then the handler', async () => {
    const session = await loadSession()
    const events = []
    session.setToken('tok-1')
    const controller = registerNewRequest(session)
    controller.signal.addEventListener('abort', () => {
      events.push(`abort(token=${session.getToken()})`)
    })

    // Observe the moment the token is removed: the session must already be marked ended.
    const storagePrototype = Object.getPrototypeOf(localStorage)
    const originalRemoveItem = storagePrototype.removeItem
    vi.spyOn(storagePrototype, 'removeItem').mockImplementation(function removeItem(key) {
      events.push(`clear-token(ended=${session.isSessionEndedForTesting()})`)
      return originalRemoveItem.call(this, key)
    })

    session.onSessionEnd(() => {
      events.push(`listener-1(token=${session.getToken()},aborted=${controller.signal.aborted})`)
    })
    session.onSessionEnd(() => {
      events.push('listener-2')
    })
    const handler = vi.fn(() => {
      events.push('handler')
    })
    session.setSessionExpiredHandler(handler)

    expect(session.endSession('expired')).toBe(true)

    expect(events).toEqual([
      'clear-token(ended=true)',
      'abort(token=null)',
      'listener-1(token=null,aborted=true)',
      'listener-2',
      'handler',
    ])
    expect(handler).toHaveBeenCalledWith({ loginUrl: '/login?next=%2F' })
  })

  it('a logout notifies the listeners but never calls the expiry handler', async () => {
    const session = await loadSession()
    const listener = vi.fn()
    const handler = vi.fn()
    session.onSessionEnd(listener)
    session.setSessionExpiredHandler(handler)
    session.setToken('tok-1')

    expect(session.logout()).toBe(true)

    expect(listener).toHaveBeenCalledWith('logout')
    expect(handler).not.toHaveBeenCalled()
    expect(session.getToken()).toBeNull()
  })

  it('a listener that throws does not stop the other listeners or the handler', async () => {
    const session = await loadSession()
    const errorLog = vi.spyOn(console, 'error').mockImplementation(() => {})
    const after = vi.fn()
    const handler = vi.fn()
    session.onSessionEnd(() => {
      throw new Error('listener failed')
    })
    session.onSessionEnd(after)
    session.setSessionExpiredHandler(handler)

    session.endSession('expired')

    expect(after).toHaveBeenCalledTimes(1)
    expect(handler).toHaveBeenCalledTimes(1)
    expect(errorLog).toHaveBeenCalledTimes(1)
  })

  it('a handler that throws does not make endSession throw, and the listeners already ran', async () => {
    const session = await loadSession()
    const errorLog = vi.spyOn(console, 'error').mockImplementation(() => {})
    const listener = vi.fn()
    session.onSessionEnd(listener)
    session.setSessionExpiredHandler(() => {
      throw new Error('handler failed')
    })

    expect(() => session.endSession('expired')).not.toThrow()

    expect(listener).toHaveBeenCalledTimes(1)
    expect(errorLog).toHaveBeenCalledTimes(1)
  })

  it('repeated calls notify once and redirect once', async () => {
    const session = await loadSession()
    const listener = vi.fn()
    const handler = vi.fn()
    session.onSessionEnd(listener)
    session.setSessionExpiredHandler(handler)

    expect(session.endSession('expired')).toBe(true)
    expect(session.endSession('expired')).toBe(false)
    expect(session.endSession('logout')).toBe(false)

    expect(listener).toHaveBeenCalledTimes(1)
    expect(handler).toHaveBeenCalledTimes(1)
  })

  it('after a new valid token the next end notifies and redirects once more', async () => {
    const session = await loadSession()
    const listener = vi.fn()
    const handler = vi.fn()
    session.onSessionEnd(listener)
    session.setSessionExpiredHandler(handler)

    session.endSession('expired')
    session.setToken('tok-2')
    session.endSession('expired')

    expect(listener).toHaveBeenCalledTimes(2)
    expect(handler).toHaveBeenCalledTimes(2)
  })

  it('a listener that has unsubscribed is not notified', async () => {
    const session = await loadSession()
    const listener = vi.fn()
    const unsubscribe = session.onSessionEnd(listener)

    unsubscribe()
    session.endSession('logout')

    expect(listener).not.toHaveBeenCalled()
  })

  it('a listener added while listeners are being notified waits for the next end', async () => {
    const session = await loadSession()
    const late = vi.fn()
    session.onSessionEnd(() => {
      session.onSessionEnd(late)
    })

    session.endSession('logout')

    expect(late).not.toHaveBeenCalled()
  })

  it('passes the reason to the listeners', async () => {
    const session = await loadSession()
    const listener = vi.fn()
    session.setSessionExpiredHandler(() => {})
    session.onSessionEnd(listener)

    session.endSession('expired')
    session.setToken('tok-2')
    session.endSession('logout')

    expect(listener.mock.calls).toEqual([['expired'], ['logout']])
  })
})

describe('in-flight request registry', () => {
  it('endSession aborts every registered controller', async () => {
    const session = await loadSession()
    const first = registerNewRequest(session)
    const second = registerNewRequest(session)

    session.endSession('logout')

    expect(first.signal.aborted).toBe(true)
    expect(second.signal.aborted).toBe(true)
  })

  it('aborting alone does not unregister: the request removes its own entry', async () => {
    const session = await loadSession()
    const first = registerNewRequest(session)
    const second = registerNewRequest(session)

    session.endSession('logout')

    expect(first.signal.aborted).toBe(true)
    expect(session.inFlightCountForTesting()).toBe(2)

    session.unregisterRequest(first)
    session.unregisterRequest(second)

    expect(session.inFlightCountForTesting()).toBe(0)
  })

  it('unregisterRequest removes only the controller it is given, and is safe to repeat', async () => {
    const session = await loadSession()
    const first = registerNewRequest(session)
    const second = registerNewRequest(session)

    session.unregisterRequest(first)
    session.unregisterRequest(first)

    expect(session.inFlightCountForTesting()).toBe(1)
    session.endSession('logout')
    expect(first.signal.aborted).toBe(false)
    expect(second.signal.aborted).toBe(true)
  })

  it('a request registered in a later session is not touched by the earlier end', async () => {
    const session = await loadSession()
    const earlier = registerNewRequest(session)
    session.endSession('logout')

    session.setToken('tok-2')
    const later = registerNewRequest(session)

    expect(earlier.signal.aborted).toBe(true)
    expect(later.signal.aborted).toBe(false)
    expect(session.inFlightCountForTesting()).toBe(2)
  })
})

describe('the default expiry handler', () => {
  it('goes to the login page with the current page as next', async () => {
    const session = await loadSession()
    const replace = stubLocation('/documents', '?a=1')

    session.endSession('expired')

    expect(replace).toHaveBeenCalledTimes(1)
    expect(replace).toHaveBeenCalledWith('/login?next=%2Fdocuments%3Fa%3D1')
  })

  it('does nothing on the login page', async () => {
    const session = await loadSession()
    const replace = stubLocation('/login')

    session.endSession('expired')

    expect(replace).not.toHaveBeenCalled()
  })

  it('does nothing on the register page', async () => {
    const session = await loadSession()
    const replace = stubLocation('/register')

    session.endSession('expired')

    expect(replace).not.toHaveBeenCalled()
  })
})
