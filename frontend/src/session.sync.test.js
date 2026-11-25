// Tests of the cross-tab part of session.js: the subscriptions, the reconciliation with the stored
// token, the action generation that decides whether a login may still establish a session, and the
// rule that the session generation changes exactly when the identity does.
import { afterEach, describe, expect, it, vi } from 'vitest'

// Every test gets its own copy of the module (its state is per module instance).
async function loadSession() {
  vi.resetModules()
  return import('./session.js')
}

function registerNewRequest(session) {
  const controller = new AbortController()
  session.registerRequest(controller)
  return controller
}

// Every storage sync a test starts is stopped afterwards. Otherwise the listener of one module
// copy would stay on `window` and see the events of the next test.
const stops = []

function startSync(session) {
  const stop = session.startStorageSync()
  stops.push(stop)
  return stop
}

afterEach(() => {
  while (stops.length > 0) {
    stops.pop()()
  }
})

// jsdom does not deliver `storage` events itself (a real browser only does for other tabs), so a
// test makes the event.
function dispatchTokenEvent({
  key = 'access_token',
  oldValue = null,
  newValue = null,
  storageArea = localStorage,
} = {}) {
  window.dispatchEvent(new StorageEvent('storage', { key, oldValue, newValue, storageArea }))
}

// What another tab's write looks like to this tab: the storage changes, then the event arrives.
function remoteChange(newValue) {
  const oldValue = localStorage.getItem('access_token')

  if (newValue === null) {
    localStorage.removeItem('access_token')
  } else {
    localStorage.setItem('access_token', newValue)
  }

  dispatchTokenEvent({ oldValue, newValue })
}

const generationOf = (session) => session.captureSession().generation

describe('subscribeSession', () => {
  it('a valid setToken notifies the subscribers once', async () => {
    const session = await loadSession()
    const subscriber = vi.fn()
    session.subscribeSession(subscriber)

    session.setToken('tok-1')

    expect(subscriber).toHaveBeenCalledTimes(1)
  })

  it('an invalid setToken notifies nobody', async () => {
    const session = await loadSession()
    const subscriber = vi.fn()
    session.subscribeSession(subscriber)

    session.setToken('')
    session.setToken(null)
    session.setToken('has space')

    expect(subscriber).not.toHaveBeenCalled()
  })

  it('endSession notifies once, and a repeated call is silent', async () => {
    const session = await loadSession()
    session.setSessionExpiredHandler(() => {})
    session.setToken('tok-1')
    const subscriber = vi.fn()
    session.subscribeSession(subscriber)

    session.endSession('expired')
    session.endSession('expired')

    expect(subscriber).toHaveBeenCalledTimes(1)
  })

  it('an unsubscribed subscriber is not notified', async () => {
    const session = await loadSession()
    const subscriber = vi.fn()
    const unsubscribe = session.subscribeSession(subscriber)

    unsubscribe()
    session.setToken('tok-1')

    expect(subscriber).not.toHaveBeenCalled()
  })

  it('a subscriber that throws does not stop the others', async () => {
    const session = await loadSession()
    const errorLog = vi.spyOn(console, 'error').mockImplementation(() => {})
    const after = vi.fn()
    session.subscribeSession(() => {
      throw new Error('subscriber failed')
    })
    session.subscribeSession(after)

    session.setToken('tok-1')

    expect(after).toHaveBeenCalledTimes(1)
    expect(errorLog).toHaveBeenCalledTimes(1)
  })
})

describe('reconciling with the stored token', () => {
  // [name, how this tab's session starts, what the other tab then does, what must be true after]
  const ROWS = [
    [
      'R1: the token this session belongs to was removed elsewhere: ends as a logout',
      (session) => session.setToken('tok-A'),
      () => remoteChange(null),
      { generationDelta: 0, listener: [['logout']], aborted: true, ended: true, storage: null, subscriber: 1 },
    ],
    [
      'R2: the stored value became invalid: treated as removed (and not touched)',
      (session) => session.setToken('tok-A'),
      () => remoteChange('has space'),
      {
        generationDelta: 0,
        listener: [['logout']],
        aborted: true,
        ended: true,
        storage: 'has space',
        subscriber: 1,
      },
    ],
    [
      'R3: another token replaced it: ends as "replaced", adopts the new one, keeps it stored',
      (session) => session.setToken('tok-A'),
      () => remoteChange('tok-B'),
      { generationDelta: 1, listener: [['replaced']], aborted: true, ended: false, storage: 'tok-B', subscriber: 1 },
    ],
    [
      'R4: a session that had ended adopts a token that appeared (nothing to end)',
      (session) => {
        session.setToken('tok-A')
        session.endSession('logout')
      },
      () => remoteChange('tok-B'),
      { generationDelta: 1, listener: [], aborted: false, ended: false, storage: 'tok-B', subscriber: 1 },
    ],
    [
      'R5: a tab that never had a session (not ended) adopts a token that appeared',
      () => {},
      () => remoteChange('tok-B'),
      { generationDelta: 1, listener: [], aborted: false, ended: false, storage: 'tok-B', subscriber: 1 },
    ],
    [
      'R6: a stale event while the stored token is still the session token changes nothing',
      (session) => session.setToken('tok-A'),
      () => dispatchTokenEvent({ oldValue: 'tok-A', newValue: 'tok-A' }),
      { generationDelta: 0, listener: [], aborted: false, ended: false, storage: 'tok-A', subscriber: 0 },
    ],
    [
      'R7: no session and no token: nothing to do',
      () => {},
      () => dispatchTokenEvent(),
      { generationDelta: 0, listener: [], aborted: false, ended: false, storage: null, subscriber: 0 },
    ],
    [
      'R8: no session and an invalid stored value: nothing to do',
      () => {},
      () => remoteChange('has space'),
      { generationDelta: 0, listener: [], aborted: false, ended: false, storage: 'has space', subscriber: 0 },
    ],
  ]

  it.each(ROWS)('%s', async (_name, arrange, change, expected) => {
    const session = await loadSession()
    const handler = vi.fn()
    session.setSessionExpiredHandler(handler)
    arrange(session)

    // Watched only from here on, so what arrange did is not counted.
    const listener = vi.fn()
    const subscriber = vi.fn()
    session.onSessionEnd(listener)
    session.subscribeSession(subscriber)
    const controller = registerNewRequest(session)
    startSync(session)
    const before = generationOf(session)

    change()

    expect(generationOf(session) - before).toBe(expected.generationDelta)
    expect(listener.mock.calls).toEqual(expected.listener)
    expect(controller.signal.aborted).toBe(expected.aborted)
    expect(session.isSessionEndedForTesting()).toBe(expected.ended)
    expect(localStorage.getItem('access_token')).toBe(expected.storage)
    expect(subscriber).toHaveBeenCalledTimes(expected.subscriber)
    // The expiry handler is for an expired session only; another tab's change is never that.
    expect(handler).not.toHaveBeenCalled()
  })
})

describe('storage events', () => {
  it('ignores a change to another key', async () => {
    const session = await loadSession()
    const listener = vi.fn()
    session.onSessionEnd(listener)
    session.setToken('tok-A')
    startSync(session)
    localStorage.setItem('access_token', 'tok-B') // moved, but the event below is about "theme"

    dispatchTokenEvent({ key: 'theme', oldValue: null, newValue: 'dark' })

    expect(listener).not.toHaveBeenCalled()
    expect(generationOf(session)).toBe(1)
    expect(session.isSessionEndedForTesting()).toBe(false)
  })

  it('ignores an event from sessionStorage', async () => {
    const session = await loadSession()
    const listener = vi.fn()
    session.onSessionEnd(listener)
    session.setToken('tok-A')
    startSync(session)
    localStorage.setItem('access_token', 'tok-B')

    dispatchTokenEvent({ oldValue: 'tok-A', newValue: 'tok-B', storageArea: sessionStorage })

    expect(listener).not.toHaveBeenCalled()
    expect(generationOf(session)).toBe(1)
  })

  it('looks at the token when the whole storage was cleared (key is null)', async () => {
    const session = await loadSession()
    const listener = vi.fn()
    session.onSessionEnd(listener)
    session.setToken('tok-A')
    startSync(session)
    localStorage.clear()

    dispatchTokenEvent({ key: null })

    expect(listener.mock.calls).toEqual([['logout']])
  })

  it('does not trust the event: it says removed, but the token is still stored', async () => {
    const session = await loadSession()
    const listener = vi.fn()
    session.onSessionEnd(listener)
    session.setToken('tok-A')
    startSync(session)

    dispatchTokenEvent({ oldValue: 'tok-A', newValue: null })

    expect(listener).not.toHaveBeenCalled()
    expect(session.isSessionEndedForTesting()).toBe(false)
    expect(localStorage.getItem('access_token')).toBe('tok-A')
  })

  it('does not trust the event: it says tok-B, but the storage is empty', async () => {
    const session = await loadSession()
    const listener = vi.fn()
    session.onSessionEnd(listener)
    session.setToken('tok-A')
    startSync(session)
    localStorage.removeItem('access_token')

    dispatchTokenEvent({ oldValue: 'tok-A', newValue: 'tok-B' })

    expect(listener.mock.calls).toEqual([['logout']])
    expect(generationOf(session)).toBe(1) // nothing was adopted
    expect(localStorage.getItem('access_token')).toBeNull()
  })

  it('handles delayed events about a change that has since moved on', async () => {
    const session = await loadSession()
    const listener = vi.fn()
    const subscriber = vi.fn()
    session.onSessionEnd(listener)
    session.setToken('tok-A')
    session.subscribeSession(subscriber)
    subscriber.mockClear()
    startSync(session)
    // Another tab logged out and then signed in as tok-B. Both events arrive late, when the storage
    // already holds the final state.
    localStorage.setItem('access_token', 'tok-B')

    dispatchTokenEvent({ oldValue: 'tok-A', newValue: null })
    dispatchTokenEvent({ oldValue: null, newValue: 'tok-B' })

    expect(listener.mock.calls).toEqual([['replaced']])
    expect(generationOf(session)).toBe(2)
    expect(subscriber).toHaveBeenCalledTimes(1)
    expect(localStorage.getItem('access_token')).toBe('tok-B')
  })

  it('handles repeated identical events once', async () => {
    const session = await loadSession()
    const listener = vi.fn()
    const subscriber = vi.fn()
    session.onSessionEnd(listener)
    session.setToken('tok-A')
    session.subscribeSession(subscriber)
    subscriber.mockClear()
    startSync(session)

    remoteChange(null)
    dispatchTokenEvent({ oldValue: 'tok-A', newValue: null })
    dispatchTokenEvent({ oldValue: 'tok-A', newValue: null })

    expect(listener).toHaveBeenCalledTimes(1)
    expect(subscriber).toHaveBeenCalledTimes(1)
  })

  it('never writes to the storage when another tab caused the change', async () => {
    const session = await loadSession()
    session.setToken('tok-A')
    startSync(session)
    const storage = Object.getPrototypeOf(localStorage)

    // Another tab signed in as someone else. Removing "our" token here would delete theirs.
    localStorage.setItem('access_token', 'tok-B')
    const setItem = vi.spyOn(storage, 'setItem')
    const removeItem = vi.spyOn(storage, 'removeItem')
    dispatchTokenEvent({ oldValue: 'tok-A', newValue: 'tok-B' })

    expect(setItem).not.toHaveBeenCalled()
    expect(removeItem).not.toHaveBeenCalled()
    expect(localStorage.getItem('access_token')).toBe('tok-B')
    expect(session.isSessionEndedForTesting()).toBe(false)

    // The same when another tab logged out.
    setItem.mockRestore()
    removeItem.mockRestore()
    localStorage.removeItem('access_token')
    const setItemAgain = vi.spyOn(storage, 'setItem')
    const removeItemAgain = vi.spyOn(storage, 'removeItem')
    dispatchTokenEvent({ oldValue: 'tok-B', newValue: null })

    expect(setItemAgain).not.toHaveBeenCalled()
    expect(removeItemAgain).not.toHaveBeenCalled()
    expect(session.isSessionEndedForTesting()).toBe(true)
  })
})

describe('the action generation: the last explicit session action wins', () => {
  // A login captures getActionGeneration() when it is submitted. These rows put an action between
  // the submit and the answer.
  const SUPERSEDING = [
    [
      'an explicit logout',
      (session) => session.setToken('tok-A'),
      (session) => session.logout(),
    ],
    [
      'an explicit logout on a session that had already ended',
      (session) => {
        session.setToken('tok-A')
        session.endSession('logout')
      },
      (session) => session.logout(),
    ],
    [
      'a logout in another tab',
      (session) => {
        session.setToken('tok-A')
        startSync(session)
      },
      () => remoteChange(null),
    ],
    [
      'a login in another tab',
      (session) => startSync(session),
      () => remoteChange('tok-B'),
    ],
    [
      'a login as someone else in another tab',
      (session) => {
        session.setToken('tok-A')
        startSync(session)
      },
      () => remoteChange('tok-B'),
    ],
  ]

  it.each(SUPERSEDING)(
    'a login submitted before %s is superseded and stores nothing',
    async (_name, arrange, act) => {
      const session = await loadSession()
      session.setSessionExpiredHandler(() => {})
      arrange(session)
      const submitted = session.getActionGeneration()

      act(session)
      const storedBefore = localStorage.getItem('access_token')
      const generationBefore = generationOf(session)
      const endedBefore = session.isSessionEndedForTesting()

      expect(session.establishSession('tok-NEW', submitted)).toBe('superseded')

      expect(localStorage.getItem('access_token')).toBe(storedBefore)
      expect(generationOf(session)).toBe(generationBefore)
      expect(session.isSessionEndedForTesting()).toBe(endedBefore)
    },
  )

  const NOT_SUPERSEDING = [
    [
      'an expiry (it is not an explicit action)',
      (session) => session.setToken('tok-A'),
      (session) => session.endSession('expired'),
    ],
    [
      'a repeated event that changes nothing',
      (session) => {
        session.setToken('tok-A')
        startSync(session)
      },
      () => dispatchTokenEvent({ oldValue: 'tok-A', newValue: 'tok-A' }),
    ],
    [
      'an event about another key',
      (session) => {
        session.setToken('tok-A')
        startSync(session)
      },
      () => dispatchTokenEvent({ key: 'theme', oldValue: null, newValue: 'dark' }),
    ],
  ]

  it.each(NOT_SUPERSEDING)(
    'a login submitted before %s still establishes the session',
    async (_name, arrange, act) => {
      const session = await loadSession()
      session.setSessionExpiredHandler(() => {})
      arrange(session)
      const submitted = session.getActionGeneration()

      act(session)

      expect(session.establishSession('tok-NEW', submitted)).toBe('established')
      expect(localStorage.getItem('access_token')).toBe('tok-NEW')
      expect(session.isSessionEndedForTesting()).toBe(false)
    },
  )

  const SUBMITTED_AFTER = [
    [
      'an explicit logout',
      (session) => session.setToken('tok-A'),
      (session) => session.logout(),
    ],
    [
      'a logout in another tab',
      (session) => {
        session.setToken('tok-A')
        startSync(session)
      },
      () => remoteChange(null),
    ],
  ]

  it.each(SUBMITTED_AFTER)(
    'a login submitted after %s establishes the session',
    async (_name, arrange, act) => {
      const session = await loadSession()
      session.setSessionExpiredHandler(() => {})
      arrange(session)
      act(session)

      const submitted = session.getActionGeneration() // captured after the action

      expect(session.establishSession('tok-NEW', submitted)).toBe('established')
      expect(localStorage.getItem('access_token')).toBe('tok-NEW')
      expect(session.isSessionEndedForTesting()).toBe(false)
    },
  )

  it('an invalid token is "invalid" even for a superseded login, and touches nothing', async () => {
    const session = await loadSession()
    session.setToken('tok-A')
    const submitted = session.getActionGeneration()
    session.logout()
    const generationBefore = generationOf(session)

    expect(session.establishSession('has space', submitted)).toBe('invalid')
    expect(session.establishSession('', submitted)).toBe('invalid')
    expect(session.establishSession(null, submitted)).toBe('invalid')

    expect(localStorage.getItem('access_token')).toBeNull()
    expect(generationOf(session)).toBe(generationBefore)
    expect(session.isSessionEndedForTesting()).toBe(true)
  })
})

describe('the storage sync lifecycle', () => {
  it('reads the stored token as its baseline when it starts', async () => {
    const session = await loadSession()
    const listener = vi.fn()
    session.onSessionEnd(listener)
    localStorage.setItem('access_token', 'tok-A') // inherited from an earlier visit, no setToken
    startSync(session)

    remoteChange(null)

    expect(listener.mock.calls).toEqual([['logout']])
  })

  it('stops listening when the returned function is called', async () => {
    const session = await loadSession()
    const listener = vi.fn()
    session.onSessionEnd(listener)
    session.setToken('tok-A')
    const stop = startSync(session)

    stop()
    remoteChange(null)

    expect(listener).not.toHaveBeenCalled()
    expect(session.isSessionEndedForTesting()).toBe(false)
  })

  it('starting twice keeps one listener, and it runs until both have stopped', async () => {
    const session = await loadSession()
    const listener = vi.fn()
    session.onSessionEnd(listener)
    session.setToken('tok-A')
    const stopFirst = startSync(session)
    const stopSecond = startSync(session)

    remoteChange(null)
    expect(listener).toHaveBeenCalledTimes(1) // one listener, not two

    // Stopping one of the two (even twice) leaves the sync running.
    session.setToken('tok-A')
    stopFirst()
    stopFirst()
    remoteChange(null)
    expect(listener).toHaveBeenCalledTimes(2)

    // Stopping the last one ends it.
    session.setToken('tok-A')
    stopSecond()
    remoteChange(null)
    expect(listener).toHaveBeenCalledTimes(2)
  })

  it('start, stop, start (the order React StrictMode uses) ends up listening', async () => {
    const session = await loadSession()
    const listener = vi.fn()
    session.onSessionEnd(listener)
    session.setToken('tok-A')
    const stopFirst = startSync(session)
    stopFirst()
    startSync(session)

    remoteChange(null)

    expect(listener).toHaveBeenCalledTimes(1)
  })
})

describe('the session generation changes exactly when the identity does', () => {
  // [name, a scenario that returns how much the generation moved, the expected amount]
  const ROWS = [
    [
      'a valid setToken',
      (session) => {
        const before = generationOf(session)
        session.setToken('tok-A')
        return generationOf(session) - before
      },
      1,
    ],
    [
      'a token adopted by a session that had ended',
      (session) => {
        session.setToken('tok-A')
        session.endSession('logout')
        startSync(session)
        const before = generationOf(session)
        remoteChange('tok-B')
        return generationOf(session) - before
      },
      1,
    ],
    [
      'a token adopted by a tab that never had a session',
      (session) => {
        startSync(session)
        const before = generationOf(session)
        remoteChange('tok-B')
        return generationOf(session) - before
      },
      1,
    ],
    [
      'a replacement by another tab (once, not twice)',
      (session) => {
        session.setToken('tok-A')
        startSync(session)
        const before = generationOf(session)
        remoteChange('tok-B')
        return generationOf(session) - before
      },
      1,
    ],
    [
      'a logout in another tab',
      (session) => {
        session.setToken('tok-A')
        startSync(session)
        const before = generationOf(session)
        remoteChange(null)
        return generationOf(session) - before
      },
      0,
    ],
    [
      'an expiry',
      (session) => {
        session.setSessionExpiredHandler(() => {})
        session.setToken('tok-A')
        const before = generationOf(session)
        session.endSession('expired')
        return generationOf(session) - before
      },
      0,
    ],
    [
      'an event that changes nothing',
      (session) => {
        session.setToken('tok-A')
        startSync(session)
        const before = generationOf(session)
        dispatchTokenEvent({ oldValue: 'tok-A', newValue: 'tok-A' })
        return generationOf(session) - before
      },
      0,
    ],
    [
      'an invalid setToken',
      (session) => {
        const before = generationOf(session)
        session.setToken('has space')
        session.setToken('')
        return generationOf(session) - before
      },
      0,
    ],
    [
      'a superseded login',
      (session) => {
        session.setToken('tok-A')
        const submitted = session.getActionGeneration()
        session.logout()
        const before = generationOf(session)
        expect(session.establishSession('tok-X', submitted)).toBe('superseded')
        return generationOf(session) - before
      },
      0,
    ],
  ]

  it.each(ROWS)('%s', async (_name, scenario, expectedDelta) => {
    const session = await loadSession()

    expect(scenario(session)).toBe(expectedDelta)
  })
})
