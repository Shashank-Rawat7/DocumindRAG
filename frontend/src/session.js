// The browser session: the access token, the "session ended" lifecycle, the registry of in-flight
// protected requests, the cross-tab synchronisation, and the safe "where to go after login" path.
//
// This module never imports api.js (api.js imports it), and it never calls fetch.
//
// State is module-level and per page load (per tab). Tests reload the module for a clean slate.

const TOKEN_KEY = 'access_token'
const LOGIN_PATH = '/login'
const REGISTER_PATH = '/register'
const MAX_NEXT_LENGTH = 2000
const MAX_DECODE_ROUNDS = 4

// --- character checks ---------------------------------------------------------------------
//
// Done by code point instead of a regular expression because ESLint's no-control-regex rule
// rejects control characters inside a regex.

function isControlCode(code) {
  // C0 controls (including tab, newline, carriage return), DEL, and C1 controls (U+0080-U+009F,
  // which includes U+0085 NEXT LINE).
  return code <= 0x1f || (code >= 0x7f && code <= 0x9f)
}

function isBidiOrFormatCode(code) {
  return (
    code === 0x061c ||
    (code >= 0x200b && code <= 0x200f) ||
    (code >= 0x202a && code <= 0x202e) ||
    (code >= 0x2060 && code <= 0x2064) ||
    (code >= 0x2066 && code <= 0x2069) ||
    code === 0xfeff
  )
}

function hasCharacter(text, isForbidden) {
  for (const character of text) {
    if (isForbidden(character.codePointAt(0), character)) {
      return true
    }
  }

  return false
}

// A token is opaque to the frontend (no JWT parsing). It only has to be safe to store and to put
// in an Authorization header: a non-empty string without whitespace, C0 controls, DEL or C1
// controls.
function isValidToken(token) {
  return (
    typeof token === 'string' &&
    token !== '' &&
    !hasCharacter(token, (code, character) => isControlCode(code) || /\s/.test(character))
  )
}

// --- session state ------------------------------------------------------------------------

// Counts the sessions started by this page load. It only ever goes up, and it goes up exactly
// once per identity change: a valid setToken() or the adoption of a token another tab stored.
// 0 means "a token inherited from storage, or none yet". A protected request remembers the
// generation it was sent under, so a late 401 from an old session can never end a newer one, even
// if the newer session was issued the very same token string. The protected part of the UI is
// keyed by it, so an identity change remounts those pages (see RequireAuth).
let generation = 0

// Counts the explicit session actions of this tab and of other tabs: a logout, and every change
// of the stored token that another tab made. A login remembers the value it was submitted under
// and may establish a session only if it is unchanged (see establishSession). An expiry is not an
// explicit action, so it does not count. Separate from `generation` on purpose.
let actionGeneration = 0

// The token this tab's session belongs to, or null when it has none. Set by a valid setToken()
// and by adoption, cleared when the session ends, and read from storage when the storage sync
// starts. Cross-tab changes are judged against it, never against what a storage event claims.
let boundToken = null

// True from endSession() until the next valid setToken() (or adopted token).
let ended = false

// Controllers of the protected requests that are in flight. endSession() aborts them; each
// request removes its own entry in its `finally` block (it is the only place that does).
const inFlight = new Set()

// Told when the session ends (with the reason).
const listeners = new Set()

// Told whenever what the session looks like changed (token set, session ended, token adopted).
// They take no arguments: React's useSyncExternalStore re-reads the state itself.
const subscribers = new Set()

export function getToken() {
  return localStorage.getItem(TOKEN_KEY)
}

// The stored token, or null when there is none or it is not a valid token.
function storedToken() {
  const token = getToken()

  return isValidToken(token) ? token : null
}

/**
 * Stores a new token and starts a new session. Only a valid token does anything: for an invalid
 * one (null, undefined, empty, whitespace, control characters, a non-string) nothing is stored,
 * the generation does not change, the session is not re-armed, and an existing token is kept.
 * @returns {boolean} true when the token was stored
 */
export function setToken(token) {
  if (!isValidToken(token)) {
    return false
  }

  localStorage.setItem(TOKEN_KEY, token)
  boundToken = token
  generation += 1
  ended = false
  notifySubscribers()

  return true
}

function clearToken() {
  localStorage.removeItem(TOKEN_KEY)
}

/** The token and generation as one snapshot; read together, with no await in between. */
export function captureSession() {
  return { token: getToken(), generation }
}

/** True only while both the token and the generation still match the snapshot. */
export function isCurrentSession(capture) {
  return capture.generation === generation && capture.token === getToken()
}

/** The value a login captures when it is submitted (see establishSession). */
export function getActionGeneration() {
  return actionGeneration
}

/**
 * Establishes the session for a successful login response, unless the login is out of date.
 * `submittedActionGeneration` is what getActionGeneration() returned when the login was submitted.
 * An invalid token is "invalid" whatever else is true. A login that a logout or a remote session
 * change has overtaken since it was submitted is "superseded": nothing is stored and the session
 * is not re-armed. A login submitted after such an action captured the newer value, so it passes.
 * @returns {'established' | 'superseded' | 'invalid'}
 */
export function establishSession(token, submittedActionGeneration) {
  if (!isValidToken(token)) {
    return 'invalid'
  }

  if (submittedActionGeneration !== actionGeneration) {
    return 'superseded'
  }

  setToken(token)

  return 'established'
}

// --- in-flight registry -------------------------------------------------------------------

export function registerRequest(controller) {
  inFlight.add(controller)
}

export function unregisterRequest(controller) {
  inFlight.delete(controller)
}

// --- subscriptions ------------------------------------------------------------------------

function reportFailure(what, error) {
  console.error(`Session ${what} failed`, error)
}

/**
 * Subscribes to changes of the session's state. The subscriber takes no arguments. Returns an
 * unsubscribe function. Shaped for React's useSyncExternalStore.
 * @param {() => void} subscriber
 */
export function subscribeSession(subscriber) {
  subscribers.add(subscriber)

  return () => {
    subscribers.delete(subscriber)
  }
}

function notifySubscribers() {
  for (const subscriber of [...subscribers]) {
    try {
      subscriber()
    } catch (error) {
      reportFailure('subscriber', error)
    }
  }
}

// --- ending the session -------------------------------------------------------------------

let expiredHandler = defaultExpiredHandler

/**
 * Replaces what happens when the session expires. The handler receives `{ loginUrl }`. Pass null
 * to restore the default (a full-page navigation to the login page).
 */
export function setSessionExpiredHandler(handler) {
  expiredHandler = handler ?? defaultExpiredHandler
}

/**
 * Subscribes to the end of the session. The listener receives the reason. Returns an unsubscribe
 * function.
 *  - 'expired': a protected request was refused (or there was no token)
 *  - 'logout': the user logged out here, or another tab removed the token
 *  - 'replaced': another tab signed in with a different token, so this tab's session is now
 *    another user's. The new session is adopted right after the listeners have run.
 * @param {(reason: 'expired' | 'logout' | 'replaced') => void} listener
 */
export function onSessionEnd(listener) {
  listeners.add(listener)

  return () => {
    listeners.delete(listener)
  }
}

// The one place a session is ended. `clearStorage` is false when another tab caused the end: the
// stored token then belongs to that tab (it may be the new user's), so it must not be removed.
// `notify` is false when the caller notifies the subscribers itself, once, after the final state.
function endSessionInternal(reason, { clearStorage, notify }) {
  if (ended) {
    return false
  }

  ended = true
  boundToken = null

  if (clearStorage) {
    clearToken()
  }

  for (const controller of [...inFlight]) {
    controller.abort(new DOMException('The session ended.', 'AbortError'))
  }

  for (const listener of [...listeners]) {
    try {
      listener(reason)
    } catch (error) {
      reportFailure('listener', error)
    }
  }

  if (notify) {
    notifySubscribers()
  }

  if (reason === 'expired') {
    try {
      expiredHandler({ loginUrl: buildLoginUrl(window.location) })
    } catch (error) {
      reportFailure('handler', error)
    }
  }

  return true
}

/**
 * Ends the session. The order is part of the contract:
 *  1. mark the session ended (a second call returns false and does nothing at all)
 *  2. clear the token
 *  3. abort the in-flight protected requests (public requests are never registered)
 *  4. notify every listener with the reason
 *  5. notify the subscribers
 *  6. for 'expired' only, call the expiry handler
 * A listener, subscriber or handler that throws is logged and never stops the rest.
 * @param {'expired' | 'logout'} reason
 * @returns {boolean} false when the session had already ended
 */
export function endSession(reason) {
  return endSessionInternal(reason, { clearStorage: true, notify: true })
}

/**
 * Ends the session on the user's request. It does not navigate: the caller does that. It is an
 * explicit action, so it also invalidates a login that was submitted earlier and has not been
 * answered yet, even when the session had already ended.
 */
export function logout() {
  actionGeneration += 1

  return endSession('logout')
}

// --- other tabs ---------------------------------------------------------------------------

// Brings this tab in line with the token that is stored right now. A `storage` event is only the
// reason to look; what it says is never used, so a stale, delayed, repeated or reordered event
// cannot do harm. Judged against the stored token (an invalid value counts as none) and the token
// this tab's session belongs to:
//  - the same: nothing to do
//  - this tab had a session, the stored token is gone: the other tab logged out ('logout')
//  - this tab had a session, the stored token is another one: the other tab signed in as someone
//    else ('replaced'), and that session is adopted
//  - this tab had no session (ended, or never had one), a token appeared: it is adopted
// Adoption starts a new generation, exactly once. Nothing here writes to storage.
function reconcileWithStorage() {
  const stored = storedToken()

  if (stored === boundToken) {
    return
  }

  actionGeneration += 1

  if (boundToken !== null) {
    endSessionInternal(stored === null ? 'logout' : 'replaced', {
      clearStorage: false,
      notify: false,
    })
  }

  if (stored !== null) {
    boundToken = stored
    generation += 1
    ended = false
  }

  notifySubscribers()
}

function handleStorageEvent(event) {
  // Only changes to the token matter: another key, or sessionStorage, is none of our business.
  // A null key means the whole storage was cleared.
  if (event.storageArea !== localStorage) {
    return
  }

  if (event.key !== null && event.key !== TOKEN_KEY) {
    return
  }

  reconcileWithStorage()
}

// How many callers have started the sync and not stopped it yet. The listener is attached for the
// first and removed with the last, so starting twice (React StrictMode) never stacks listeners.
let syncUsers = 0

/**
 * Starts listening for token changes made by other tabs. Returns the function that stops it.
 * Each call reads the stored token as the baseline for this tab's session.
 */
export function startStorageSync() {
  boundToken = ended ? null : storedToken()

  if (syncUsers === 0) {
    window.addEventListener('storage', handleStorageEvent)
  }

  syncUsers += 1

  let stopped = false

  return () => {
    if (stopped) {
      return
    }

    stopped = true
    syncUsers -= 1

    if (syncUsers === 0) {
      window.removeEventListener('storage', handleStorageEvent)
    }
  }
}

// --- login redirect -----------------------------------------------------------------------

// Whether a pathname is the login or register page (any case, with or without a trailing slash).
export function isAuthPagePath(pathname) {
  const path = pathname.toLowerCase().replace(/\/+$/, '')

  return path === LOGIN_PATH || path === REGISTER_PATH
}

function defaultExpiredHandler({ loginUrl }) {
  // Never redirect from the login or register page itself.
  if (isAuthPagePath(window.location.pathname)) {
    return
  }

  // replace(), not assign(): Back must not return to the page whose session has expired.
  window.location.replace(loginUrl)
}

// Decodes percent-escapes until the text stops changing, so double-encoded input cannot hide
// anything. Returns null when the first round is malformed or the text is still changing after
// the last round. A later round that fails only means the text holds a literal "%" (for example
// "50%25" decodes to "50%"), which is fine.
function decodeFully(text) {
  let current = text

  for (let round = 0; round < MAX_DECODE_ROUNDS; round += 1) {
    let next

    try {
      next = decodeURIComponent(current)
    } catch {
      return round === 0 ? null : current
    }

    if (next === current) {
      return current
    }

    current = next
  }

  return null
}

function isBadPathCode(code) {
  return isControlCode(code) || code === 0x5c || isBidiOrFormatCode(code)
}

/**
 * Returns `raw` as a safe same-origin path (with its query string and fragment) to go to after
 * login, or null. Anything doubtful is null, and the caller then uses its default page.
 * @param {unknown} raw
 * @param {string} [origin]
 * @returns {string | null}
 */
export function safeNextPath(raw, origin = window.location.origin) {
  if (typeof raw !== 'string' || raw === '' || raw.length > MAX_NEXT_LENGTH) {
    return null
  }

  // Raw controls, backslashes and bidi/format characters (the URL parser would silently drop or
  // rewrite some of them).
  if (hasCharacter(raw, isBadPathCode)) {
    return null
  }

  // One leading "/" and not "//" (protocol-relative).
  if (raw[0] !== '/' || raw[1] === '/') {
    return null
  }

  let url

  try {
    url = new URL(raw, origin)
  } catch {
    return null
  }

  // Defence in depth. With the checks above no input can reach a different origin.
  if (url.origin !== origin) {
    return null
  }

  const decodedParts = []

  for (const part of [url.pathname, url.search, url.hash]) {
    const decoded = decodeFully(part)

    if (decoded === null || hasCharacter(decoded, isBadPathCode)) {
      return null
    }

    decodedParts.push(decoded)
  }

  const decodedPath = decodedParts[0]

  if (decodedPath.startsWith('//')) {
    return null
  }

  // No redirect loops: the login and register pages (and anything under them) are never a
  // destination. Case-insensitive, because the router matches routes that way.
  const comparable = decodedPath.toLowerCase().replace(/\/+$/, '')

  for (const blocked of [LOGIN_PATH, REGISTER_PATH]) {
    if (comparable === blocked || comparable.startsWith(`${blocked}/`)) {
      return null
    }
  }

  return url.pathname + url.search + url.hash
}

/**
 * The login URL to send an expired session to: "/login?next=<where the user was>", or plain
 * "/login" when they are on the login or register page or where they were is not a safe path.
 * @param {{ pathname: string, search?: string, hash?: string }} [location]
 */
export function buildLoginUrl(location = window.location) {
  if (isAuthPagePath(location.pathname)) {
    return LOGIN_PATH
  }

  const next = safeNextPath(`${location.pathname}${location.search ?? ''}${location.hash ?? ''}`)

  return next === null ? LOGIN_PATH : `${LOGIN_PATH}?next=${encodeURIComponent(next)}`
}

// --- test-only ----------------------------------------------------------------------------
// Imported only by test files. Nothing in the application uses them, so the production build
// drops them (checked after every build).

export function inFlightCountForTesting() {
  return inFlight.size
}

export function isSessionEndedForTesting() {
  return ended
}
