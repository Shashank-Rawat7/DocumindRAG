/* global Buffer */
// Safety rails of the browser smoke run (F1.9.3b): pacing, a run-level halt, diagnostics without
// secrets, and the account identity check.
//
// PACING. The backend limits register, login, upload and the manual indexing POST to 5 per minute
// per IP and route. pace() waits until MIN_GAP_MS have passed since the last observed call to the
// same route, so a route is called at most about every 13.5 seconds. The first call of a run is
// never delayed; leave at least two minutes between two runs.
//
// HALT. Once a 429 (any API route), a 5xx or a network failure (limited routes), or two calls to
// one limited route closer than 13 seconds are seen, the whole run is halted for good: the state
// lives in this module, so it survives from test to test. assertNotHalted() throws while halted.
// Nothing is ever retried.
//
// DIAGNOSTICS. Only "METHOD path status" lines are kept: no query string, header or body, so no
// password or token can end up in them.

import { API_BASE } from './run.js'

export const MIN_GAP_MS = 13_500
const OBSERVED_MIN_GAP_MS = 13_000
const MAX_LOG_LINES = 200

const API_URL = new URL(API_BASE)

const LIMITED_ROUTES = [
  { name: 'register', method: 'POST', matches: (path) => path === '/auth/register' },
  { name: 'login', method: 'POST', matches: (path) => path === '/auth/login' },
  { name: 'upload', method: 'POST', matches: (path) => path === '/documents/upload' },
  { name: 'indexing', method: 'POST', matches: (path) => /^\/documents\/\d+\/indexing$/.test(path) },
]
const ROUTE_NAMES = LIMITED_ROUTES.map((route) => route.name)

const state = {
  halted: null,
  lastStart: new Map(),
  log: [],
}

function halt(reason) {
  if (state.halted === null) {
    state.halted = reason
  }
}

function addLog(line) {
  state.log.push(line)
  if (state.log.length > MAX_LOG_LINES) {
    state.log.shift()
  }
}

// { path, route } for a request to the API, or null for anything else. `route` is the name of the
// limited route, or null for an unlimited one.
function classify(method, urlString) {
  let url
  try {
    url = new URL(urlString)
  } catch {
    return null
  }

  if (url.origin !== API_URL.origin || !url.pathname.startsWith(API_URL.pathname)) {
    return null
  }

  const path = url.pathname.slice(API_URL.pathname.length)
  const limited = LIMITED_ROUTES.find((route) => route.method === method && route.matches(path))

  return { path, route: limited ? limited.name : null }
}

function checkStatus(hit, method, status) {
  addLog(`${method} ${hit.path} ${status}`)

  if (status === 429) {
    halt(`HTTP 429 from ${method} ${hit.path}`)
  } else if (status >= 500 && hit.route !== null) {
    halt(`HTTP ${status} from ${method} ${hit.path}`)
  }
}

/**
 * Watches every request the context makes. Call once, right after the context is created.
 *
 * @param {import('@playwright/test').BrowserContext} context
 */
export function attachGuard(context) {
  context.on('request', (request) => {
    const hit = classify(request.method(), request.url())
    if (hit === null || hit.route === null) {
      return
    }

    const now = Date.now()
    const previous = state.lastStart.get(hit.route)
    if (previous !== undefined && now - previous < OBSERVED_MIN_GAP_MS) {
      halt(`two calls to the ${hit.route} route were ${now - previous} ms apart`)
    }
    state.lastStart.set(hit.route, now)
  })

  context.on('response', (response) => {
    const request = response.request()
    const hit = classify(request.method(), request.url())
    if (hit !== null) {
      checkStatus(hit, request.method(), response.status())
    }
  })

  context.on('requestfailed', (request) => {
    const hit = classify(request.method(), request.url())
    if (hit === null) {
      return
    }

    addLog(`${request.method()} ${hit.path} failed`)
    if (hit.route !== null) {
      halt(`${request.method()} ${hit.path} failed before an answer arrived`)
    }
  })
}

/**
 * Records an answer received through the API request context (which the context listeners do not
 * see), with the same rules as a browser request.
 */
export function noteApiResponse(method, path, status) {
  const limited = LIMITED_ROUTES.find((route) => route.method === method && route.matches(path))
  checkStatus({ path, route: limited ? limited.name : null }, method, status)
}

/**
 * Waits until MIN_GAP_MS have passed since the last observed call to this limited route. Call it
 * right before the click that sends the request.
 *
 * @param {'register' | 'login' | 'upload' | 'indexing'} routeName
 */
export async function pace(routeName) {
  if (!ROUTE_NAMES.includes(routeName)) {
    throw new Error('pace() was given an unknown route name.')
  }

  const previous = state.lastStart.get(routeName)
  if (previous === undefined) {
    return
  }

  const waitMs = previous + MIN_GAP_MS - Date.now()
  if (waitMs > 0) {
    await new Promise((resolve) => setTimeout(resolve, waitMs))
  }
}

export function formatLog() {
  return state.log.length === 0 ? '(no API requests seen)' : state.log.join('\n')
}

/** Throws while the run is halted. */
export function assertNotHalted() {
  if (state.halted !== null) {
    throw new Error(
      `The smoke run is halted (${state.halted}). Nothing further may run. ` +
        `Recent API requests:\n${formatLog()}`,
    )
  }
}

/**
 * Attaches the secret-free request log and a screenshot to a failed test.
 *
 * @param {import('@playwright/test').TestInfo} testInfo
 * @param {import('@playwright/test').Page} page
 */
export async function attachDiagnostics(testInfo, page) {
  await testInfo.attach('api-requests.txt', { body: formatLog(), contentType: 'text/plain' })

  try {
    await testInfo.attach('screenshot.png', { body: await page.screenshot(), contentType: 'image/png' })
  } catch {
    // The page may already be closed; the request log above is enough then.
  }
}

/**
 * The "sub" claim of a JWT, read WITHOUT verifying the signature (no secret is available here).
 * Only used to check which account a stored token belongs to.
 */
export function tokenSubject(token) {
  if (typeof token !== 'string') {
    throw new Error('No access token is stored.')
  }

  const parts = token.split('.')
  if (parts.length !== 3) {
    throw new Error('The stored access token is not a JWT.')
  }

  let payload
  try {
    payload = JSON.parse(Buffer.from(parts[1], 'base64url').toString('utf8'))
  } catch {
    throw new Error('The stored access token has an unreadable payload.')
  }

  if (payload === null || typeof payload !== 'object' || typeof payload.sub !== 'string') {
    throw new Error('The stored access token has no subject.')
  }

  return payload.sub
}

/** Throws unless the token belongs to exactly this account. Neither value is put in the message. */
export function assertTokenIsFor(token, expectedEmail) {
  if (tokenSubject(token) !== expectedEmail) {
    throw new Error('The stored access token does not belong to the expected smoke account.')
  }
}

/**
 * Types a secret into a field. Playwright's own error text for a failed fill can contain the typed
 * value, so a failure is replaced by a message that does not.
 */
export async function fillSecret(locator, value, what) {
  try {
    await locator.fill(value)
  } catch {
    throw new Error(`Could not fill the ${what} field.`)
  }
}
