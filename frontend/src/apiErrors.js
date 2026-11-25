// The error model of the API layer. Everything here is pure: no fetch, no storage, no DOM. That
// keeps it importable by any future transport (for example the chat transport in F1.5) without
// pulling in request() or the session.

// The user-facing texts. They are exported because tests and later UI code refer to them.
export const NETWORK_ERROR_MESSAGE = 'Unable to connect to the server.'
export const GENERIC_ERROR_MESSAGE = 'Something went wrong.'
export const NOT_LOGGED_IN_MESSAGE = 'Please log in to continue.'
export const TOO_MANY_REQUESTS_MESSAGE = 'Too many requests. Please wait a minute and try again.'
export const CANCELLED_MESSAGE = 'Request cancelled.'
export const SESSION_CHANGED_MESSAGE = 'Your session changed in another tab. Please log in again.'

// Shown when this page stopped waiting for an answer (see the `timeout` kind). It must not say or
// suggest that the server stopped: it did not, and the question may well be answered and saved.
export const TIMEOUT_MESSAGE =
  'This page stopped waiting for the answer, but the server may still be processing your ' +
  'question and may save it. Submit again to send the same request.'

// The two 409 texts that POST /ask can return. The backend sends no machine-readable code in v1
// (that is deferred to v1.1), so the text itself is the only way to tell them apart. They are
// compared exactly (after trimming); any other 409 is a plain "conflict".
export const KEY_REUSED_DETAIL = 'This Idempotency-Key was already used with a different request'
export const IN_PROGRESS_DETAIL = 'A request with this Idempotency-Key is still in progress'

// The fixed `detail` codes of GET .../citations/{ordinal}/span (the citation span endpoint).
// Unlike the ask texts above they are meant as codes, and are compared exactly (after trimming).
// The 404 and 429 of that endpoint need none: they are the ordinary 404 and 429 kinds.
export const SOURCE_UNAVAILABLE_DETAIL = 'source_unavailable' // 409
export const SOURCE_CHANGED_DETAIL = 'source_changed' // 409
export const DOCUMENT_UNAVAILABLE_DETAIL = 'document_unavailable' // 410
export const CITATION_INTEGRITY_DETAIL = 'citation_integrity_error' // 500

/**
 * What kind of failure an ApiError is. A kind classifies the response only; it never says whether
 * the session ended (that is decided by session.js for protected requests).
 *
 * - network: no usable HTTP response arrived (status 0)
 * - aborted: this client cancelled the request (status 0); the UI must not show it as an error.
 *   Also used for a login attempt that a newer attempt replaced
 * - timeout: this client stopped waiting for a response after the request's own time limit
 *   (status 0). Unlike `aborted` it is a failure the user is told about. It says nothing about the
 *   server: the request may have been received and may still finish, so the outcome is unknown.
 *   Only api.js creates it, never classifyError (no HTTP response is involved)
 * - session_changed: a login response was discarded because the session changed after the login
 *   was submitted (a logout here, or another tab signing in or out); status 200, nothing was stored
 * - unauthorized: HTTP 401
 * - rate_limited: HTTP 429 from the per-IP limiter. Nothing was registered; the same
 *   Idempotency-Key may be reused later
 * - quota_exceeded: HTTP 429 with a `detail`: the stored daily-quota failure (POST /ask)
 * - idempotency_key_reused / request_in_progress: the two exact 409 texts of POST /ask
 * - source_unavailable / source_changed: the two 409 codes of the citation span endpoint (the
 *   source text is missing / no longer matches the stored citation)
 * - document_unavailable: HTTP 410 with that code (the cited document is gone)
 * - citation_integrity_error: HTTP 500 with that code (the stored citation did not verify). Any
 *   other 500 stays `server_error`
 * - conflict: any other 409
 * - not_found: HTTP 404
 * - validation: HTTP 422
 * - server_error: HTTP 5xx (finer 500/502/503/504 handling arrives with the retry policy, F1.6)
 * - unknown: anything else
 * @typedef {'network' | 'aborted' | 'timeout' | 'unauthorized' | 'rate_limited' | 'quota_exceeded' |
 *   'idempotency_key_reused' | 'request_in_progress' | 'source_unavailable' | 'source_changed' |
 *   'document_unavailable' | 'citation_integrity_error' | 'conflict' | 'not_found' | 'validation' |
 *   'server_error' | 'session_changed' | 'unknown'} ApiErrorKind
 */

// An error whose message is safe to show to the user. status is the HTTP status, or 0 when the
// server could not be reached, its response could not be read, or the request was cancelled.
// detail is the server's own `detail` text when it sent a non-blank string, otherwise null.
export class ApiError extends Error {
  /**
   * @param {string} message
   * @param {number} status
   * @param {{ kind?: ApiErrorKind, detail?: string | null }} [options]
   */
  constructor(message, status, { kind = 'unknown', detail = null } = {}) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.kind = kind
    this.detail = detail
  }
}

/**
 * True for an error that means "this client cancelled the request" (the session ended, or a login
 * attempt was replaced). Callers ignore these silently: the user did not meet a failure.
 * @param {unknown} error
 */
export function isAbortError(error) {
  return error instanceof ApiError && error.kind === 'aborted'
}

// The text the server sent in `detail`, or null when there is none worth showing.
function detailTextFrom(data) {
  const detail = data?.detail
  return typeof detail === 'string' && detail.trim() !== '' ? detail : null
}

// The same rules the pages used before: a string detail is shown as is, a non-empty array shows
// the first item's msg, and anything else (including an empty array or a non-JSON body) is generic.
function messageFrom(data) {
  const detail = data?.detail

  if (typeof detail === 'string' && detail.trim() !== '') {
    return detail
  }

  if (Array.isArray(detail) && typeof detail[0]?.msg === 'string' && detail[0].msg !== '') {
    return detail[0].msg
  }

  return GENERIC_ERROR_MESSAGE
}

/**
 * Classifies a failed HTTP response. `data` is the parsed JSON body, or null.
 * @param {number} status
 * @param {unknown} data
 * @returns {{ kind: ApiErrorKind, message: string, detail: string | null }}
 */
export function classifyError(status, data) {
  const detail = detailTextFrom(data)

  if (status === 429) {
    // Two different 429s. The daily quota failure has a `detail` ({"detail": "The daily usage
    // limit has been reached"}). The per-IP limiter's body is {"error": "Rate limit exceeded: ..."}
    // and has none. A body of unknown shape is treated as the rate limit: retrying the same key
    // after a misjudged quota failure just replays that failure.
    if (detail !== null) {
      return { kind: 'quota_exceeded', message: detail, detail }
    }

    return { kind: 'rate_limited', message: TOO_MANY_REQUESTS_MESSAGE, detail: null }
  }

  const message = messageFrom(data)

  if (status === 409) {
    const text = detail === null ? '' : detail.trim()

    if (text === KEY_REUSED_DETAIL) {
      return { kind: 'idempotency_key_reused', message, detail }
    }

    if (text === IN_PROGRESS_DETAIL) {
      return { kind: 'request_in_progress', message, detail }
    }

    // The two citation span codes. Their message is the generic one: a code is not text for a
    // person (the span helper in conversationData.js words them), and `detail` keeps the code.
    if (text === SOURCE_UNAVAILABLE_DETAIL) {
      return { kind: 'source_unavailable', message: GENERIC_ERROR_MESSAGE, detail }
    }

    if (text === SOURCE_CHANGED_DETAIL) {
      return { kind: 'source_changed', message: GENERIC_ERROR_MESSAGE, detail }
    }

    return { kind: 'conflict', message, detail }
  }

  // Only the span code makes a 410 a known kind; a 410 with any other text is still `unknown`.
  if (status === 410 && detail !== null && detail.trim() === DOCUMENT_UNAVAILABLE_DETAIL) {
    return { kind: 'document_unavailable', message: GENERIC_ERROR_MESSAGE, detail }
  }

  if (status === 401) {
    return { kind: 'unauthorized', message, detail }
  }

  if (status === 404) {
    return { kind: 'not_found', message, detail }
  }

  if (status === 422) {
    return { kind: 'validation', message, detail }
  }

  // Exactly HTTP 500 with the span code; any other 500 (and every other 5xx) is a plain server
  // error, so the ask failure rules, which depend on `server_error`, see nothing different.
  if (status === 500 && detail !== null && detail.trim() === CITATION_INTEGRITY_DETAIL) {
    return { kind: 'citation_integrity_error', message: GENERIC_ERROR_MESSAGE, detail }
  }

  if (status >= 500) {
    return { kind: 'server_error', message, detail }
  }

  return { kind: 'unknown', message, detail }
}

/**
 * Builds the ApiError for a failed HTTP response.
 * @param {number} status
 * @param {unknown} data
 */
export function apiErrorFrom(status, data) {
  const { kind, message, detail } = classifyError(status, data)

  return new ApiError(message, status, { kind, detail })
}
