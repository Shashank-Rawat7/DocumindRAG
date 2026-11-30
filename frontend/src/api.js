// Centralised API layer. Pages call the named helpers at the bottom and keep their own
// state, messages and rendering; nothing else in the frontend should call fetch directly.
//
// Two kinds of request, and the difference matters for the session:
//  - public (login, register): never touch the session. A 401 from them is an ordinary error (a
//    wrong password stays a wrong password), they are never aborted when the session ends, and
//    they carry no abort signal.
//  - protected (everything else, `auth: true`): send the bearer token, are registered in the
//    session's in-flight registry, and are aborted when the session ends. A 401 may end the
//    session, but only if the token AND the session generation still match the ones the request
//    was sent with (see session.js).

import {
  ApiError,
  CANCELLED_MESSAGE,
  GENERIC_ERROR_MESSAGE,
  NETWORK_ERROR_MESSAGE,
  NOT_LOGGED_IN_MESSAGE,
  SESSION_CHANGED_MESSAGE,
  TIMEOUT_MESSAGE,
  apiErrorFrom,
} from './apiErrors'
import {
  captureSession,
  endSession,
  establishSession,
  getActionGeneration,
  isCurrentSession,
  registerRequest,
  unregisterRequest,
} from './session'

const DEFAULT_API_BASE_URL = 'http://localhost:8000/api/v1'

// Configurable per environment; trailing slashes are removed so paths can start with "/".
export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ?? DEFAULT_API_BASE_URL
).replace(/\/+$/, '')

// Pages and tests import ApiError from here.
export { ApiError }

// How long the page waits for the answer to POST /ask before it stops waiting. It covers the whole
// exchange (the response and its body). Only the ask request has a limit; see askQuestion.
export const ASK_TIMEOUT_MS = 90_000

// `timeoutMs` (protected requests only) is an optional limit on how long this one request is
// waited for. Without it a request has no client-side limit, as before.
// `signal` (protected requests only) is an optional AbortSignal of the caller (a page that is
// being left, say). Aborting it cancels this one request, which then fails as `aborted` exactly
// like a request cancelled because the session ended. Public requests carry no abort signal, so
// they ignore it.
// `responseType: 'blob'` (the document download) returns a SUCCESSFUL body as a Blob, the browser's
// object for raw file bytes, without reading it as text or JSON. A failed response is still read
// and turned into an ApiError like any other, so an error body is never handed out as a file.
async function request(
  path,
  {
    method = 'GET',
    body,
    auth = false,
    headers: extraHeaders,
    timeoutMs,
    signal,
    responseType = 'json',
  } = {},
) {
  // Extra headers (the Idempotency-Key of an ask) go in first, so Authorization and Content-Type,
  // which request() decides itself, can never be overridden by a caller.
  const headers = { ...extraHeaders }
  let capture = null
  let controller = null
  let timer = null
  let timedOut = false
  let onCallerAbort = null

  if (auth) {
    // Token and generation are read together, before anything is awaited.
    capture = captureSession()

    // Never send "Bearer null": without a token the session is over and the user has to log in.
    if (!capture.token) {
      endSession('expired')
      throw new ApiError(NOT_LOGGED_IN_MESSAGE, 401, { kind: 'unauthorized' })
    }

    headers.Authorization = `Bearer ${capture.token}`

    controller = new AbortController()
    registerRequest(controller)

    // The caller's signal and the session both abort the same controller, so every way of being
    // cancelled ends the same way below. (The listener is removed in the `finally`.)
    if (signal) {
      onCallerAbort = () => controller.abort()

      if (!signal.aborted) {
        signal.addEventListener('abort', onCallerAbort, { once: true })
      }
    }
  }

  // From here on the controller (if any) is registered. This `finally` is the only place that
  // removes it, whatever happens: success, HTTP error, network failure, abort or a thrown error.
  try {
    // A caller that is already gone sends nothing at all (the one place that registered
    // controller is cleaned up is the `finally`).
    if (signal?.aborted && controller) {
      throw new ApiError(CANCELLED_MESSAGE, 0, { kind: 'aborted' })
    }

    // The limit starts here, just before the request is sent.
    if (controller && Number.isFinite(timeoutMs) && timeoutMs > 0) {
      timer = setTimeout(() => {
        timer = null

        // Whoever aborts first decides what the request is: if the session got there first the
        // request is already `aborted` and the limit is ignored; otherwise it is a timeout, and a
        // session abort that follows finds the controller already aborted and changes nothing.
        if (!controller.signal.aborted) {
          timedOut = true
          controller.abort()
        }
      }, timeoutMs)
    }

    let payload

    if (body instanceof FormData) {
      // Passed through untouched: the browser must set the multipart Content-Type and boundary.
      payload = body
    } else if (body !== undefined) {
      headers['Content-Type'] = 'application/json'
      payload = JSON.stringify(body)
    }

    const init = { method, headers, body: payload }

    if (controller) {
      init.signal = controller.signal
    }

    let response
    let text = ''
    let blob = null

    try {
      response = await fetch(`${API_BASE_URL}${path}`, init)

      // A body can be read only once, so which way is decided before reading it.
      if (responseType === 'blob' && response.ok) {
        blob = await response.blob()
      } else {
        text = await response.text()
      }
    } catch {
      // fetch rejects only when no usable HTTP response arrived (or its body could not be read),
      // or when this client aborted the request because the session ended.
      if (timedOut) {
        // This request's own limit stopped the wait. The server was not told to stop, so the
        // outcome of the request is unknown.
        throw new ApiError(TIMEOUT_MESSAGE, 0, { kind: 'timeout' })
      }

      if (controller?.signal.aborted) {
        throw new ApiError(CANCELLED_MESSAGE, 0, { kind: 'aborted' })
      }

      throw new ApiError(NETWORK_ERROR_MESSAGE, 0, { kind: 'network' })
    }

    // 204 and other empty bodies have nothing to parse; a body that is not JSON becomes null.
    let data = null

    if (text) {
      try {
        data = JSON.parse(text)
      } catch {
        data = null
      }
    }

    if (!response.ok) {
      // A rejected token on a protected request ends the session, but only if the request still
      // belongs to the current session. Public requests (login, register) never get here, so a
      // wrong password stays an ordinary error.
      if (auth && response.status === 401 && isCurrentSession(capture)) {
        // This request has finished its fetch: leave the registry first so it is not aborted
        // itself, and rejects as "unauthorized" rather than "aborted".
        unregisterRequest(controller)
        endSession('expired')
      }

      throw apiErrorFrom(response.status, data)
    }

    if (blob !== null) {
      return blob
    }

    // A successful response that has a body must be JSON; an empty one (204) returns null.
    if (text && data === null) {
      throw new ApiError(GENERIC_ERROR_MESSAGE, response.status, { kind: 'unknown' })
    }

    return data
  } finally {
    // The only place the limit is cleared, so every way out (answer, HTTP error, network failure,
    // abort, timeout, a thrown error) leaves no timer behind.
    if (timer !== null) {
      clearTimeout(timer)
    }

    if (signal && onCallerAbort) {
      signal.removeEventListener('abort', onCallerAbort)
    }

    if (controller) {
      unregisterRequest(controller)
    }
  }
}

// Counts the login attempts of this page load. A login may only establish a session if no newer
// attempt was submitted after it: the latest submitted attempt wins, whatever order the answers
// arrive in. Separate from the session's action generation, which guards against a logout or a
// session change in another tab.
let latestLoginAttempt = 0

export async function login(email, password) {
  latestLoginAttempt += 1
  const attempt = latestLoginAttempt
  // Captured now, at submit: a logout or a remote session change after this point supersedes it.
  const submittedActionGeneration = getActionGeneration()

  const data = await request('/auth/login', {
    method: 'POST',
    body: { email, password },
  })

  // A newer attempt was submitted while this one was running: this one is out of date, whatever
  // it says. (A failed attempt never gets here; its own error is shown.)
  if (attempt !== latestLoginAttempt) {
    throw new ApiError(CANCELLED_MESSAGE, 0, { kind: 'aborted' })
  }

  const outcome = establishSession(data?.access_token, submittedActionGeneration)

  // A successful response without a valid token is not a login: do not let the page navigate on
  // as if it were.
  if (outcome === 'invalid') {
    throw new ApiError(GENERIC_ERROR_MESSAGE, 200, { kind: 'unknown' })
  }

  // The session changed (a logout, or another tab signed in or out) after this login was
  // submitted. The token is discarded.
  if (outcome === 'superseded') {
    throw new ApiError(SESSION_CHANGED_MESSAGE, 200, { kind: 'session_changed' })
  }

  return data
}

export function register(email, password) {
  return request('/auth/register', {
    method: 'POST',
    body: { email, password },
  })
}

// One page of the user's documents, ordered by id (oldest first), as a bare array. The server's
// own default page is only 10 documents, so a caller that wants them all asks page by page with
// skip and limit (at most 100). Without arguments no query string is sent.
export function listDocuments({ skip, limit } = {}) {
  const query = new URLSearchParams()

  if (skip !== undefined) {
    query.set('skip', String(skip))
  }

  if (limit !== undefined) {
    query.set('limit', String(limit))
  }

  const text = query.toString()
  const suffix = text === '' ? '' : `?${text}`

  return request(`/documents${suffix}`, { auth: true })
}

export function getDocument(documentId) {
  return request(`/documents/${encodeURIComponent(documentId)}`, { auth: true })
}

export function updateDocument(documentId, filename, description) {
  return request(`/documents/${encodeURIComponent(documentId)}`, {
    method: 'PATCH',
    body: { filename, description },
    auth: true,
  })
}

export function deleteDocument(documentId) {
  return request(`/documents/${encodeURIComponent(documentId)}`, {
    method: 'DELETE',
    auth: true,
  })
}

// The stored file of one document, as a Blob. It is fetched here, not through a plain link,
// because the request needs the bearer header. Saving it is the caller's job (downloadFile.js).
export function downloadDocument(documentId) {
  return request(`/documents/${encodeURIComponent(documentId)}/download`, {
    auth: true,
    responseType: 'blob',
  })
}

// Uploads one file as multipart form data. The field names (file, description) are the ones the
// backend expects. No Content-Type is set here or in request(): the browser adds the multipart
// header together with its boundary.
export function uploadDocument(file, description) {
  const form = new FormData()
  form.append('file', file)

  const trimmedDescription = description?.trim()
  if (trimmedDescription) {
    form.append('description', trimmedDescription)
  }

  return request('/documents/upload', {
    method: 'POST',
    body: form,
    auth: true,
  })
}

// ---- Conversations -------------------------------------------------------------------------
// The list endpoints page with skip/limit and answer with a bare array (no total). Callers ask
// for one item more than they show; see conversationData.js.

function pageQuery(skip, limit) {
  return new URLSearchParams({ skip: String(skip), limit: String(limit) }).toString()
}

export function listConversations(skip, limit) {
  return request(`/conversations?${pageQuery(skip, limit)}`, { auth: true })
}

export function getConversation(conversationId) {
  return request(`/conversations/${encodeURIComponent(conversationId)}`, { auth: true })
}

// Permanently deletes one conversation with its messages. Success is an empty 204 (null here).
export function deleteConversation(conversationId) {
  return request(`/conversations/${encodeURIComponent(conversationId)}`, {
    method: 'DELETE',
    auth: true,
  })
}

export function listMessages(conversationId, skip, limit) {
  return request(
    `/conversations/${encodeURIComponent(conversationId)}/messages?${pageQuery(skip, limit)}`,
    { auth: true },
  )
}

// ---- Citations -----------------------------------------------------------------------------
// The verified source text of one citation of an assistant message. The URL takes the citation's
// ORDINAL (its place in the message's citation list), never its marker (the n of "[n]" in the
// text): the two differ, and sending the marker would fetch another citation. One request per
// call: nothing is retried, cached or fetched ahead. `options.signal` cancels it (see request).
export function getCitationSpan(conversationId, messageId, ordinal, { signal } = {}) {
  return request(
    `/conversations/${encodeURIComponent(conversationId)}/messages/${encodeURIComponent(
      messageId,
    )}/citations/${encodeURIComponent(ordinal)}/span`,
    { auth: true, signal },
  )
}

// ---- Document indexing status ----------------------------------------------------------------
// Whether a document has been indexed (separate from text extraction, which the document itself
// reports). One read-only request per call: nothing is retried, cached, polled or fetched ahead.
// `options.signal` cancels it (see request). What the answer means is documentReadiness.js's job.
export function getIndexingStatus(documentId, { signal } = {}) {
  return request(`/documents/${encodeURIComponent(documentId)}/indexing`, { auth: true, signal })
}

// POST /documents/{id}/indexing: asks the server to (re)index one document. It changes server state,
// so it is only ever called from an explicit click. No body. One request per call: nothing is
// retried, timed out, cached or followed by an implicit GET. `options.signal` cancels the WAITING
// for the answer (see request); it cannot cancel what the server has already done with the request.
// The answer ({ outcome, indexing }, status 200 or 202) comes back unchanged: indexingRequest.js
// checks it. request() returns the parsed body only, so the HTTP status is not visible here.
export function requestDocumentIndexing(documentId, { signal } = {}) {
  return request(`/documents/${encodeURIComponent(documentId)}/indexing`, {
    method: 'POST',
    auth: true,
    signal,
  })
}

// ---- Asking a question ---------------------------------------------------------------------
// POST /ask answers synchronously with the complete result (no streaming), and needs an
// Idempotency-Key header. `conversationId` is the conversation to continue, or null to start a new
// one (it is created only together with a stored answer). The key identifies this one request:
// sending the same key with the same payload again never runs it twice; see AskForm.jsx for when
// a key is kept and when a new one is made.

export function askQuestion(question, conversationId, idempotencyKey) {
  return request('/ask', {
    method: 'POST',
    body: { question, conversation_id: conversationId },
    auth: true,
    headers: { 'Idempotency-Key': idempotencyKey },
    timeoutMs: ASK_TIMEOUT_MS,
  })
}
