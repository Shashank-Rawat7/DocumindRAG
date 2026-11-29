import { NETWORK_ERROR_MESSAGE } from './apiErrors'

// Pure helpers for the conversation pages: reading the id from the URL, showing timestamps, the
// state of a paged list, and the rules of asking a question (validation, the idempotency key,
// and what to do with an answer). Nothing here touches the network, the session, storage, the DOM
// or React, so it can be tested on its own and used by every page. (The one outside thing is
// newIdempotencyKey, which reads the browser's random number source.)

export const CONVERSATION_PAGE_SIZE = 20
// Messages are asked for 100 at a time (the backend's largest page): 99 are shown and the 100th is
// the lookahead that says whether more exist (see the paged state below).
export const MESSAGE_PAGE_SIZE = 99
// How many such requests opening or reloading a conversation may make (so at most 990 messages
// are loaded that way). Anything beyond is reached with "Load more messages".
export const MESSAGE_HISTORY_MAX_REQUESTS = 10

// The largest id the backend's integer primary key can hold. A bigger one cannot exist there.
const MAX_CONVERSATION_ID = 2_147_483_647

/**
 * Reads a conversation id from a URL parameter. Returns the id as a number, or null when the text
 * is not a plain positive integer the backend could hold (so no request is made for it: the
 * backend answers a non-numeric id with a 422, which is never worth provoking).
 * Only ASCII digits, no sign, no spaces, no leading zero, no exponent, no decimals.
 * @param {unknown} raw
 * @returns {number | null}
 */
export function parseConversationId(raw) {
  if (typeof raw !== 'string' || !/^[1-9]\d{0,9}$/.test(raw)) {
    return null
  }

  const id = Number(raw)

  return id <= MAX_CONVERSATION_ID ? id : null
}

// An ISO-8601 date and time that ends in an explicit offset: "Z", "+05:30" or "-0800".
const OFFSET_AWARE_TIMESTAMP =
  /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})$/

/**
 * Text for a timestamp from the API. The backend stores timestamptz columns and sends an offset
 * with every value, so such a value is shown in the reader's locale and time zone. A value
 * without an offset is NOT guessed at (it could be UTC or local time): it is shown exactly as
 * received, and so is a value that looks right but is not a real date. Anything that is not a
 * string gives an empty text.
 * @param {unknown} value
 * @returns {string}
 */
export function formatTimestamp(value) {
  if (typeof value !== 'string') {
    return ''
  }

  if (!OFFSET_AWARE_TIMESTAMP.test(value)) {
    return value
  }

  const date = new Date(value)

  return Number.isNaN(date.getTime()) ? value : date.toLocaleString()
}

// ---------------------------------------------------------------------------------------------
// The state of a paged list (the conversation list, or the messages of one conversation).
//
// The API pages with skip/limit and sends a bare array: no total, no "has more", no cursor. So
// a page asks for one item more than it shows (`pageSize + 1`). If that extra item (the
// lookahead) arrives, there is a next page; it is not shown, and the next page starts at the
// item after the last SHOWN one, so the lookahead is fetched again as the first item of the next
// page and is never lost. The next offset therefore moves by the number of items shown (the page
// size), never by the number requested and never by the number left after removing duplicates.
//
// Known limitation of offset paging: the conversation list is ordered by `updated_at`, which
// changes when an answer is stored (also from another tab). Items can then move between pages
// while the user pages, so one can appear twice (the repeat is dropped by id) or be skipped (it
// shows up after "Reload", which starts again at offset 0). Messages are append-only and ordered
// by `seq`, so their pages are stable.
//
// Every action carries the generation it was started in. A reload starts a new generation, and
// an answer from an older one is ignored, so a late response can never overwrite newer state.
// ---------------------------------------------------------------------------------------------

/**
 * `refreshing` and `refreshError` exist only once a page has been refreshed (see 'refresh').
 *
 * @typedef {{ id: number }} PagedItem  (the whole object is kept as received, never reduced)
 * @typedef {{
 *   status: 'loading' | 'ready' | 'error' | 'not_found',
 *   items: PagedItem[],
 *   nextOffset: number,
 *   hasMore: boolean,
 *   error: string,
 *   loadingMore: boolean,
 *   moreError: string,
 *   generation: number,
 *   meta: unknown,
 * }} PagedState
 */

/**
 * The state before the first page has arrived.
 * @param {number} [generation]
 * @returns {PagedState}
 */
export function createPagedState(generation = 0) {
  return {
    status: 'loading',
    items: [],
    nextOffset: 0,
    hasMore: false,
    error: '',
    loadingMore: false,
    moreError: '',
    generation,
    // Anything the page loads together with its first page (the conversation itself).
    meta: null,
  }
}

// The shown part of one received page, and whether a lookahead item came with it.
function splitPage(received, pageSize) {
  return {
    shown: received.slice(0, pageSize),
    hasMore: received.length > pageSize,
  }
}

/**
 * Loads a conversation's messages from the oldest on, one request after another, until the end of
 * the conversation or MESSAGE_HISTORY_MAX_REQUESTS requests. The server's order is kept and the
 * message objects (citations included) are kept as received; an id seen twice is kept once. The
 * request itself is passed in, so nothing here touches the network.
 *
 * A failed request rejects the whole load: part of a history is never returned as if it were all
 * of it. `isCurrent` is asked before every request, and once it says no the load stops.
 * @param {(skip: number, limit: number) => Promise<PagedItem[]>} fetchPage
 * @param {() => boolean} [isCurrent]
 * @returns {Promise<{ items: PagedItem[], nextOffset: number, hasMore: boolean } | null>}
 *   null when the load became obsolete before it finished
 */
export async function loadMessageHistory(fetchPage, isCurrent = () => true) {
  const items = []
  const seen = new Set()
  let nextOffset = 0
  let hasMore = true

  for (let request = 0; hasMore && request < MESSAGE_HISTORY_MAX_REQUESTS; request += 1) {
    if (!isCurrent()) {
      return null
    }

    const received = await fetchPage(nextOffset, MESSAGE_PAGE_SIZE + 1)
    const page = splitPage(received, MESSAGE_PAGE_SIZE)

    for (const item of page.shown) {
      if (!seen.has(item.id)) {
        seen.add(item.id)
        items.push(item)
      }
    }

    // As for "load more": moves by the items shown, not by the items kept.
    nextOffset += page.shown.length
    hasMore = page.hasMore
  }

  // It may have become obsolete while the last page was on its way.
  if (!isCurrent()) {
    return null
  }

  return { items, nextOffset, hasMore }
}

/**
 * @param {PagedState} state
 * @param {{ type: string, generation: number, [key: string]: any }} action
 * @returns {PagedState}
 */
export function pagedReducer(state, action) {
  // A reload is the one action that starts a generation instead of belonging to one.
  if (action.type === 'reload') {
    return createPagedState(action.generation)
  }

  // A reload that keeps what is on screen until the new history has arrived. It starts a
  // generation too. With nothing on screen to keep, it is an ordinary reload.
  if (action.type === 'refresh') {
    if (state.status !== 'ready') {
      return createPagedState(action.generation)
    }

    return {
      ...state,
      generation: action.generation,
      refreshing: true,
      refreshError: '',
      // A "load more" of the older generation will be ignored.
      loadingMore: false,
      moreError: '',
    }
  }

  if (action.generation !== state.generation) {
    return state
  }

  switch (action.type) {
    case 'first_page_loaded': {
      const { shown, hasMore } = splitPage(action.received, action.pageSize)

      return {
        ...state,
        status: 'ready',
        items: shown,
        nextOffset: shown.length,
        hasMore,
        error: '',
        meta: action.meta ?? null,
      }
    }

    case 'history_loaded':
      // The first view of a conversation, already assembled from one or more requests (see
      // loadMessageHistory).
      return {
        ...state,
        status: 'ready',
        items: action.items,
        nextOffset: action.nextOffset,
        hasMore: action.hasMore,
        error: '',
        meta: action.meta ?? null,
        refreshing: false,
        refreshError: '',
      }

    case 'refresh_aborted':
      // Cancelled on purpose (the session ended): not a failure, so no message.
      return state.refreshing ? { ...state, refreshing: false } : state

    case 'more_requested':
      // Only one "load more" at a time, and only on a page that has one.
      if (state.status !== 'ready' || !state.hasMore || state.loadingMore || state.refreshing) {
        return state
      }

      return { ...state, loadingMore: true, moreError: '' }

    case 'more_loaded': {
      const { shown, hasMore } = splitPage(action.received, action.pageSize)
      const seen = new Set(state.items.map((item) => item.id))
      const added = []

      // Only an id that is already on screen is dropped. The lookahead of the previous page is
      // not on screen, so it is kept when it comes back as the first item of this one.
      for (const item of shown) {
        if (!seen.has(item.id)) {
          seen.add(item.id)
          added.push(item)
        }
      }

      return {
        ...state,
        items: [...state.items, ...added],
        // Moves by the items shown, so duplicates removed above do not shift the next page.
        nextOffset: action.offset + shown.length,
        hasMore,
        loadingMore: false,
        moreError: '',
      }
    }

    case 'more_aborted':
      // Cancelled on purpose (the session ended): not a failure, so no message.
      return { ...state, loadingMore: false }

    case 'answer_appended': {
      // A new question and its answer, already stored by the server, added at the end. Only a
      // page that is showing the end of the conversation gets this (see reconcileAnswered).
      if (state.status !== 'ready') {
        return state
      }

      const seen = new Set(state.items.map((item) => item.id))
      const added = action.messages.filter((message) => !seen.has(message.id))

      if (added.length === 0) {
        return state
      }

      const items = [...state.items, ...added]

      return { ...state, items, nextOffset: items.length }
    }

    case 'not_found':
      // The server says the conversation is gone (for example while a question was being asked).
      return { ...state, status: 'not_found', loadingMore: false }

    case 'failed':
      if (state.refreshing) {
        // The conversation is gone: the page no longer has anything to show. Any other failure
        // leaves the messages on screen and only reports that they could not be reloaded.
        return action.notFound
          ? { ...state, status: 'not_found', refreshing: false }
          : { ...state, refreshing: false, refreshError: action.message }
      }

      if (state.status === 'loading') {
        return action.notFound
          ? { ...state, status: 'not_found' }
          : { ...state, status: 'error', error: action.message }
      }

      if (state.loadingMore) {
        // The conversation is gone: the page no longer has anything to show.
        if (action.notFound) {
          return { ...state, status: 'not_found', loadingMore: false }
        }

        // The pages already loaded stay; only the failed "load more" is reported.
        return { ...state, loadingMore: false, moreError: action.message }
      }

      return state

    default:
      return state
  }
}

// ---------------------------------------------------------------------------------------------
// Asking a question (POST /ask).
// ---------------------------------------------------------------------------------------------

// The backend refuses a longer question (counted in Unicode code points, after trimming).
export const MAX_QUESTION_LENGTH = 2000

/** The question as it is sent: without the whitespace around it. */
export function normalizeQuestion(text) {
  return typeof text === 'string' ? text.trim() : ''
}

/** How long the backend will think the question is: its length in Unicode code points. */
export function questionLength(text) {
  return Array.from(normalizeQuestion(text)).length
}

/**
 * What is wrong with a question that must not be sent: 'empty' (nothing but whitespace),
 * 'too_long', or null when it can be sent. Anything else the server decides (it answers 422).
 * @param {unknown} text
 * @returns {'empty' | 'too_long' | null}
 */
export function questionProblem(text) {
  const length = questionLength(text)

  if (length === 0) {
    return 'empty'
  }

  return length > MAX_QUESTION_LENGTH ? 'too_long' : null
}

// A fresh Idempotency-Key, or null when this browser has no random number source (then no
// request can be made safely). A UUID, or 32 random hex digits. Both fit the backend's pattern.
export function newIdempotencyKey() {
  try {
    const source = globalThis.crypto

    if (typeof source?.randomUUID === 'function') {
      return source.randomUUID()
    }

    if (typeof source?.getRandomValues === 'function') {
      const bytes = source.getRandomValues(new Uint8Array(16))

      return Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('')
    }
  } catch {
    // Treated like "no random source".
  }

  return null
}

/**
 * @typedef {{ key: string, question: string, conversationId: number | null }} KeyBinding
 *   The idempotency key of the request a page last sent, and the exact payload it belongs to. A
 *   page holds at most one of these (the newest request that has no final answer yet).
 */

/** Two payloads are the same when the question and the conversation are the same. */
export function samePayload(a, b) {
  return a.question === b.question && a.conversationId === b.conversationId
}

/**
 * Which key a submit uses. The held key is reused only when the payload is exactly the one it is
 * bound to; any other payload gets a NEW key, and the old binding is not kept (the page tracks
 * one request only). So asking A, then B, then A again sends the last A under a third key.
 * Returns null when no key can be made.
 * @param {KeyBinding | null} binding
 * @param {{ question: string, conversationId: number | null }} payload
 * @param {() => string | null} [makeKey]
 * @returns {{ key: string, binding: KeyBinding, reused: boolean } | null}
 */
export function keyForSubmit(binding, payload, makeKey = newIdempotencyKey) {
  if (binding !== null && samePayload(binding, payload)) {
    return { key: binding.key, binding, reused: true }
  }

  const key = makeKey()

  if (typeof key !== 'string' || key === '') {
    return null
  }

  return {
    key,
    binding: { key, question: payload.question, conversationId: payload.conversationId },
    reused: false,
  }
}

// The fixed texts the backend sends in `detail` (app/api/chat_errors.py). The backend has no
// machine-readable codes in v1, so the text is the only way to tell outcomes apart. A text that
// is not listed here is NOT assumed to be final: it is treated as unresolved.
export const CHAT_UNAVAILABLE_DETAIL = 'Chat is currently unavailable'

// Failures the backend stores and replays: asking again under the same key only repeats them. The
// third column names the failure for the messages (see storedFailureMessage).
const STORED_FAILURES = [
  [429, 'The daily usage limit has been reached', 'quota'],
  [502, 'The answer service could not provide an answer', 'provider'],
  [503, 'The answer service is busy; try again later', 'busy'],
  [504, 'The answer service timed out', 'timeout'],
]

/**
 * Which stored failure an error is (exact status and text), or null when it is none: 'quota',
 * 'provider' (502), 'busy' (503) or 'timeout' (504, the backend's own, not this page's).
 * @param {{ status?: unknown, detail?: unknown } | null | undefined} error
 * @returns {'quota' | 'provider' | 'busy' | 'timeout' | null}
 */
export function storedFailureKind(error) {
  const detail = typeof error?.detail === 'string' ? error.detail.trim() : ''
  const match = STORED_FAILURES.find(([status, text]) => error?.status === status && detail === text)

  return match === undefined ? null : match[2]
}

/**
 * True for a failure the backend has stored and will replay for the same key (exact status and
 * text). A look-alike with another text (for example a 502 from a proxy) is not one.
 * @param {{ status?: unknown, detail?: unknown } | null | undefined} error
 */
export function isStoredFailure(error) {
  return storedFailureKind(error) !== null
}

/**
 * True for a server error (HTTP 5xx) after which the request may or may not exist: every 5xx
 * except a known stored failure and the "Chat is currently unavailable" refusal (sent before
 * anything is registered). This includes every generic 500: the backend sends the same
 * `Internal server error` for a stored failure and for a request that is still unresolved, so
 * the page cannot tell which one it got.
 * @param {{ kind?: unknown, status?: unknown, detail?: unknown } | null | undefined} error
 */
export function isUnresolvedServerError(error) {
  if (error?.kind !== 'server_error') {
    return false
  }

  const detail = typeof error.detail === 'string' ? error.detail.trim() : ''

  return !isStoredFailure(error) && !(error.status === 503 && detail === CHAT_UNAVAILABLE_DETAIL)
}

/**
 * What a failed ask is, for the page: whether to tell the user, what kind of outcome it was, and
 * whether the idempotency key stays. One decision table, used by keepsKeyAfter and describeFailure.
 *
 *  outcome          meaning                                                            key
 *  cancelled        this page stopped it because the session ended (silent)            kept
 *  session          HTTP 401: the session layer handles it (silent in the form)        kept
 *  unresolved       the request may or may not exist: no response, this page's own     kept
 *                   timeout, 409 in progress, any other 409, a generic 500, an unknown
 *                   5xx, a 503 "Chat is currently unavailable", a 429 or other status
 *                   with a text this page does not know, anything that is not an ApiError
 *  rate_limited     the per-address limit (HTTP 429, nothing registered)               kept
 *  stored_failure   a failure the backend stored (exact status and text): asking      dropped
 *                   again under the same key would only replay it
 *  key_conflict     409: the key was already used with a different question           dropped
 *  invalid_input    HTTP 422: the question itself must change                          dropped
 *  not_found        HTTP 404: the conversation is gone or not the user's              dropped
 *
 * HTTP status alone is never enough for the 429, 502, 503 and 504 cases: a stored failure is
 * recognised only by its exact status AND text; a look-alike is unresolved. A count of failures
 * never changes any of this.
 * @param {{ kind?: unknown, status?: unknown, detail?: unknown } | null | undefined} error
 * @returns {{ outcome: 'cancelled' | 'session' | 'unresolved' | 'rate_limited' |
 *   'stored_failure' | 'key_conflict' | 'invalid_input' | 'not_found', keepsKey: boolean,
 *   stored: 'quota' | 'provider' | 'busy' | 'timeout' | null }}
 */
export function classifyFailure(error) {
  switch (error?.kind) {
    case 'aborted':
      return { outcome: 'cancelled', keepsKey: true, stored: null }

    case 'unauthorized':
      return { outcome: 'session', keepsKey: true, stored: null }

    case 'idempotency_key_reused':
      return { outcome: 'key_conflict', keepsKey: false, stored: null }

    case 'validation':
      return { outcome: 'invalid_input', keepsKey: false, stored: null }

    case 'not_found':
      return { outcome: 'not_found', keepsKey: false, stored: null }

    case 'rate_limited':
      return { outcome: 'rate_limited', keepsKey: true, stored: null }

    case 'quota_exceeded':
    case 'server_error': {
      const stored = storedFailureKind(error)

      return stored === null
        ? { outcome: 'unresolved', keepsKey: true, stored: null }
        : { outcome: 'stored_failure', keepsKey: false, stored }
    }

    default:
      // network, timeout, request_in_progress, conflict, session_changed, unknown, and anything
      // that is not an ApiError at all: nothing is known, so the key stays.
      return { outcome: 'unresolved', keepsKey: true, stored: null }
  }
}

/**
 * Whether the page keeps its idempotency key after a failed ask. The key is dropped only when the
 * outcome is final for that payload (see classifyFailure): in every other case the request may
 * exist, or nothing is known about it, and the same key stays so that a repeat of the same
 * question can never run a second time.
 * @param {{ kind?: unknown, status?: unknown, detail?: unknown } | null | undefined} error
 * @returns {boolean} true to keep the key
 */
export function keepsKeyAfter(error) {
  return classifyFailure(error).keepsKey
}

const isPositiveInteger = (value) => Number.isInteger(value) && value > 0

// The texts the ask form shows (kept here, with the rules that choose them, so they can be tested
// without rendering anything).
export const RESTORED_NOTICE = 'Your unsent question was restored.'
// Shown when a draft that holds a request identifier is restored (a refresh, or the user came
// back). It does not say whether the earlier request was sent: that is not known.
export const RESTORED_WITH_KEY_NOTICE =
  'Your previous question and request identifier were restored. Submit again to retry the same ' +
  'request safely.'
// Shown, and nothing is sent, when the request identifier cannot be saved before sending.
export const PERSIST_FAILED_MESSAGE =
  "Your question hasn't been sent because this tab couldn't save the request identifier. " +
  'Check that session storage is available, then try again.'
export const NO_ANSWER_FALLBACK = 'No relevant information was found in your documents.'
export const NO_KEY_MESSAGE =
  'This browser cannot create a secure request identifier, so the question was not sent.'
export const DIFFERENT_QUESTION_WARNING =
  'Your earlier question may still be answered and appear in the conversation. Sending a ' +
  'different question stops tracking that earlier request, and asking the earlier question ' +
  'again would be sent as a new request and could duplicate it.'

// Where the user can look to see whether a question was stored: the conversation itself (its
// Reload button), or, for a question that would have started a new conversation, the list.
function checkAdvice(conversationId) {
  return conversationId === null ? 'open your conversations list' : 'reload the conversation'
}

function capitalized(text) {
  return text.charAt(0).toUpperCase() + text.slice(1)
}

export const networkMessage = (conversationId) =>
  `${NETWORK_ERROR_MESSAGE} Your question may still have been received. Submit again to send ` +
  `the same request, or ${checkAdvice(conversationId)} to check whether it was saved.`

export const inProgressMessage = (conversationId) =>
  'This question is still being processed. Wait a moment, then submit again, or ' +
  `${checkAdvice(conversationId)} to see whether the answer was saved.`

export const serverErrorMessage = (conversationId) =>
  'The server reported an error. Your question may or may not have been processed. Submit ' +
  `again to retry this same request, or ${checkAdvice(conversationId)} to check.`

// Only the wording changes with the number of failures; the key is never touched by it.
export const repeatedServerErrorMessage = (conversationId) =>
  'This request is still unresolved. ' +
  `${capitalized(checkAdvice(conversationId))} to check whether your answer was saved before ` +
  'asking again.'

export const unexpectedResponseMessage = (conversationId) =>
  'The server sent an answer this page did not expect. Your question may have been saved: ' +
  `${checkAdvice(conversationId)} to check.`

// The text for a failure that is shown to the user, for every kind except the ones that are
// handled on their own (aborted, unauthorized, not found).
export function failureMessage(error, conversationId, serverErrorCount) {
  if (isUnresolvedServerError(error)) {
    return serverErrorCount > 1
      ? repeatedServerErrorMessage(conversationId)
      : serverErrorMessage(conversationId)
  }

  switch (error.kind) {
    case 'network':
      return networkMessage(conversationId)

    case 'request_in_progress':
      return inProgressMessage(conversationId)

    case 'conflict':
    case 'unknown':
    case 'session_changed':
      return `${error.message} Your question may have been received: ${checkAdvice(conversationId)} to check.`

    default:
      // The server's own fixed text: validation, a daily limit, a busy or timed-out service, the
      // per-address limit, "chat is unavailable".
      return error.message
  }
}

// ---- Messages by outcome (pure; the form switches to these in a later step) ------------------
// Four rules for every message about a request that may exist: it says the question may already
// have been processed, that submitting again resends the SAME request, where an answer may be
// found, and that not finding one proves nothing. A message about a failure the server recorded
// says the attempt failed and that the next one is a NEW request. None of them promises a wait
// time, and none says when the daily limit ends.

const RESEND_AND_CHECK = (conversationId) =>
  ' Submitting again sends the same request, with the same request identifier. ' +
  `${capitalized(checkAdvice(conversationId))} to see whether an answer was saved; not finding ` +
  'one does not prove that the request was not processed.'

// What happened, in a few words, for each way a request can be left unresolved.
const UNRESOLVED_LEADS = {
  network: `${NETWORK_ERROR_MESSAGE} Your question may already have been received and processed.`,
  timeout:
    'This page stopped waiting for the answer, but the server may still be processing your ' +
    'question, or may already have saved it.',
  in_progress:
    'This question is still being processed by the server and may already have been answered. ' +
    'Wait a moment before submitting again.',
  server: 'The server reported an error. Your question may or may not have been processed.',
  repeated_server:
    'The server reported an error again for this same request. Your question may or may not ' +
    'have been processed.',
  unavailable:
    'The server says chat is currently unavailable. Your question may not have been received, ' +
    'but this page cannot confirm that, so it may already have been processed.',
}

/**
 * The message for a request whose outcome is unknown.
 * @param {'network' | 'timeout' | 'in_progress' | 'server' | 'repeated_server' | 'unavailable' |
 *   'other'} reason
 * @param {number | null} conversationId  null on the new-conversation form
 * @param {string} [serverText]  the server's own text, used only for 'other'
 */
export function unresolvedMessage(reason, conversationId, serverText = '') {
  const lead =
    reason === 'other'
      ? serverText.trim() === ''
        ? 'The outcome of your question is unknown. It may already have been received.'
        : `${serverText.trim()} Your question may already have been received.`
      : UNRESOLVED_LEADS[reason]

  return lead + RESEND_AND_CHECK(conversationId)
}

const STORED_FAILURE_TEXTS = {
  quota: 'the daily usage limit has been reached',
  provider: 'the answer service could not provide an answer',
  busy: 'the answer service was busy',
  timeout: 'the answer service timed out',
}

/**
 * The message for a failure the server recorded: the attempt failed, and asking again is a new
 * attempt. For the daily limit it says only that the limit applies; it does not say when it ends.
 * @param {'quota' | 'provider' | 'busy' | 'timeout'} stored
 */
export function storedFailureMessage(stored) {
  const text = STORED_FAILURE_TEXTS[stored] ?? 'the server could not answer'

  return (
    `The previous attempt was recorded as failed: ${text}. Submitting again starts a new ` +
    'attempt with a new request identifier' +
    (stored === 'quota' ? ', and the limit may still apply.' : '.')
  )
}

// The per-address limit allows 5 requests per minute; nothing is registered when it refuses.
export const RATE_LIMIT_MESSAGE =
  'Too many requests were sent from your network address, so this one was not registered. Wait ' +
  'about a minute, then submit again; the same request can be sent again.'

/**
 * The message for a question the server refused as invalid. The server's own text stays in it.
 * @param {string} serverText
 */
export const validationMessage = (serverText) =>
  `${serverText.trim()} Your question needs to be corrected before it can be sent.`

export const KEY_CONFLICT_MESSAGE =
  'The server refused this question: its request identifier was already used with a different ' +
  'question, and this question was not processed under it. To ask it, submit again; a new ' +
  'request identifier will be used.'

/**
 * Everything the page needs to know about a failed ask, from one place: the outcome, whether the
 * key stays, which stored failure it was, and the text to show ('' for the two silent outcomes).
 * @param {{ kind?: unknown, status?: unknown, detail?: unknown, message?: unknown } | null |
 *   undefined} error
 * @param {number | null} conversationId
 * @param {number} [serverErrorCount]  failures of the same unresolved request in a row, this one
 *   included; it only changes the wording of a repeated server error
 */
export function describeFailure(error, conversationId, serverErrorCount = 1) {
  const decision = classifyFailure(error)
  // Only an ApiError (it has a kind) carries text meant for the user; the message of any other
  // error is internal and is never shown.
  const serverText =
    typeof error?.kind === 'string' && typeof error?.message === 'string' ? error.message : ''
  let message = ''

  switch (decision.outcome) {
    case 'cancelled':
    case 'session':
      break

    case 'rate_limited':
      message = RATE_LIMIT_MESSAGE
      break

    case 'stored_failure':
      message = storedFailureMessage(decision.stored)
      break

    case 'key_conflict':
      message = KEY_CONFLICT_MESSAGE
      break

    case 'invalid_input':
      message = validationMessage(serverText)
      break

    case 'not_found':
      message = serverText
      break

    default: {
      let reason = 'other'

      if (error?.kind === 'network') {
        reason = 'network'
      } else if (error?.kind === 'timeout') {
        reason = 'timeout'
      } else if (error?.kind === 'request_in_progress') {
        reason = 'in_progress'
      } else if (isUnresolvedServerError(error)) {
        reason = serverErrorCount > 1 ? 'repeated_server' : 'server'
      } else if (error?.kind === 'server_error') {
        // Not stored and not unresolved: the "Chat is currently unavailable" refusal.
        reason = 'unavailable'
      }

      message = unresolvedMessage(reason, conversationId, serverText)
    }
  }

  return { ...decision, message }
}

export const NEW_ATTEMPT_LABEL = 'Start a new attempt anyway'

/**
 * Whether the form offers the separate "Start a new attempt anyway" action: only after a generic
 * HTTP 500 that is not a known stored failure. The backend sends the same text for a stored
 * internal failure (which replays for the same key for ever) and for a request that is still
 * unresolved, so the page cannot tell them apart and lets the user decide. A network failure, this
 * page's own timeout, a 409, a 502/503/504 or any other outcome never offers it.
 * @param {{ kind?: unknown, status?: unknown, detail?: unknown } | null | undefined} error
 */
export function allowsNewAttempt(error) {
  return error?.status === 500 && isUnresolvedServerError(error)
}

/**
 * The warning shown beside the new-attempt action. It says what the action does, why it can
 * duplicate an answer, and where to look first.
 * @param {number | null} conversationId  null on the new-conversation form
 */
export const newAttemptWarning = (conversationId) =>
  'Starting a new attempt sends this question again with a new request identifier. The ' +
  'previous request may already have been processed, so a new attempt could create a duplicate ' +
  `answer. ${capitalized(checkAdvice(conversationId))} first to see whether an answer was saved.`

// ---- Citation source text (GET .../citations/{ordinal}/span) -----------------------------------
// Pure, like everything above. These texts are only for a failed span request; the ask texts are
// not touched. None of them says which resource is missing, shows a code, a hash, an id or the
// server's own wording, or promises a wait time.

const SPAN_MESSAGES = {
  session: 'Your session has ended. Please log in again to view this source.',
  not_found:
    'This source is not available. It may have been removed, or it may not be accessible from ' +
    'your account.',
  source_unavailable:
    'The text of the source document is not available, so the cited passage cannot be shown.',
  source_changed:
    'The source document has changed since this answer was written, so the cited passage can no ' +
    'longer be verified and is not shown.',
  document_gone: 'The source document for this citation has been deleted.',
  rate_limited:
    'Too many source requests were made in a short time. Wait about a minute, then try again.',
  integrity: 'This citation could not be verified, so its source text is not shown.',
  network: 'Unable to connect to the server, so the source text could not be loaded. Try again.',
  timeout: 'This page stopped waiting for the source text. Try again.',
  unknown: 'The source text could not be loaded. Try again.',
}

/**
 * What a failed citation span request is, and the text to show for it ('' when nothing is shown).
 * It goes by the error's kind, which the error model sets from the response's own code (never
 * from the status alone), and never uses the error's own message.
 *
 *  outcome              kind                          shown
 *  cancelled            aborted                       nothing (the page left, or the session ended)
 *  session              unauthorized                  yes
 *  not_found            not_found                     yes (does not say what is missing)
 *  source_unavailable   source_unavailable            yes
 *  source_changed       source_changed                yes
 *  document_gone        document_unavailable          yes
 *  rate_limited         rate_limited, or status 429   yes (about a minute, no countdown)
 *  integrity            citation_integrity_error      yes
 *  network              network                       yes
 *  timeout              timeout                       yes
 *  unknown              anything else, including a    yes
 *                       plain 500 and non-ApiErrors
 * @param {{ kind?: unknown, status?: unknown } | null | undefined} error
 * @returns {{ outcome: 'cancelled' | 'session' | 'not_found' | 'source_unavailable' |
 *   'source_changed' | 'document_gone' | 'rate_limited' | 'integrity' | 'network' | 'timeout' |
 *   'unknown', message: string }}
 */
export function describeSpanFailure(error) {
  const kind = typeof error?.kind === 'string' ? error.kind : ''

  switch (kind) {
    case 'aborted':
      return { outcome: 'cancelled', message: '' }

    case 'unauthorized':
      return { outcome: 'session', message: SPAN_MESSAGES.session }

    case 'not_found':
      return { outcome: 'not_found', message: SPAN_MESSAGES.not_found }

    case 'source_unavailable':
      return { outcome: 'source_unavailable', message: SPAN_MESSAGES.source_unavailable }

    case 'source_changed':
      return { outcome: 'source_changed', message: SPAN_MESSAGES.source_changed }

    case 'document_unavailable':
      return { outcome: 'document_gone', message: SPAN_MESSAGES.document_gone }

    case 'rate_limited':
      return { outcome: 'rate_limited', message: SPAN_MESSAGES.rate_limited }

    case 'citation_integrity_error':
      return { outcome: 'integrity', message: SPAN_MESSAGES.integrity }

    case 'network':
      return { outcome: 'network', message: SPAN_MESSAGES.network }

    case 'timeout':
      return { outcome: 'timeout', message: SPAN_MESSAGES.timeout }

    default:
      // This endpoint's 429 is always the per-address limit, even if its body had a `detail` (which
      // the error model would call the ask quota).
      if (error?.status === 429) {
        return { outcome: 'rate_limited', message: SPAN_MESSAGES.rate_limited }
      }

      return { outcome: 'unknown', message: SPAN_MESSAGES.unknown }
  }
}

// A stored message as the ask response carries it, reduced to what is checked.
function wellFormedMessage(message, role) {
  return (
    message !== null &&
    typeof message === 'object' &&
    isPositiveInteger(message.id) &&
    isPositiveInteger(message.seq) &&
    message.role === role &&
    typeof message.content === 'string'
  )
}

// Structural equality for the JSON the API sends (objects, arrays, strings, numbers, booleans,
// null). A key that is missing on one side and present on the other is a difference.
function sameJson(a, b) {
  if (a === b) {
    return true
  }

  if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') {
    return false
  }

  if (Array.isArray(a) !== Array.isArray(b)) {
    return false
  }

  const keysA = Object.keys(a)
  const keysB = Object.keys(b)

  return (
    keysA.length === keysB.length &&
    keysA.every((key) => Object.prototype.hasOwnProperty.call(b, key) && sameJson(a[key], b[key]))
  )
}

// The very same stored message: every field of the API message agrees, including the timestamp
// and the complete citations snapshot. A replay that differs anywhere is not trusted as "already
// shown": the page reloads instead.
function sameStoredMessage(shown, received) {
  return (
    shown.id === received.id &&
    shown.seq === received.seq &&
    shown.role === received.role &&
    shown.content === received.content &&
    shown.created_at === received.created_at &&
    sameJson(shown.citations, received.citations)
  )
}

/**
 * What a conversation page does with an `answered` response, decided by looking at the whole
 * pair and at what the page already shows:
 *  - 'append'  the pair is valid, has two different ids, is new, and follows the last loaded
 *              message exactly on a page that shows the end (hasMore is exactly false)
 *  - 'noop'    the very same pair is already on screen (a replay of an answer that was loaded):
 *              id, seq, role, content, created_at and the whole citations list all agree
 *  - 'reload'  anything else: an invalid or unexpected response, a pair that is only partly on
 *              screen, a page that is not showing the end of the conversation, or a gap
 * It never throws, and 'reload' is always safe: the server is the authority on what was stored.
 * @param {import('./conversationData').PagedState} state
 * @param {unknown} response  the parsed response of POST /ask
 * @param {number} expectedConversationId
 * @param {string} sentQuestion  the question exactly as it was sent
 * @returns {'append' | 'noop' | 'reload'}
 */
export function reconcileAnswered(state, response, expectedConversationId, sentQuestion) {
  if (!state || state.status !== 'ready' || !Array.isArray(state.items)) {
    return 'reload'
  }

  if (
    response === null ||
    typeof response !== 'object' ||
    response.status !== 'answered' ||
    response.conversation_id !== expectedConversationId
  ) {
    return 'reload'
  }

  const user = response.user_message
  const assistant = response.assistant_message

  if (
    !wellFormedMessage(user, 'user') ||
    !wellFormedMessage(assistant, 'assistant') ||
    user.id === assistant.id ||
    assistant.seq !== user.seq + 1 ||
    user.content !== sentQuestion
  ) {
    return 'reload'
  }

  const shownUser = state.items.find((item) => item.id === user.id)
  const shownAssistant = state.items.find((item) => item.id === assistant.id)

  if (shownUser && shownAssistant) {
    return sameStoredMessage(shownUser, user) && sameStoredMessage(shownAssistant, assistant)
      ? 'noop'
      : 'reload'
  }

  if (shownUser || shownAssistant) {
    return 'reload'
  }

  // New to the page. It may be appended only when the page shows the end of the conversation and
  // the pair starts right after the last message shown.
  if (state.hasMore !== false) {
    return 'reload'
  }

  const last = state.items[state.items.length - 1]
  const expectedSeq = last === undefined ? 1 : last.seq + 1

  return Number.isInteger(expectedSeq) && user.seq === expectedSeq ? 'append' : 'reload'
}
