// Everything pure about the "request indexing" action of the Documents page: checking the server's
// answer to POST /documents/{id}/indexing, turning a failed request into fixed text, and choosing
// the action offered for an indexing state. No React, no fetch, no storage; nothing here throws.
//
// The backend answers { outcome, indexing }, where `indexing` is the same eight-field status that
// GET /documents/{id}/indexing returns (readIndexingStatus checks those fields):
//   already_indexed  (200)  indexed, no error, current, chunks present, no live lease
//   already_running  (202)  status 'indexing' with a live lease
//   queued           (202)  this request moved the document to 'pending' and scheduled a run. The
//                           snapshot is read AFTER that, so it may already show another state (a
//                           concurrent run can have claimed or even finished): only "not null" is
//                           required of it.
// The HTTP status is not checked against the outcome: request() in api.js returns the parsed body
// only.
//
// Texts shown to the person are written here and only here. A backend `detail` is used only to
// tell known cases apart (an exact comparison after trimming) and is never displayed.

import { isAbortError } from './apiErrors'
import { readIndexingStatus } from './documentReadiness'

export const OUTCOMES = ['queued', 'already_running', 'already_indexed']

/**
 * Checks the answer to POST /documents/{id}/indexing.
 *
 * `indexing` of a good result is what readIndexingStatus returned ({ ok: true, status }), so it can
 * be used as a status entry as it is.
 *
 * @param {unknown} data
 * @param {{ documentId: number }} expected
 * @returns {{ ok: true, outcome: string, indexing: { ok: true, status: object } } | { ok: false }}
 */
export function readIndexingRequest(data, expected) {
  const FAILED = { ok: false }

  try {
    if (
      data === null ||
      typeof data !== 'object' ||
      Array.isArray(data) ||
      // A parsed JSON body is always an ordinary object. Any other prototype (a class instance,
      // Object.create(x), or a null prototype) is not a response body.
      Object.getPrototypeOf(data) !== Object.prototype ||
      !Object.hasOwn(data, 'outcome') ||
      !Object.hasOwn(data, 'indexing')
    ) {
      return FAILED
    }

    const outcome = data.outcome

    // includes() on a fixed array: a name such as "constructor" or a non-string is simply not in it.
    if (typeof outcome !== 'string' || !OUTCOMES.includes(outcome)) {
      return FAILED
    }

    const indexing = readIndexingStatus(data.indexing, expected)

    if (!indexing.ok) {
      return FAILED
    }

    const { status } = indexing

    if (outcome === 'already_running') {
      if (status.indexingStatus !== 'indexing' || status.inProgress !== true) {
        return FAILED
      }
    } else if (outcome === 'already_indexed') {
      if (
        status.indexingStatus !== 'indexed' ||
        status.indexingError !== null ||
        status.indexCurrent !== true ||
        status.publishedChunksPresent !== true ||
        status.inProgress !== false
      ) {
        return FAILED
      }
    } else if (status.indexingStatus === null) {
      // queued: this request set the status to 'pending', so a null status cannot follow.
      return FAILED
    }

    return { ok: true, outcome, indexing }
  } catch {
    return FAILED
  }
}

// ---- What is shown -----------------------------------------------------------------------------

export const OUTCOME_MESSAGES = {
  queued: 'Indexing was requested. This is the status when last checked. Refresh the page to check again.',
  already_running: 'Indexing is already in progress.',
  already_indexed: 'This document is already indexed.',
}

export const NOT_FOUND_MESSAGE = 'This document no longer exists. Refresh the page to update the list.'
export const EXTRACTION_UNFINISHED_MESSAGE =
  'Text extraction has not finished. Refresh the page and check the document status.'
export const EXTRACTION_FAILED_MESSAGE =
  'Text extraction failed. Check the document before requesting indexing again.'
export const NO_EXTRACTED_TEXT_MESSAGE =
  'No extracted text is available. Check the document before requesting indexing again.'
export const STATE_CHANGED_MESSAGE =
  'The indexing state changed while sending the request. Its latest status is being checked.'
export const CONFLICT_MESSAGE = 'The document is not in a state where indexing can be requested.'
export const RATE_LIMITED_MESSAGE = 'Too many indexing requests have been made. Please try again later.'
export const UNCONFIRMED_MESSAGE =
  "The indexing request could not be confirmed. The document's status is being checked."
export const OTHER_MESSAGE = 'Indexing could not be requested.'

// The backend's 409 texts, compared exactly (after trimming). Any other 409 text is a generic conflict.
const CONFLICT_BY_DETAIL = new Map([
  ['Text extraction has not finished yet', { message: EXTRACTION_UNFINISHED_MESSAGE, refresh: false }],
  ['Text extraction failed for this document', { message: EXTRACTION_FAILED_MESSAGE, refresh: false }],
  ['This document has no extracted text', { message: NO_EXTRACTED_TEXT_MESSAGE, refresh: false }],
  ['Indexing state changed; please retry', { message: STATE_CHANGED_MESSAGE, refresh: true }],
])

/**
 * What to do with a failed POST. `silent` means show nothing (the session ended, or the request
 * was cancelled and nobody cares). Otherwise `message` is fixed text, and `refresh` says whether
 * the document's status should be read once more (the outcome is unknown, or the state changed).
 *
 * @param {unknown} error
 * @returns {{ silent: true } | { silent: false, message: string, refresh: boolean }}
 */
export function describeRequestFailure(error) {
  try {
    if (isAbortError(error) || error?.status === 401 || error?.kind === 'unauthorized') {
      return { silent: true }
    }

    const status = error?.status
    const kind = error?.kind

    if (status === 404) {
      return { silent: false, message: NOT_FOUND_MESSAGE, refresh: false }
    }

    if (status === 409) {
      const detail = typeof error?.detail === 'string' ? error.detail.trim() : ''
      const known = CONFLICT_BY_DETAIL.get(detail)

      return { silent: false, ...(known ?? { message: CONFLICT_MESSAGE, refresh: false }) }
    }

    if (status === 429) {
      return { silent: false, message: RATE_LIMITED_MESSAGE, refresh: false }
    }

    // No usable answer (network, a time limit), a server error, or a success body that is not JSON:
    // the server may have queued the request anyway, so the outcome is unknown.
    if (
      kind === 'network' ||
      kind === 'timeout' ||
      (typeof status === 'number' && status >= 500) ||
      (typeof status === 'number' && status >= 200 && status < 300)
    ) {
      return { silent: false, message: UNCONFIRMED_MESSAGE, refresh: true }
    }

    return { silent: false, message: OTHER_MESSAGE, refresh: false }
  } catch {
    return { silent: false, message: OTHER_MESSAGE, refresh: false }
  }
}

// The action offered for each readiness state (describeReadiness().state). A state not listed gets
// none: 'indexing' and 'ready' need none, and an unknown or malformed state is not acted on.
const ACTION_LABELS = {
  not_queued: 'Index now',
  failed: 'Retry indexing',
  ready_last_attempt_failed: 'Retry indexing',
  out_of_date: 'Re-index',
  stalled: 'Retry indexing',
  queued: 'Request indexing again',
}

/** The button text for a readiness state, or null when no action is offered. */
export function actionLabelFor(state) {
  return typeof state === 'string' && Object.hasOwn(ACTION_LABELS, state) ? ACTION_LABELS[state] : null
}

// For 'queued' only: a normal wait and a lost background task look the same in the stored facts.
export const QUEUED_RECOVERY_NOTE =
  'If indexing seems stuck, you can request it again.'
