// Whether a document is ready to be searched, worked out from facts the backend already stores.
// Everything here is pure: no React, no fetch, no storage, and it never throws.
//
// Two separate lifecycles are involved, and neither says anything about the other:
//  - extraction (the document's own processing_status): pending, processing, completed, failed, or
//    null for a metadata-only document that is never processed;
//  - indexing (GET /documents/{id}/indexing, see getIndexingStatus in api.js), which only exists
//    for a document whose extraction is completed.
//
// The backend describes its indexing answer as facts about stored rows, "never a promise about
// retrieval". The labels below keep to that: they say whether a document HAS BEEN indexed, never
// that an answer will find or cite it.
//
//   readIndexingStatus(data, { documentId })   checks an answer; { ok, status }
//   describeReadiness({ processingStatus, indexing })   { state, label, detail, reason }
//
// A malformed answer and a well-formed answer that carries a status this code does not know both
// end as the state 'unknown', but they are told apart by `reason` ('malformed' against
// 'unfamiliar_status'), so nothing malformed is ever accepted quietly.

const isNonNegativeInteger = (value) => Number.isInteger(value) && value >= 0
const isPositiveInteger = (value) => Number.isInteger(value) && value > 0
const isNullOrString = (value) => value === null || typeof value === 'string'

// The eight fields of the backend's answer and of the normalized status. Each must be the object's
// OWN property: a value inherited through the prototype chain (an object built with Object.create,
// a polluted Object.prototype) is not part of the answer and never counts.
const ANSWER_FIELDS = [
  'document_id',
  'indexing_status',
  'indexing_error',
  'indexing_attempt',
  'indexed_at',
  'index_current',
  'published_chunks_present',
  'in_progress',
]
const STATUS_FIELDS = [
  'documentId',
  'indexingStatus',
  'indexingError',
  'indexingAttempt',
  'indexedAt',
  'indexCurrent',
  'publishedChunksPresent',
  'inProgress',
]
const hasOwnFields = (object, fields) => fields.every((field) => Object.hasOwn(object, field))

// Whether `status` is a complete, consistent normalized status: all eight fields present with the
// types the backend declares, and no contradiction between them. It is the one check behind both
// readIndexingStatus (on the fields it has just renamed) and describeReadiness (on whatever it is
// handed), so a partial or invented object can never be classified as a state.
function isCompleteStatus(status) {
  if (status === null || typeof status !== 'object' || Array.isArray(status) || !hasOwnFields(status, STATUS_FIELDS)) {
    return false
  }

  const {
    documentId,
    indexingStatus,
    indexingError,
    indexingAttempt,
    indexedAt,
    indexCurrent,
    publishedChunksPresent,
    inProgress,
  } = status

  return (
    isPositiveInteger(documentId) &&
    isNullOrString(indexingStatus) &&
    isNullOrString(indexingError) &&
    isNonNegativeInteger(indexingAttempt) &&
    (indexedAt === null || (typeof indexedAt === 'string' && indexedAt !== '')) &&
    typeof indexCurrent === 'boolean' &&
    typeof publishedChunksPresent === 'boolean' &&
    typeof inProgress === 'boolean' &&
    // A claim with a live lease exists only while the status is 'indexing'.
    !(inProgress && indexingStatus !== 'indexing')
  )
}

/**
 * Checks one GET /documents/{id}/indexing answer against the backend's schema (eight fields,
 * exactly the types it declares) and returns { ok: true, status } with the fields renamed, or
 * { ok: false }. Anything that is not a plain object, has a field of the wrong type, belongs to a
 * different document than `expected.documentId`, or contradicts itself is not ok. A status string
 * this code does not know is NOT a malformed answer: it is carried through unchanged.
 *
 * `indexing_error` and the other texts are only ever data here; nothing is interpreted as HTML.
 *
 * @param {unknown} data
 * @param {{ documentId: number }} expected
 * @returns {{ ok: true, status: object } | { ok: false }}
 */
export function readIndexingStatus(data, expected) {
  const FAILED = { ok: false }

  try {
    if (
      !isPositiveInteger(expected?.documentId) ||
      data === null ||
      typeof data !== 'object' ||
      Array.isArray(data) ||
      !hasOwnFields(data, ANSWER_FIELDS)
    ) {
      return FAILED
    }

    const status = {
      documentId: data.document_id,
      indexingStatus: data.indexing_status,
      indexingError: data.indexing_error,
      indexingAttempt: data.indexing_attempt,
      indexedAt: data.indexed_at,
      indexCurrent: data.index_current,
      publishedChunksPresent: data.published_chunks_present,
      inProgress: data.in_progress,
    }

    if (status.documentId !== expected.documentId || !isCompleteStatus(status)) {
      return FAILED
    }

    return { ok: true, status }
  } catch {
    return FAILED
  }
}

// The text of each state. None of them promises that an answer will use the document.
const LABELS = {
  extracting: 'Waiting for text extraction',
  extraction_failed: 'Not indexed: text extraction failed',
  not_processed: 'Not indexed: no file to process',
  unchecked: 'Index status not checked yet',
  not_queued: 'Not indexed yet',
  queued: 'Waiting to be indexed',
  indexing: 'Indexing in progress',
  stalled: 'Indexing seems to have stopped',
  failed: 'Indexing failed',
  ready: 'Indexed',
  ready_last_attempt_failed: 'Indexed (the latest re-indexing attempt failed)',
  out_of_date: 'The index is out of date',
  unknown: 'Index status unknown',
}

const EXTRACTION_STATES = { pending: 'extracting', processing: 'extracting', failed: 'extraction_failed' }

const result = (state, detail = null, reason = null) => ({ state, label: LABELS[state], detail, reason })

// The backend's own message for the last failed attempt, only if there is one to show.
const errorText = (status) =>
  typeof status.indexingError === 'string' && status.indexingError.trim() !== '' ? status.indexingError : null

/**
 * The readiness of one document. Extraction is judged first (indexing is only looked at once it
 * is completed). `indexing` is what readIndexingStatus returned, or undefined when it has not been
 * asked for yet. It never throws: input it does not understand is the state 'unknown'.
 *
 * @param {{ processingStatus: string | null | undefined, indexing?: { ok: boolean, status?: object } }} input
 * @returns {{ state: string, label: string, detail: string | null, reason: string | null }}
 */
export function describeReadiness(input) {
  try {
    const processingStatus = input?.processingStatus
    const indexing = input?.indexing

    if (processingStatus === null || processingStatus === undefined) {
      return result('not_processed')
    }

    if (typeof processingStatus !== 'string') {
      return result('unknown', null, 'unfamiliar_extraction')
    }

    if (Object.hasOwn(EXTRACTION_STATES, processingStatus)) {
      return result(EXTRACTION_STATES[processingStatus])
    }

    if (processingStatus !== 'completed') {
      return result('unknown', null, 'unfamiliar_extraction')
    }

    // Extraction is completed: what remains is the indexing answer.
    if (indexing === undefined) {
      return result('unchecked')
    }

    if (indexing === null || typeof indexing !== 'object' || indexing.ok !== true) {
      return result('unknown', null, 'malformed')
    }

    const status = indexing.status

    // Whatever it is handed is checked again in full: only a complete, consistent status is
    // classified, so an object with just the fields that happen to decide a state is malformed.
    if (!isCompleteStatus(status)) {
      return result('unknown', null, 'malformed')
    }

    switch (status.indexingStatus) {
      case null:
        return result('not_queued')
      case 'pending':
        return result('queued')
      case 'indexing':
        return result(status.inProgress === true ? 'indexing' : 'stalled')
      case 'failed':
        return result('failed', errorText(status))
      case 'indexed':
        if (status.indexCurrent === true && status.publishedChunksPresent === true) {
          return status.indexingError === null
            ? result('ready')
            : result('ready_last_attempt_failed', errorText(status))
        }

        return result('out_of_date', errorText(status))
      default:
        return result('unknown', null, 'unfamiliar_status')
    }
  } catch {
    return result('unknown', null, 'malformed')
  }
}

// ---- The backend's `searchable` summary (F-A) ------------------------------------------------
//
// DocumentResponse.searchable is a readiness SIGNAL, not a retrieval guarantee: true when
// extraction is complete and a successfully published index exists for the current text and
// embedding model. It is false while re-indexing is queued, running or failed, even though earlier
// chunks may still be searched. The page therefore shows a badge for `true` only and never turns
// `false` into a claim: the detailed indexing status above stays the explanation. A missing or
// non-boolean value (an older server, a partial object) is "not known", NOT false.

/** Whether the document carries `searchable === true`. Anything else, missing included, is false. */
export function isIndexReady(document) {
  return document !== null && typeof document === 'object' && document.searchable === true
}

/**
 * A string that names one TERMINAL indexing outcome ('indexed' or 'failed'), or null when the
 * answer is malformed or the status is not terminal (not queued, pending, indexing, unknown).
 * Two answers with the same key describe the same outcome, so it is what keeps one outcome from
 * being acted on twice; a new attempt or a new publication changes the key.
 *
 * @param {{ ok: boolean, status?: object } | undefined} indexing what readIndexingStatus returned
 * @returns {string | null}
 */
export function terminalIndexingKey(indexing) {
  try {
    if (indexing?.ok !== true || !isCompleteStatus(indexing.status)) {
      return null
    }

    const status = indexing.status

    if (status.indexingStatus !== 'indexed' && status.indexingStatus !== 'failed') {
      return null
    }

    return [
      status.indexingStatus,
      status.indexingAttempt,
      status.indexedAt,
      status.indexCurrent,
      status.publishedChunksPresent,
      status.indexingError !== null,
    ].join('|')
  } catch {
    return null
  }
}

/**
 * What `searchable` should be once indexing has reached the terminal outcome in `indexing`
 * (the backend's rule: indexed, current, chunks published, no recorded error), or null when the
 * outcome is not terminal or the answer is not usable.
 *
 * @param {{ ok: boolean, status?: object } | undefined} indexing
 * @returns {boolean | null}
 */
export function expectedSearchable(indexing) {
  if (terminalIndexingKey(indexing) === null) {
    return null
  }

  const status = indexing.status

  return (
    status.indexingStatus === 'indexed' &&
    status.indexCurrent === true &&
    status.publishedChunksPresent === true &&
    status.indexingError === null
  )
}
