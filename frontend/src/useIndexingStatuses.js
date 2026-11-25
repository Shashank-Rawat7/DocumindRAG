import { useCallback, useLayoutEffect, useState } from 'react'

import { getIndexingStatus } from './api'
import { isAbortError } from './apiErrors'
import { readIndexingStatus } from './documentReadiness'

// The indexing status of the documents on the Documents page: one read-only request for each
// document whose text extraction is completed, and nothing else.
//
//   const statuses = useIndexingStatuses(documents)
//
//   statuses   { [documentId]: entry } for completed documents that have an answer. A completed
//              document with NO entry is still being checked. An entry is one of
//                { phase: 'done', indexing }   indexing is what readIndexingStatus returned:
//                                              { ok: true, status } or { ok: false } (malformed)
//                { phase: 'failed' }           the request failed (not a session end)
//                { phase: 'silent' }           the session ended (401 or a session abort): show
//                                              nothing, the app is already moving to the login page
//   Read it with Object.hasOwn(statuses, id). Documents that are not completed never have an entry.
//
// What it does NOT do: poll, retry, queue indexing (there is no POST here), or ask for a document
// whose extraction is not completed. A page refresh is the only way to ask again.
//
// THE REQUEST OF A COMPLETED DOCUMENT. `requests` maps a document id to the AbortController of its
// request in its CURRENT completed period. A document owns a request only while it is completed:
//  - it becomes completed (the page loaded it that way, polling finished it, an upload came back
//    completed): one request is started, and the id goes into the map;
//  - it stops being completed (deleted, or its status is anything else again): the request is
//    aborted, the id leaves the map and its entry is dropped, so a later return to completed is a
//    new period with a fresh request;
//  - every other change (a re-render, an edit, another document changing) touches nothing.
// A request settled long ago stays in the map: that is what stops it being asked for twice.
//
// STALE ANSWERS. An answer is applied only if the map still holds THE SAME controller that sent it
// and that controller is not aborted. Comparing the controller (not just the id) is what keeps an
// answer from an earlier completed period of the same document away from the newer one.
//
// SESSION. request() in api.js ends the session itself on a 401 (and aborts the other requests of
// the session) before it throws. This hook only decides what to SHOW afterwards, so it neither
// hides nor repeats that: a 401, or an abort that this hook did not cause, is shown as nothing.
//
// REACT. The map and the abort calls are side effects, done in layout effects (they run inside the
// commit, so no answer can arrive between a render and the retirement it calls for). Entries are
// state, dropped during the render that sees the change (React's pattern for state that depends on
// a prop), so the effects never set state themselves; only answers do. The effect that starts and
// retires requests has no cleanup, because a cleanup would also run when one document changes and
// would cancel the others. A second effect, with an empty dependency list, aborts everything when
// the page unmounts. Under StrictMode (mount, clean up, mount again) that cleanup aborts the first
// requests and empties the map, and the second run starts fresh ones: the first answers are then
// ignored, so only the second can reach the screen.

// CONTROLS (F1.8.3). useIndexingStatusControls returns the same statuses plus three functions that
// let the "request indexing" action take part, without a second source of truth:
//   claim(id)                     takes the status authority of a completed document: the request
//                                 in the map is aborted (an older GET can no longer write) and
//                                 replaced by a TICKET, an AbortController that sends nothing. It
//                                 returns the ticket, or null when the document is not completed.
//   applyAnswer(id, raw, ticket)  validates `raw` (readIndexingStatus) and writes it as the entry.
//                                 With a ticket it writes only if that ticket still holds the
//                                 authority; without one it claims at the moment of writing. It
//                                 returns whether it wrote.
//   refresh(id)                   claims, then starts exactly one new GET. If that GET fails the
//                                 entry is left as it was (the last known snapshot), unless there
//                                 is none yet.
// So whoever took the authority LAST is the only one that can write: an older GET, an older POST
// answer and a replaced refresh all fail the same identity check. Order is the order in which the
// authority was taken on this page; the server sends no revision, so nothing more can be claimed.
// useIndexingStatuses(documents) is unchanged: it returns only `statuses`.

const isCompleted = (document) =>
  document !== null && typeof document === 'object' && document.processing_status === 'completed'

const isDocumentId = (value) => Number.isInteger(value) && value > 0

// Starts the request of one document and registers its controller. Module level, so it cannot
// capture anything it should not: everything it uses is passed in.
function startRequest(id, requests, setEntries, { keepOnFailure = false } = {}) {
  const controller = new AbortController()
  requests.set(id, controller)

  const isCurrent = () => requests.get(id) === controller && !controller.signal.aborted

  const settle = (entry) => {
    if (isCurrent()) {
      setEntries((previous) => ({ ...previous, [id]: entry }))
    }
  }

  // A failed re-read must not wipe the last known answer: with keepOnFailure the failure is only
  // recorded when there is nothing else to show.
  const settleFailure = (entry) => {
    if (!isCurrent()) {
      return
    }

    setEntries((previous) =>
      keepOnFailure && Object.hasOwn(previous, id) ? previous : { ...previous, [id]: entry },
    )
  }

  // Wrapped in a promise so that a throw from the call itself is a failure like any other.
  new Promise((resolve) => {
    resolve(getIndexingStatus(id, { signal: controller.signal }))
  }).then(
    (data) => {
      settle({ phase: 'done', indexing: readIndexingStatus(data, { documentId: id }) })
    },
    (error) => {
      // An abort this hook caused is not current any more, so settle ignores it. One that is still
      // current came from the session ending.
      if (isAbortError(error) || error?.status === 401) {
        settleFailure({ phase: 'silent' })
      } else {
        settleFailure({ phase: 'failed' })
      }
    },
  )
}

/**
 * The ids of the completed documents, ascending. Shared with useIndexingRequests, so both hooks
 * agree on what "completed" means.
 * @param {Array<{ id: number, processing_status?: string | null }>} documents
 * @returns {number[]}
 */
export function completedDocumentIds(documents) {
  return (Array.isArray(documents) ? documents : [])
    .filter((document) => isCompleted(document) && isDocumentId(document.id))
    .map((document) => document.id)
    .sort((a, b) => a - b)
}

/**
 * @param {Array<{ id: number, processing_status?: string | null }>} documents
 * @returns {Record<number, { phase: 'done', indexing: object } | { phase: 'failed' } | { phase: 'silent' }>}
 */
export function useIndexingStatuses(documents) {
  return useIndexingStatusControls(documents).statuses
}

/**
 * The statuses of useIndexingStatuses plus the controls described above.
 * @param {Array<{ id: number, processing_status?: string | null }>} documents
 */
export function useIndexingStatusControls(documents) {
  const [entries, setEntries] = useState({})
  const [requests] = useState(() => new Map())

  // The ids of the completed documents, in a form that changes only when that SET changes.
  const completedIds = completedDocumentIds(documents)
  const key = completedIds.join(',')

  // The set changed: entries of documents that are no longer completed are dropped in this very
  // render. (Starting and aborting requests is the effect's job below.)
  const [seenKey, setSeenKey] = useState(key)

  if (seenKey !== key) {
    setSeenKey(key)

    const stillCompleted = new Set(completedIds)
    const kept = {}

    for (const id of Object.keys(entries)) {
      if (stillCompleted.has(Number(id))) {
        kept[id] = entries[id]
      }
    }

    setEntries(kept)
  }

  // Page unmount (and StrictMode's pretend unmount): abort everything and forget it, so a remount
  // asks again instead of waiting for requests that were cancelled.
  useLayoutEffect(
    () => () => {
      for (const controller of requests.values()) {
        controller.abort()
      }

      requests.clear()
    },
    [requests],
  )

  // Retire the requests of documents that are not completed any more, then start one for every
  // completed document that has none. No cleanup on purpose (see the comment at the top).
  useLayoutEffect(() => {
    const wanted = new Set(key === '' ? [] : key.split(',').map(Number))

    for (const [id, controller] of requests) {
      if (!wanted.has(id)) {
        controller.abort()
        requests.delete(id)
      }
    }

    for (const id of wanted) {
      if (!requests.has(id)) {
        startRequest(id, requests, setEntries)
      }
    }
  }, [key, requests])

  // Only completed documents are ever shown, whatever `entries` holds (a second line of defence
  // behind the prune above).
  const shown = {}

  for (const id of completedIds) {
    if (Object.hasOwn(entries, id)) {
      shown[id] = entries[id]
    }
  }

  // The map holds a document exactly while it is completed (the effects above keep it so), so a
  // document that is not in it is not acted on. These functions only touch the id they are given.
  const claim = useCallback(
    (id) => {
      const current = requests.get(id)

      if (current === undefined) {
        return null
      }

      current.abort()

      const ticket = new AbortController()
      requests.set(id, ticket)

      return ticket
    },
    [requests],
  )

  const applyAnswer = useCallback(
    (id, rawIndexing, ticket) => {
      const current = requests.get(id)

      if (current === undefined) {
        return false
      }

      if (ticket === undefined) {
        current.abort()
        requests.set(id, new AbortController())
      } else if (current !== ticket || ticket.signal.aborted) {
        return false
      }

      const indexing = readIndexingStatus(rawIndexing, { documentId: id })
      setEntries((previous) => ({ ...previous, [id]: { phase: 'done', indexing } }))

      return true
    },
    [requests],
  )

  const refresh = useCallback(
    (id) => {
      const current = requests.get(id)

      if (current === undefined) {
        return false
      }

      current.abort()
      startRequest(id, requests, setEntries, { keepOnFailure: true })

      return true
    },
    [requests],
  )

  return { statuses: shown, applyAnswer, refresh, claim }
}
