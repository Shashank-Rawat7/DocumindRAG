import { useCallback, useLayoutEffect, useState } from 'react'

import { requestDocumentIndexing } from './api'
import { describeRequestFailure, readIndexingRequest, UNCONFIRMED_MESSAGE } from './indexingRequest'
import { completedDocumentIds, useIndexingStatusControls } from './useIndexingStatuses'

// The "request indexing" action of the Documents page: the POST /documents/{id}/indexing of each
// completed document, and what it leaves on screen.
//
//   const { statuses, requestStates, requestIndexing } = useIndexingRequests(documents)
//
//   statuses         the entries of useIndexingStatuses, unchanged
//   requestStates    { [documentId]: state } for completed documents that have one. No entry = idle.
//                      { phase: 'sending' }
//                      { phase: 'done', outcome }     the answer was valid and its snapshot is shown
//                      { phase: 'failed', message }   `message` is fixed text from indexingRequest.js
//   requestIndexing  (id) => void; the click handler. Does nothing for a document that is not
//                    completed or that already has a POST in flight.
//
// Nothing here runs by itself: no POST on load, no retry, no polling. The only automatic request is
// the single read (GET) that follows a failed POST whose outcome is unknown, or whose answer says
// the state changed (describeRequestFailure decides). A person's click is the only POST.
//
// ONE POST PER DOCUMENT. `posts` maps a document id to the AbortController of its POST in flight;
// a second click finds the id there and does nothing (checked synchronously, so a double click
// cannot slip in before React disables the button).
//
// WHAT A POST MAY WRITE. Before sending, the click takes the status authority of the document
// (claim): an older GET can no longer write, and anything that takes the authority later (a refresh,
// another answer) makes this POST's answer stale. The answer is applied only if (1) this POST is
// still the registered one and not aborted, and (2) its ticket still holds the authority. A POST
// whose document was deleted, stopped being completed, or whose page was left is aborted by the
// layout effects below, and then neither changes the screen nor shows an error.
//
// WHAT AN ABORT MEANS. Aborting only stops this page waiting. The request may already have reached
// the server, which will go on to queue (and maybe run) the indexing: nothing here claims
// otherwise, and a cancelled POST says nothing about what the server did.
//
// SESSION. request() in api.js ends the session on a 401 by itself. A 401, or an abort that this
// hook did not cause (the session ending), only clears the sending state: nothing is shown.

export function useIndexingRequests(documents) {
  const { statuses, applyAnswer, refresh, claim } = useIndexingStatusControls(documents)
  const [states, setStates] = useState({})
  const [posts] = useState(() => new Map())

  const completedIds = completedDocumentIds(documents)
  const key = completedIds.join(',')

  // The set of completed documents changed: states of documents that are not completed any more are
  // dropped in this very render (the effect below aborts their POSTs).
  const [seenKey, setSeenKey] = useState(key)

  if (seenKey !== key) {
    setSeenKey(key)

    const stillCompleted = new Set(completedIds)
    const kept = {}

    for (const id of Object.keys(states)) {
      if (stillCompleted.has(Number(id))) {
        kept[id] = states[id]
      }
    }

    setStates(kept)
  }

  // Page unmount (and StrictMode's pretend unmount): abort every POST and forget it.
  useLayoutEffect(
    () => () => {
      for (const controller of posts.values()) {
        controller.abort()
      }

      posts.clear()
    },
    [posts],
  )

  // A POST belongs to a completed document: when the document is deleted or stops being completed,
  // its POST is aborted and forgotten. No cleanup on purpose: a cleanup would also run when only
  // another document changes.
  useLayoutEffect(() => {
    const wanted = new Set(key === '' ? [] : key.split(',').map(Number))

    for (const [id, controller] of posts) {
      if (!wanted.has(id)) {
        controller.abort()
        posts.delete(id)
      }
    }
  }, [key, posts])

  const requestIndexing = useCallback(
    (id) => {
      if (posts.has(id)) {
        return
      }

      // null unless the document is completed: the status hook's map holds exactly those.
      const ticket = claim(id)

      if (ticket === null) {
        return
      }

      const controller = new AbortController()
      posts.set(id, controller)
      setStates((previous) => ({ ...previous, [id]: { phase: 'sending' } }))

      const isCurrent = () => posts.get(id) === controller && !controller.signal.aborted

      // Ends this POST: `entry` is the new state, or null for "idle" (nothing to show).
      const finish = (entry) => {
        posts.delete(id)
        setStates((previous) => {
          const next = { ...previous }

          if (entry === null) {
            delete next[id]
          } else {
            next[id] = entry
          }

          return next
        })
      }

      const fail = (failure) => {
        if (failure.silent) {
          finish(null)
          return
        }

        finish({ phase: 'failed', message: failure.message })

        // One read of the status, only for a failure that leaves the state unknown or stale. It is
        // skipped (refresh returns false) if the document is no longer completed.
        if (failure.refresh) {
          refresh(id)
        }
      }

      // Wrapped in a promise so that a throw from the call itself is a failure like any other.
      new Promise((resolve) => {
        resolve(requestDocumentIndexing(id, { signal: controller.signal }))
      }).then(
        (data) => {
          if (!isCurrent()) {
            return
          }

          const read = readIndexingRequest(data, { documentId: id })

          // A body that is not what the server promised says nothing about what it did.
          if (!read.ok) {
            fail({ silent: false, message: UNCONFIRMED_MESSAGE, refresh: true })
            return
          }

          // False if something took the status authority after this click: the newer status
          // speaks, so this answer is not shown at all.
          const applied = applyAnswer(id, data.indexing, ticket)

          finish(applied ? { phase: 'done', outcome: read.outcome } : null)
        },
        (error) => {
          if (!isCurrent()) {
            return
          }

          fail(describeRequestFailure(error))
        },
      )
    },
    [posts, claim, applyAnswer, refresh],
  )

  const shown = {}

  for (const id of completedIds) {
    if (Object.hasOwn(states, id)) {
      shown[id] = states[id]
    }
  }

  return { statuses, requestStates: shown, requestIndexing }
}
