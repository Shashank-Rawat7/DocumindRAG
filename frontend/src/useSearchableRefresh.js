import { useEffect, useRef } from 'react'

import { getDocument } from './api'
import { expectedSearchable, terminalIndexingKey } from './documentReadiness'

// Keeps `searchable` fresh on the Documents page without polling.
//
//   useSearchableRefresh(documents, indexingStatuses, setDocuments)
//
// The row's `searchable` comes from the list or from an earlier response, so it goes stale when
// indexing finishes afterwards. This reads the same facts useIndexingStatuses already holds. When a
// document's status has reached a TERMINAL outcome (indexed or failed) and the row's boolean
// `searchable` disagrees with what that outcome implies (expectedSearchable), it asks for that ONE
// document (GET /documents/{id}) and copies only `searchable` into the row. Nothing else is
// copied, so an edit saved meanwhile is never overwritten. The list is never re-read.
//
// NO REPEATS. `handled` maps a document id to the terminal outcome (terminalIndexingKey) it has
// already asked about, recorded BEFORE the request is sent. The effect runs on every render, but a
// known outcome is skipped, so the same transition costs exactly one GET, a response that still
// disagrees cannot start a loop, and a failed request is not retried. A new attempt or publication
// is a new key, so a later transition is asked about once as well. Ids that left the page are
// forgotten.
//
// NO RACE WITH INDEXING. The status shown here is a read of what indexing has already committed,
// and the document is read after it, so it cannot be older than the status that triggered it.
//
// SAFE BY DEFAULT. A row without a boolean `searchable` is skipped (nothing to compare). Errors
// are ignored: the badge simply stays as it was, and a 401 is already handled by api.js. An answer
// that arrives after the page unmounted, or for another document, is dropped.
//
// NO STALE WRITES. Each request remembers the outcome key it was sent for and is applied only while
// `handled` still holds that key for the document. If a newer outcome has been asked about since,
// or the document left the page, the older answer is discarded, so it cannot overwrite the newer
// `searchable`.

export function useSearchableRefresh(documents, statuses, setDocuments) {
  const handled = useRef(new Map())
  const mounted = useRef(false)

  useEffect(() => {
    mounted.current = true

    return () => {
      mounted.current = false
    }
  }, [])

  useEffect(() => {
    const present = new Set(documents.map((document) => document.id))

    for (const id of handled.current.keys()) {
      if (!present.has(id)) {
        handled.current.delete(id)
      }
    }

    for (const document of documents) {
      const id = document.id
      const entry = Object.hasOwn(statuses, id) ? statuses[id] : undefined

      if (typeof document.searchable !== 'boolean' || entry?.phase !== 'done') {
        continue
      }

      const key = terminalIndexingKey(entry.indexing)

      if (key === null || handled.current.get(id) === key) {
        continue
      }

      if (expectedSearchable(entry.indexing) === document.searchable) {
        continue
      }

      handled.current.set(id, key)

      // Wrapped in a promise so that a throw from the call itself is a failure like any other.
      new Promise((resolve) => {
        resolve(getDocument(id))
      }).then(
        (fresh) => {
          if (
            !mounted.current ||
            handled.current.get(id) !== key ||
            fresh?.id !== id ||
            typeof fresh.searchable !== 'boolean'
          ) {
            return
          }

          setDocuments((previous) =>
            previous.map((row) =>
              row.id === id && row.searchable !== fresh.searchable
                ? { ...row, searchable: fresh.searchable }
                : row,
            ),
          )
        },
        () => {},
      )
    }
  }, [documents, statuses, setDocuments])
}
