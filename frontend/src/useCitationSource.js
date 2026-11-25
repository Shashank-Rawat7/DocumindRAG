import { useCallback, useLayoutEffect, useRef, useState } from 'react'

import { getCitationSpan } from './api'
import { readCitationSpan } from './citationText'
import { describeSpanFailure } from './conversationData'

// The one source passage that is open on a conversation page, and the request that fetches it.
//
// It owns four things and nothing else: which citation is selected, the state of its request
// (loading, ready or failed), the request itself (its AbortController), and which request is the
// current one. What is shown is CitationSource.jsx's job; where the buttons are is AnswerText's.
//
//   const { selection, status, source, failure, open, retry, close, reset } =
//     useCitationSource(conversationId)
//
//   selection  null, or { conversationId, messageId, ordinal, marker } of the open citation
//   status     'idle' (nothing open) | 'loading' | 'ready' | 'error'
//   source     for 'ready': { filename, pages, text } (what readCitationSpan returns)
//   failure    for 'error': { outcome, message } (what describeSpanFailure returns)
//   open(citation, trigger)  opens { messageId, ordinal, marker }; `trigger` is the element that
//                            was used, kept only to give it focus back when the panel is closed
//   retry()    asks again for the open citation after a failure
//   close()    the user closes the panel: cancels the request, gives focus back to the trigger
//   reset()    the page closes it (a reload): cancels the request, moves no focus
//
// Rules, each of which the tests pin down:
//  - The request takes the citation's ORDINAL (never its marker) and the message id.
//  - One request is current at a time. Opening another citation, closing, resetting, leaving the
//    conversation and unmounting each cancel it, and an answer that still arrives for a request
//    that is no longer the current one is ignored, so a late answer can never replace what is
//    selected now.
//  - Moving to another conversation closes whatever is open: the request is cancelled, the trigger
//    forgotten and the selection cleared, so going back to the first conversation finds nothing
//    open, and opening a citation there again is a new request.
//  - Opening the citation that is already open does nothing: no request, no change, no focus move.
//    Only retry() asks again, and only after a failure, for the very same conversation, message and
//    ordinal as before. It never sends a new question.
//  - Nothing is cached, fetched ahead or retried by itself, and no time limit is added. Opening a
//    citation again after closing it fetches and verifies it again against the stored document.
//  - A successful body is accepted only after readCitationSpan has checked it; any other body is an
//    unexpected failure. Every failure is shown through describeSpanFailure, never as the error's
//    own text.

const IDLE = { selection: null, status: 'idle', source: null, failure: null }

const isPositiveInteger = (value) => Number.isInteger(value) && value > 0

/**
 * @param {number} conversationId  the conversation the page shows
 */
export function useCitationSource(conversationId) {
  const [state, setState] = useState(IDLE)

  // Moving this hook to another conversation drops the open citation: it belongs to the old one and
  // must not come back if the page returns to it. The state is reset during the render that first
  // sees the new id (React's own pattern for state that depends on a prop), so no render ever shows
  // the old selection with the new conversation. What the handlers read from refs is cleared by
  // the effect below.
  const [ownerId, setOwnerId] = useState(conversationId)

  if (ownerId !== conversationId) {
    setOwnerId(conversationId)
    setState(IDLE)
  }

  // The latest state, for the handlers below (an event handler must judge the state as it is now,
  // not as of the render that created it). Only the handlers and `commit` touch it.
  const stateRef = useRef(IDLE)
  const controllerRef = useRef(null)
  const requestIdRef = useRef(0)
  const triggerRef = useRef(null)

  const commit = useCallback((next) => {
    stateRef.current = next
    setState(next)
  }, [])

  // Ends the current request, if any: its answer, whenever it comes, is now stale. This is all
  // done in one synchronous step, before any answer or the rejection that the abort itself causes
  // can be handled, so none of them can pass for the current request.
  const cancelRequest = useCallback(() => {
    requestIdRef.current += 1
    controllerRef.current?.abort()
    controllerRef.current = null
  }, [])

  // Starts the request for `selection` and makes it the current one.
  const start = useCallback(
    (selection) => {
      cancelRequest()

      const requestId = requestIdRef.current
      const controller = new AbortController()
      const isCurrent = () => requestIdRef.current === requestId

      controllerRef.current = controller
      commit({ selection, status: 'loading', source: null, failure: null })

      // Wrapped in a promise so that a throw from the call itself is a failure like any other.
      new Promise((resolve) => {
        resolve(
          getCitationSpan(selection.conversationId, selection.messageId, selection.ordinal, {
            signal: controller.signal,
          }),
        )
      }).then(
        (data) => {
          if (!isCurrent()) {
            return
          }

          controllerRef.current = null

          const source = readCitationSpan(data, {
            ordinal: selection.ordinal,
            marker: selection.marker,
          })

          if (source === null) {
            commit({ selection, status: 'error', source: null, failure: describeSpanFailure(null) })
          } else {
            commit({ selection, status: 'ready', source, failure: null })
          }
        },
        (error) => {
          if (!isCurrent()) {
            return
          }

          controllerRef.current = null

          const failure = describeSpanFailure(error)

          if (failure.outcome === 'cancelled') {
            // Cancelled although this hook did not do it: the session ended. There is nothing to
            // show and nothing to retry, so the panel just goes away (and focus is left alone).
            triggerRef.current = null
            commit(IDLE)
            return
          }

          commit({ selection, status: 'error', source: null, failure })
        },
      )
    },
    [cancelRequest, commit],
  )

  const open = useCallback(
    (citation, trigger = null) => {
      const { messageId, ordinal, marker } = citation ?? {}

      if (
        !isPositiveInteger(conversationId) ||
        !isPositiveInteger(messageId) ||
        !isPositiveInteger(ordinal) ||
        !isPositiveInteger(marker)
      ) {
        return
      }

      const current = stateRef.current.selection

      if (
        current !== null &&
        current.conversationId === conversationId &&
        current.messageId === messageId &&
        current.ordinal === ordinal
      ) {
        return // already open: nothing to do (and the trigger that opened it is kept)
      }

      triggerRef.current = typeof trigger?.focus === 'function' ? trigger : null
      start({ conversationId, messageId, ordinal, marker })
    },
    [conversationId, start],
  )

  const retry = useCallback(() => {
    const { selection, status } = stateRef.current

    // Only after a failure of the citation that is open on this conversation.
    if (selection === null || status !== 'error' || selection.conversationId !== conversationId) {
      return
    }

    start(selection)
  }, [conversationId, start])

  const reset = useCallback(() => {
    cancelRequest()
    triggerRef.current = null

    if (stateRef.current !== IDLE) {
      commit(IDLE)
    }
  }, [cancelRequest, commit])

  const close = useCallback(() => {
    if (stateRef.current.selection === null) {
      return
    }

    const trigger = triggerRef.current

    cancelRequest()
    triggerRef.current = null
    commit(IDLE)

    // Only an element that is still in the page: a trigger that was removed since (a reload, say)
    // is not focused.
    if (trigger?.isConnected) {
      trigger.focus()
    }
  }, [cancelRequest, commit])

  // Runs when the conversation changes and when the hook unmounts: ends the request (its answer is
  // now stale), forgets the trigger (it belongs to the old page) and clears the selection that the
  // handlers read. It changes no React state, so unmounting causes no update. It is a layout effect
  // so that this happens in the same step as the render that shows the new conversation, with no
  // moment in between in which an answer could still be accepted for the old one.
  useLayoutEffect(
    () => () => {
      cancelRequest()
      triggerRef.current = null
      stateRef.current = IDLE
    },
    [conversationId, cancelRequest],
  )

  // A selection that belongs to another conversation is never shown, whatever happens (this stays
  // as a second guard behind the reset above).
  const view =
    state.selection !== null && state.selection.conversationId === conversationId ? state : IDLE

  return {
    selection: view.selection,
    status: view.status,
    source: view.source,
    failure: view.failure,
    open,
    retry,
    close,
    reset,
  }
}
