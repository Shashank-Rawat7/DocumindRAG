import { useEffect, useReducer, useRef } from 'react'
import { Link, useParams } from 'react-router-dom'

import { getConversation, listMessages } from './api'
import { isAbortError } from './apiErrors'
import AnswerText from './AnswerText'
import AskForm from './AskForm'
import CitationSource from './CitationSource'
import {
  MESSAGE_PAGE_SIZE,
  createPagedState,
  formatTimestamp,
  pagedReducer,
  parseConversationId,
  reconcileAnswered,
} from './conversationData'
import { useCitationSource } from './useCitationSource'

// One text for every "not yours or not there" case (a foreign conversation, a missing one, a
// deleted one, an id that cannot exist). The backend answers all of them the same way, and the
// page must not tell them apart either.
function ConversationNotFound() {
  return (
    <div>
      <h1>Conversation not found</h1>
      <p>
        <Link to="/conversations">Back to conversations</Link>
      </p>
    </div>
  )
}

function isNotFound(error) {
  return error?.kind === 'not_found'
}

// For a load that belongs to a reload: the generation already makes an older answer harmless.
const ALWAYS_CURRENT = () => true

// `isCurrent` says whether this particular call is still the one that counts. The effect below
// runs twice in a row under StrictMode (and again if it is ever re-run), and both runs start
// with the same generation, so the generation alone cannot tell them apart: an older call whose
// answer arrives last would overwrite the newer one. Each run therefore gets its own flag, which
// the effect's cleanup turns off.
async function loadFirstPage(dispatch, generation, conversationId, isCurrent) {
  // The conversation and its first messages are asked for together. One more message than is
  // shown tells whether a next page exists. Both requests are waited for to the end, so what the
  // page shows never depends on which of them failed first.
  const [conversation, messages] = await Promise.allSettled([
    getConversation(conversationId),
    listMessages(conversationId, 0, MESSAGE_PAGE_SIZE + 1),
  ])

  if (!isCurrent()) {
    return
  }

  if (conversation.status === 'fulfilled' && messages.status === 'fulfilled') {
    dispatch({
      type: 'first_page_loaded',
      generation,
      received: messages.value,
      pageSize: MESSAGE_PAGE_SIZE,
      meta: conversation.value,
    })
    return
  }

  const errors = [conversation, messages]
    .filter((result) => result.status === 'rejected')
    .map((result) => result.reason)

  // A 404 from either request is the answer, whatever the other one did: the backend gives a
  // missing and a foreign conversation the same 404 on both endpoints.
  const missing = errors.find(isNotFound)

  if (missing) {
    dispatch({ type: 'failed', generation, message: missing.message, notFound: true })
    return
  }

  // Cancelled on purpose (the session ended): not a failure to show.
  if (errors.some(isAbortError)) {
    return
  }

  dispatch({ type: 'failed', generation, message: errors[0].message, notFound: false })
}

async function loadMore(dispatch, generation, conversationId, offset, onNotFound) {
  try {
    const received = await listMessages(conversationId, offset, MESSAGE_PAGE_SIZE + 1)

    dispatch({ type: 'more_loaded', generation, received, pageSize: MESSAGE_PAGE_SIZE, offset })
  } catch (err) {
    if (isAbortError(err)) {
      dispatch({ type: 'more_aborted', generation })
      return
    }

    // The conversation is gone: the page is about to show the neutral not-found view, so what hangs
    // on it (an open source and its request) is ended first.
    if (isNotFound(err)) {
      onNotFound()
    }

    dispatch({ type: 'failed', generation, message: err.message, notFound: isNotFound(err) })
  }
}

function roleLabel(role) {
  if (role === 'user') {
    return 'You'
  }

  return role === 'assistant' ? 'Assistant' : String(role)
}

// The state (loading, pages, errors) of ONE conversation. It is rendered with a `key` of the
// conversation id (see ConversationDetail below), so another id is another instance with fresh
// state, and answers still on their way for the old id can only reach the old instance.
function ConversationView({ conversationId }) {
  const [state, dispatch] = useReducer(pagedReducer, 0, createPagedState)
  const generationRef = useRef(0)
  const moreInFlightRef = useRef(false)

  // The one source passage that is open on this conversation. A different conversation is a
  // different instance of this view (see the key below), so it can never carry this one over.
  const citation = useCitationSource(conversationId)
  const { reset: resetCitation } = citation

  // The state as of the last render, for an answer that arrives later: its handler must judge the
  // pair against what is on screen NOW, not against the render that sent the question.
  const stateRef = useRef(state)

  useEffect(() => {
    stateRef.current = state
  })

  useEffect(() => {
    let current = true

    loadFirstPage(dispatch, 0, conversationId, () => current)

    return () => {
      // This run is over (the page was left, or React replays the effect): its answer is obsolete.
      current = false
    }
  }, [conversationId])

  const handleReload = () => {
    // The messages are about to be replaced: whatever source is open (and its request) goes first.
    resetCitation()
    generationRef.current += 1
    moreInFlightRef.current = false
    const generation = generationRef.current

    dispatch({ type: 'reload', generation })
    loadFirstPage(dispatch, generation, conversationId, ALWAYS_CURRENT)
  }

  const handleLoadMore = () => {
    if (moreInFlightRef.current || state.status !== 'ready' || !state.hasMore) {
      return
    }

    moreInFlightRef.current = true
    const generation = generationRef.current

    dispatch({ type: 'more_requested', generation })

    // Only the current generation counts: after a reload an older answer is ignored by the reducer,
    // so it must not close a source that was opened since.
    const handleMoreNotFound = () => {
      if (generationRef.current === generation) {
        resetCitation()
      }
    }

    loadMore(dispatch, generation, conversationId, state.nextOffset, handleMoreNotFound).finally(() => {
      if (generationRef.current === generation) {
        moreInFlightRef.current = false
      }
    })
  }

  // A question was answered and stored. The whole pair is checked against what is on screen
  // (reconcileAnswered): a valid pair that follows the last message is added; anything else, or a
  // page that is not showing the end of the conversation, loads the stored messages again.
  const handleAnswered = (response, sentQuestion) => {
    const current = stateRef.current
    const verdict = reconcileAnswered(current, response, conversationId, sentQuestion)

    if (verdict === 'append') {
      dispatch({
        type: 'answer_appended',
        generation: generationRef.current,
        messages: [response.user_message, response.assistant_message],
      })
    } else if (verdict === 'reload') {
      handleReload()
    }
  }

  // The server says the conversation is gone: same neutral page as for a conversation never there.
  // The page stays mounted (so does the citation hook): its open source and request end here.
  const handleAskNotFound = () => {
    resetCitation()
    dispatch({ type: 'not_found', generation: generationRef.current })
  }

  if (state.status === 'not_found') {
    return <ConversationNotFound />
  }

  // The panel of the open citation, rendered by AnswerText under the answer that cited it. It is
  // given no id: AnswerText wraps it in the element that the buttons' aria-controls names. The key
  // is the citation, so another citation is a new panel (which is what moves focus to its heading).
  const renderSource = () => (
    <CitationSource
      key={`${citation.selection?.messageId}-${citation.selection?.ordinal}`}
      marker={citation.selection?.marker}
      status={citation.status}
      source={citation.source}
      failure={citation.failure}
      onClose={citation.close}
      onRetry={citation.retry}
    />
  )

  return (
    <div>
      <p>
        <Link to="/conversations">Back to conversations</Link>
      </p>

      {state.status === 'loading' && <p>Loading conversation...</p>}

      {state.status === 'error' && (
        <div>
          <p>{state.error}</p>
          <button type="button" onClick={handleReload}>
            Reload
          </button>
        </div>
      )}

      {state.status === 'ready' && (
        <div>
          <h1>Conversation #{conversationId}</h1>
          <p>
            Started {formatTimestamp(state.meta?.created_at)}, updated{' '}
            {formatTimestamp(state.meta?.updated_at)}
          </p>

          {state.items.length === 0 && <p>No messages yet.</p>}

          {state.items.map((message) => (
            <div key={message.id}>
              <p>
                <strong>{roleLabel(message.role)}</strong>{' '}
                <small>{formatTimestamp(message.created_at)}</small>
              </p>

              {/* Plain text (React escapes it, so HTML in a message is shown as typed). In an
                  assistant answer the citation markers are buttons and the citations are listed;
                  a source passage is requested only when one of them is chosen. The whole
                  message, citations included, is kept in state untouched. */}
              <AnswerText
                message={message}
                onOpenCitation={citation.open}
                selectedOrdinal={
                  citation.selection?.messageId === message.id ? citation.selection.ordinal : null
                }
                renderSource={renderSource}
              />
            </div>
          ))}

          {state.moreError && <p>{state.moreError}</p>}

          {state.hasMore && (
            <button type="button" onClick={handleLoadMore} disabled={state.loadingMore}>
              {state.loadingMore ? 'Loading...' : 'Load more messages'}
            </button>
          )}

          <button type="button" onClick={handleReload}>
            Reload
          </button>
        </div>
      )}

      {/* Always mounted (only hidden while there is nothing to ask into), so that a reload or a
          failed load does not throw away what the user has typed or the key of a request that is
          still unresolved. */}
      <div hidden={state.status !== 'ready'}>
        <AskForm
          conversationId={conversationId}
          onAnswered={handleAnswered}
          onNotFound={handleAskNotFound}
        />
      </div>
    </div>
  )
}

// The route element. The id is read from the URL and checked first: an id that cannot exist
// makes no request at all. The view is keyed by the id, so going from /conversations/12 to
// /conversations/13 is a new component instance, not an update of the old one.
function ConversationDetail() {
  const { conversationId } = useParams()
  const id = parseConversationId(conversationId)

  if (id === null) {
    return <ConversationNotFound />
  }

  return <ConversationView key={id} conversationId={id} />
}

export default ConversationDetail
