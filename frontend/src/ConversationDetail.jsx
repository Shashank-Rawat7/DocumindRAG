import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useReducer,
  useRef,
  useState,
  useSyncExternalStore,
} from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'

import { deleteConversation, getConversation, listMessages } from './api'
import { isAbortError } from './apiErrors'
import AnswerText from './AnswerText'
import AskForm from './AskForm'
import { clearDraft, ownerOf } from './askDraft'
import CitationSource from './CitationSource'
import {
  MESSAGE_PAGE_SIZE,
  createPagedState,
  formatTimestamp,
  loadMessageHistory,
  pagedReducer,
  parseConversationId,
  reconcileAnswered,
} from './conversationData'
import { readPendingAsk, usePendingAsk } from './pendingAsks'
import { getToken } from './session'
import { useCitationSource } from './useCitationSource'

// One text for every "not yours or not there" case (a foreign conversation, a missing one, a
// deleted one, an id that cannot exist). The backend answers all of them the same way, and the
// page must not tell them apart either.
function ConversationNotFound() {
  return (
    <div className="page state-page">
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

// The deletions that are on their way, by conversation id. Kept outside the view: leaving a
// conversation and coming back makes a new view, which has to know about a deletion still running.
const pendingDeletions = new Map()
const deletionSubscribers = new Set()

function subscribeDeletions(subscriber) {
  deletionSubscribers.add(subscriber)

  return () => {
    deletionSubscribers.delete(subscriber)
  }
}

function notifyDeletions() {
  for (const subscriber of [...deletionSubscribers]) {
    subscriber()
  }
}

// Sends the deletion and tracks it until it is over. Resolves with false when the conversation was
// deleted now and with true when it was already gone (404); any other failure rejects.
function startDeletion(conversationId) {
  const deletion = deleteConversation(conversationId)
    .then(
      () => false,
      (err) => {
        if (isNotFound(err)) {
          return true
        }

        throw err
      },
    )
    .finally(() => {
      pendingDeletions.delete(conversationId)
      notifyDeletions()
    })

  pendingDeletions.set(conversationId, deletion)
  notifyDeletions()

  return deletion
}

// The fieldset around the question box is there only to disable it: it must not change how the
// box looks or how wide it can be.
const PLAIN_FIELDSET = { border: 0, margin: 0, padding: 0, minInlineSize: 0 }

// How far (in pixels) below the window the end of the messages may be for the reader to still
// count as following the newest ones.
const FOLLOW_DISTANCE = 120

// False when the reader has scrolled up, away from the end of the messages.
function isFollowing(endOfMessages) {
  if (endOfMessages === null) {
    return true
  }

  return endOfMessages.getBoundingClientRect().top <= window.innerHeight + FOLLOW_DISTANCE
}

// Whether the stored messages already hold the question that is waiting for its answer: the server
// saves a question together with its answer, so a reload can bring both before the response to
// the request arrives. Only a message newer than those on screen at sending time counts, so
// asking an earlier question again still shows it as waiting.
function isStored(messages, pending) {
  return messages.some(
    (message) =>
      message.role === 'user' && message.seq > pending.afterSeq && message.content === pending.question,
  )
}

// `isCurrent` says whether this particular call is still the one that counts: once it says no, no
// further page is requested and nothing is shown. The effect below runs twice in a row under
// StrictMode (and again if it is ever re-run), and both runs start with the same generation, so
// the generation alone cannot tell them apart: an older call whose answer arrives last would
// overwrite the newer one. Each run therefore gets its own flag, which the effect's cleanup
// turns off.
// `onLoaded` runs just before a loaded history is shown (while the page still shows what it showed
// before), and `onNotFound` just before the page learns that the conversation is gone.
async function loadFirstPage(dispatch, generation, conversationId, isCurrent, { onLoaded, onNotFound }) {
  // The conversation and its message history are asked for together; the history itself is read
  // page by page. Both are waited for to the end, so what the page shows never depends on which of
  // them failed first, and no part of a history is shown before all of it has arrived.
  const [conversation, history] = await Promise.allSettled([
    getConversation(conversationId),
    loadMessageHistory(
      (skip, limit) => listMessages(conversationId, skip, limit),
      isCurrent,
    ),
  ])

  if (!isCurrent()) {
    return
  }

  if (conversation.status === 'fulfilled' && history.status === 'fulfilled') {
    // (history.value is null only for an obsolete load, which has already returned above.)
    onLoaded()
    dispatch({
      type: 'history_loaded',
      generation,
      ...history.value,
      meta: conversation.value,
    })
    return
  }

  const errors = [conversation, history]
    .filter((result) => result.status === 'rejected')
    .map((result) => result.reason)

  // A 404 from either request is the answer, whatever the other one did: the backend gives a
  // missing and a foreign conversation the same 404 on both endpoints.
  const missing = errors.find(isNotFound)

  if (missing) {
    onNotFound()
    dispatch({ type: 'failed', generation, message: missing.message, notFound: true })
    return
  }

  // Cancelled on purpose (the session ended): not a failure to show.
  if (errors.some(isAbortError)) {
    dispatch({ type: 'refresh_aborted', generation })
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
  // pair against what is on screen NOW, not against the render that sent the question. A layout
  // effect, so that it is current before the question box (a child) hands over a result that was
  // waiting for this page to be ready.
  const stateRef = useRef(state)

  useLayoutEffect(() => {
    stateRef.current = state
  })

  // The question that was sent and whose result this page has not taken yet, or null. It is kept
  // apart from the stored messages, so reloading them cannot lose it, and outside this page, so
  // leaving cannot either.
  const [owner] = useState(() => ownerOf(getToken()))
  const pending = usePendingAsk(conversationId, owner)

  // Scrolling. Whoever is about to change the messages decides, while the old ones are still on
  // screen, whether the page should then move to the newest; the layout effect below does it once.
  const followRef = useRef(false)
  const endOfMessagesRef = useRef(null)
  const bottomRef = useRef(null)

  // For a loaded history: the first one shown is always followed; a reloaded one only if the
  // reader is at the end of the messages when it arrives.
  const decideFollow = useCallback(() => {
    followRef.current =
      stateRef.current.status !== 'ready' || isFollowing(endOfMessagesRef.current)
  }, [])

  useLayoutEffect(() => {
    if (followRef.current && state.status === 'ready') {
      followRef.current = false
      // (Optional call: not every environment implements scrolling.)
      bottomRef.current?.scrollIntoView?.({ block: 'end' })
    }
  }, [state.status, state.items, pending])

  // False once the view is gone, so that a load started by a reload stops asking for pages.
  const aliveRef = useRef(true)

  useEffect(() => {
    aliveRef.current = true

    return () => {
      aliveRef.current = false
    }
  }, [])

  useEffect(() => {
    let current = true
    // The generation this run starts in: a later reload makes this run's load obsolete.
    const generation = generationRef.current

    loadFirstPage(
      dispatch,
      generation,
      conversationId,
      () => current && generationRef.current === generation,
      { onLoaded: decideFollow, onNotFound: resetCitation },
    )

    return () => {
      // This run is over (the page was left, or React replays the effect): its answer is obsolete.
      current = false
    }
  }, [conversationId, decideFollow, resetCitation])

  // Starts loading the stored messages again; whatever was loading before is now obsolete.
  const startReload = () => {
    generationRef.current += 1
    moreInFlightRef.current = false
    const generation = generationRef.current

    // Messages already on screen stay there until the new history has arrived.
    dispatch({ type: 'refresh', generation })
    loadFirstPage(
      dispatch,
      generation,
      conversationId,
      () => aliveRef.current && generationRef.current === generation,
      {
        onLoaded: decideFollow,
        // A source may have been opened while the messages were still on screen.
        onNotFound: resetCitation,
      },
    )
  }

  // Deleting this conversation. It is not offered while a question is waiting for its answer. (A
  // finished result that the page has not taken yet does not count.)
  const navigate = useNavigate()
  const deleting = useSyncExternalStore(subscribeDeletions, () =>
    pendingDeletions.has(conversationId),
  )
  const [deleteError, setDeleteError] = useState('')
  const awaitingAnswer = pending !== null && pending.outcome === null

  const handleDelete = async () => {
    // Both registries are asked, not the rendered state: a deletion started, or a question sent, a
    // moment ago (before the page has rendered again) still blocks this one.
    if (
      pendingDeletions.has(conversationId) ||
      readPendingAsk(conversationId, owner)?.outcome === null
    ) {
      return
    }

    if (
      !window.confirm(
        `Delete conversation #${conversationId}? Its messages will be permanently deleted.`,
      )
    ) {
      return
    }

    setDeleteError('')

    let alreadyGone

    try {
      alreadyGone = await startDeletion(conversationId)
    } catch (err) {
      // An abort is deliberate (the session ended): not a failure to show.
      if (aliveRef.current && !isAbortError(err)) {
        setDeleteError(err.message)
      }
      return
    }

    // The conversation is gone, so its unsent question goes too, even if the reader has left. Only
    // this conversation's draft is removed.
    clearDraft(conversationId)

    // A reader who has already moved on is not moved again.
    if (aliveRef.current) {
      // "replace": Back must not return to the entry of a conversation that no longer exists.
      // After a 404 the list is told, so that it can say why the reader is there. (A deletion that
      // succeeded needs no explanation.)
      navigate('/conversations', {
        replace: true,
        state: alreadyGone ? { conversationMissing: true } : null,
      })
    }
  }

  // No question is sent while this conversation is being deleted. The question box asks this in
  // its submit handler.
  const canAsk = () => !pendingDeletions.has(conversationId)

  // The same rule, applied before the box is reached: the disabled fieldset below covers the
  // controls once the page has rendered again, and these handlers run before the box's own
  // handlers, which also covers the moment before that.
  const blockWhileDeleting = (event) => {
    if (pendingDeletions.has(conversationId)) {
      event.preventDefault()
      event.stopPropagation()
    }
  }

  // Of the keys only the one that sends (Ctrl or Cmd with Enter) matters.
  const blockSendKeyWhileDeleting = (event) => {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
      blockWhileDeleting(event)
    }
  }

  // The Reload button.
  const handleReload = () => {
    // The messages are about to be replaced: whatever source is open (and its request) goes first.
    resetCitation()
    startReload()
  }

  const handleLoadMore = () => {
    if (moreInFlightRef.current || state.status !== 'ready' || !state.hasMore || state.refreshing) {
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
      followRef.current = isFollowing(endOfMessagesRef.current)
      dispatch({
        type: 'answer_appended',
        generation: generationRef.current,
        messages: [response.user_message, response.assistant_message],
      })

      // A reload that is on its way may have read the messages before this answer was stored, and
      // would then remove it again: it is replaced by a new one.
      // (An open source stays open: stored messages do not change.)
      if (current.refreshing) {
        startReload()
      }
    } else if (verdict === 'reload') {
      handleReload()
    }
  }

  // The question box reports the question it is about to send, and null once it has the result.
  const handlePendingChange = (question) => {
    if (question !== null) {
      // The reader has just sent it, so the page moves to it.
      followRef.current = true
    }
  }

  // Asked by the question box when it sends: only a stored message after this one can be the
  // question it is sending.
  const lastShownSeq = () => stateRef.current.items.at(-1)?.seq ?? 0

  // The server says the conversation is gone: same neutral page as for a conversation never there.
  // The page stays mounted (so does the citation hook): its open source and request end here.
  const handleAskNotFound = useCallback(() => {
    resetCitation()
    dispatch({ type: 'not_found', generation: generationRef.current })
    // A reload may still be reading pages: it is now obsolete, and must not bring the page back.
    generationRef.current += 1
  }, [resetCitation])

  // A view opened while this conversation was already being deleted (the reader left and came
  // back). If the deletion succeeds, what it shows is gone: it says so, and moves nobody. If it
  // fails there is nothing to do; the controls are enabled again by themselves.
  const [deletionAtOpen] = useState(() => pendingDeletions.get(conversationId) ?? null)

  useEffect(() => {
    if (deletionAtOpen === null) {
      return undefined
    }

    let current = true

    deletionAtOpen.then(
      () => {
        if (current) {
          handleAskNotFound()
        }
      },
      () => {},
    )

    return () => {
      current = false
    }
  }, [deletionAtOpen, handleAskNotFound])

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

  const showPending = pending !== null && state.status === 'ready' && !isStored(state.items, pending)

  return (
    <div className="page chat">
      <p className="back-link">
        <Link to="/conversations">Back to conversations</Link>
      </p>

      {state.status === 'loading' && <p>Loading conversation...</p>}

      {state.status === 'error' && (
        <div className="stack">
          <p>{state.error}</p>
          <button type="button" onClick={handleReload}>
            Reload
          </button>
        </div>
      )}

      {state.status === 'ready' && (
        <div className="messages">
          <div className="chat-header">
            <h1>Conversation #{conversationId}</h1>
            <p>
              Started {formatTimestamp(state.meta?.created_at)}, updated{' '}
              {formatTimestamp(state.meta?.updated_at)}
            </p>

            <button
              type="button"
              className="button-danger"
              aria-label={`${deleting ? 'Deleting' : 'Delete'} conversation #${conversationId}`}
              onClick={handleDelete}
              disabled={deleting || awaitingAnswer}
            >
              {deleting ? 'Deleting...' : 'Delete conversation'}
            </button>
            {deleteError && <p role="alert">{deleteError}</p>}
          </div>

          {state.items.length === 0 && !showPending && <p>No messages yet.</p>}

          {state.items.map((message) => (
            <div
              key={message.id}
              className={`message message--${message.role === 'user' ? 'user' : 'assistant'}`}
            >
              <p className="message-meta">
                <strong>{roleLabel(message.role)}</strong>{' '}
                <small>{formatTimestamp(message.created_at)}</small>
                {/* The server records "general" when no document text was sent to the model.
                    The label comes from that record only, never from the answer's text. */}
                {message.role === 'assistant' && message.attribution?.source === 'general' && (
                  <>
                    {' '}
                    <span className="badge">General Knowledge</span>
                  </>
                )}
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
            <p>
              Showing the first {state.items.length} messages. Newer messages are not loaded yet.
            </p>
          )}

          {state.hasMore && (
            <button
              type="button"
              onClick={handleLoadMore}
              disabled={state.loadingMore || state.refreshing}
            >
              {state.loadingMore ? 'Loading...' : 'Load more messages'}
            </button>
          )}

          {showPending && (
            <div className="message message--user message--pending" data-pending-question="">
              <p className="message-meta">
                <strong>{roleLabel('user')}</strong> <small>Waiting for an answer</small>
              </p>
              <p style={{ whiteSpace: 'pre-wrap' }}>{pending.question}</p>
            </div>
          )}

          <div ref={endOfMessagesRef} />

          {state.refreshing && <p role="status">Reloading the conversation...</p>}

          {state.refreshError && (
            <p role="alert">
              Could not reload the conversation. {state.refreshError} The messages shown may be out
              of date.
            </p>
          )}

          <button type="button" onClick={handleReload}>
            Reload
          </button>
        </div>
      )}

      {/* Always mounted (only hidden while there is nothing to ask into), so that a reload or a
          failed load does not throw away what the user has typed or the key of a request that is
          still unresolved. */}
      <div
        className="composer"
        hidden={state.status !== 'ready'}
        onSubmitCapture={blockWhileDeleting}
        onClickCapture={blockWhileDeleting}
        onKeyDownCapture={blockSendKeyWhileDeleting}
      >
        <fieldset disabled={deleting} style={PLAIN_FIELDSET}>
          <AskForm
            conversationId={conversationId}
            onAnswered={handleAnswered}
            onNotFound={handleAskNotFound}
            onPendingChange={handlePendingChange}
            getAfterSeq={lastShownSeq}
            canSubmit={canAsk}
            ready={state.status === 'ready'}
          />
        </fieldset>
      </div>

      <div ref={bottomRef} />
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
