import { useEffect, useReducer, useRef, useState } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'

import { deleteConversation, listConversations } from './api'
import { isAbortError } from './apiErrors'
import {
  CONVERSATION_PAGE_SIZE,
  createPagedState,
  formatTimestamp,
  pagedReducer,
} from './conversationData'

// Both loaders live outside the component so an effect can use them without depending on
// anything that changes between renders. Each ends in exactly one dispatch (or none, for a
// cancelled or obsolete request), tagged with the generation it started in.

// For a load that belongs to a reload: the generation already makes an older answer harmless.
const ALWAYS_CURRENT = () => true

// `isCurrent` says whether this particular call is still the one that counts. The effect below
// runs twice in a row under StrictMode (and again if it is ever re-run), and both runs start
// with the same generation, so the generation alone cannot tell them apart: an older call whose
// answer arrives last would overwrite the newer one. Each run therefore gets its own flag, which
// the effect's cleanup turns off.
async function loadFirstPage(dispatch, generation, isCurrent) {
  try {
    // One more than is shown: the extra item only tells whether a next page exists.
    const received = await listConversations(0, CONVERSATION_PAGE_SIZE + 1)

    if (!isCurrent()) {
      return
    }

    dispatch({ type: 'first_page_loaded', generation, received, pageSize: CONVERSATION_PAGE_SIZE })
  } catch (err) {
    // Cancelled on purpose (the session ended): not a failure to show.
    if (isAbortError(err) || !isCurrent()) {
      return
    }

    dispatch({ type: 'failed', generation, message: err.message, notFound: false })
  }
}

async function loadMore(dispatch, generation, offset) {
  try {
    const received = await listConversations(offset, CONVERSATION_PAGE_SIZE + 1)

    dispatch({
      type: 'more_loaded',
      generation,
      received,
      pageSize: CONVERSATION_PAGE_SIZE,
      offset,
    })
  } catch (err) {
    if (isAbortError(err)) {
      dispatch({ type: 'more_aborted', generation })
      return
    }

    dispatch({ type: 'failed', generation, message: err.message, notFound: false })
  }
}

// Said when a deletion finds the conversation already gone: here, or on the conversation's own
// page, which then sends the reader to this list with `conversationMissing` in the history state.
const MISSING_MESSAGE = 'This conversation no longer exists.'

// The user's conversations, newest activity first (the order the server sends). Each can be
// deleted; the list is then read again from the first page.
function Conversations() {
  const [state, dispatch] = useReducer(pagedReducer, 0, createPagedState)

  // The newest generation handed out. A reload starts a new one; answers of older ones are
  // ignored by the reducer.
  const generationRef = useRef(0)

  // Set from the moment "Load more" is clicked until its answer arrives, so a second click before
  // the page has re-rendered cannot start a second request.
  const moreInFlightRef = useRef(false)

  // The id of the conversation being deleted, or null. Only one deletion runs at a time; the ref
  // blocks a second one before the page has rendered again.
  const [deletingId, setDeletingId] = useState(null)
  const deleteInFlightRef = useRef(false)

  const location = useLocation()
  const navigate = useNavigate()
  const arrivedFromMissing = location.state?.conversationMissing === true
  const [deleteNotice, setDeleteNotice] = useState(() =>
    arrivedFromMissing ? MISSING_MESSAGE : '',
  )
  const [deleteError, setDeleteError] = useState('')

  // False once the page has been left: a late answer of a deletion then starts nothing.
  const aliveRef = useRef(true)

  useEffect(() => {
    aliveRef.current = true

    return () => {
      aliveRef.current = false
    }
  }, [])

  // The explanation is for this one arrival. It is taken out of the history entry (same address,
  // no new entry), so that a refresh or Back and Forward do not show it again.
  useEffect(() => {
    if (arrivedFromMissing) {
      const { pathname, search, hash } = location
      navigate({ pathname, search, hash }, { replace: true, state: null })
    }
  }, [arrivedFromMissing, location, navigate])

  useEffect(() => {
    let current = true

    loadFirstPage(dispatch, 0, () => current)

    return () => {
      // This run is over (the page was left, or React replays the effect): its answer is obsolete.
      current = false
    }
  }, [])

  // Starts the list again from the first page. The new generation makes every request that is
  // still on its way obsolete, so none of them can put old rows back.
  const startReload = () => {
    generationRef.current += 1
    moreInFlightRef.current = false
    const generation = generationRef.current

    dispatch({ type: 'reload', generation })
    loadFirstPage(dispatch, generation, ALWAYS_CURRENT)
  }

  // The Reload button: what was said about an earlier deletion no longer applies.
  const handleReload = () => {
    setDeleteNotice('')
    setDeleteError('')
    startReload()
  }

  // The list is reloaded, not edited in place: removing a row shifts the offsets of every later
  // page, so "Load more" would otherwise skip a conversation.
  const handleDelete = async (id) => {
    if (deleteInFlightRef.current) {
      return
    }

    if (!window.confirm(`Delete conversation #${id}? Its messages will be permanently deleted.`)) {
      return
    }

    deleteInFlightRef.current = true
    setDeletingId(id)
    setDeleteNotice('')
    setDeleteError('')

    try {
      await deleteConversation(id)

      if (aliveRef.current) {
        setDeleteNotice(`Conversation #${id} was deleted.`)
        startReload()
      }
    } catch (err) {
      // Cancelled on purpose (the session ended): not a failure to show.
      if (isAbortError(err) || !aliveRef.current) {
        return
      }

      if (err.kind === 'not_found') {
        setDeleteNotice(MISSING_MESSAGE)
        startReload()
        return
      }

      setDeleteError(err.message)
    } finally {
      deleteInFlightRef.current = false
      setDeletingId(null)
    }
  }

  const handleLoadMore = () => {
    if (moreInFlightRef.current || state.status !== 'ready' || !state.hasMore) {
      return
    }

    moreInFlightRef.current = true
    const generation = generationRef.current

    dispatch({ type: 'more_requested', generation })

    loadMore(dispatch, generation, state.nextOffset).finally(() => {
      // Only the newest generation owns the flag: an older answer must not release it.
      if (generationRef.current === generation) {
        moreInFlightRef.current = false
      }
    })
  }

  return (
    <div className="page">
      <h1>My Conversations</h1>

      <p>
        <Link to="/conversations/new" className="link-button">
          New conversation
        </Link>
      </p>

      {/* Outside the blocks below, so that they stay while the list is read again. */}
      {deleteNotice && <p role="status">{deleteNotice}</p>}
      {deleteError && <p role="alert">{deleteError}</p>}

      {state.status === 'loading' && <p>Loading conversations...</p>}

      {state.status === 'error' && (
        <div className="stack">
          <p>{state.error}</p>
          <button type="button" onClick={handleReload}>
            Reload
          </button>
        </div>
      )}

      {state.status === 'ready' && (
        <div className="stack">
          {state.items.length === 0 ? (
            <p>No conversations yet.</p>
          ) : (
            <ul className="conversation-list">
              {state.items.map((conversation) => (
                <li key={conversation.id}>
                  {/* The title is not shown: the backend has none yet, so every conversation is
                      "Conversation #id". */}
                  <Link to={`/conversations/${conversation.id}`}>
                    Conversation #{conversation.id}
                  </Link>{' '}
                  <small>Updated {formatTimestamp(conversation.updated_at)}</small>{' '}
                  <button
                    type="button"
                    className="button-danger"
                    aria-label={`${
                      deletingId === conversation.id ? 'Deleting' : 'Delete'
                    } conversation #${conversation.id}`}
                    onClick={() => handleDelete(conversation.id)}
                    disabled={deletingId !== null}
                  >
                    {deletingId === conversation.id ? 'Deleting...' : 'Delete'}
                  </button>
                </li>
              ))}
            </ul>
          )}

          {state.moreError && <p>{state.moreError}</p>}

          {state.hasMore && (
            <button type="button" onClick={handleLoadMore} disabled={state.loadingMore}>
              {state.loadingMore ? 'Loading...' : 'Load more'}
            </button>
          )}

          <button type="button" onClick={handleReload}>
            Reload
          </button>
        </div>
      )}
    </div>
  )
}

export default Conversations
