import { useEffect, useReducer, useRef } from 'react'
import { Link } from 'react-router-dom'

import { listConversations } from './api'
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

// The user's conversations, newest activity first (the order the server sends). Read only.
function Conversations() {
  const [state, dispatch] = useReducer(pagedReducer, 0, createPagedState)

  // The newest generation handed out. A reload starts a new one; answers of older ones are
  // ignored by the reducer.
  const generationRef = useRef(0)

  // Set from the moment "Load more" is clicked until its answer arrives, so a second click before
  // the page has re-rendered cannot start a second request.
  const moreInFlightRef = useRef(false)

  useEffect(() => {
    let current = true

    loadFirstPage(dispatch, 0, () => current)

    return () => {
      // This run is over (the page was left, or React replays the effect): its answer is obsolete.
      current = false
    }
  }, [])

  const handleReload = () => {
    generationRef.current += 1
    moreInFlightRef.current = false
    const generation = generationRef.current

    dispatch({ type: 'reload', generation })
    loadFirstPage(dispatch, generation, ALWAYS_CURRENT)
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
    <div>
      <h1>My Conversations</h1>

      <p>
        <Link to="/conversations/new">New conversation</Link>
      </p>

      {state.status === 'loading' && <p>Loading conversations...</p>}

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
          {state.items.length === 0 ? (
            <p>No conversations yet.</p>
          ) : (
            <ul>
              {state.items.map((conversation) => (
                <li key={conversation.id}>
                  {/* The title is not shown: the backend has none yet, so every conversation is
                      "Conversation #id". */}
                  <Link to={`/conversations/${conversation.id}`}>
                    Conversation #{conversation.id}
                  </Link>{' '}
                  <small>Updated {formatTimestamp(conversation.updated_at)}</small>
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
