import { useEffect, useEffectEvent, useId, useLayoutEffect, useRef, useState } from 'react'

import { isAbortError } from './apiErrors'
import {
  MAX_STORED_QUESTION_LENGTH,
  clearDraft,
  ownerOf,
  purgeForeignDrafts,
  readDraft,
  saveDraft,
} from './askDraft'
import {
  DIFFERENT_QUESTION_WARNING,
  MAX_QUESTION_LENGTH,
  NEW_ATTEMPT_LABEL,
  NO_ANSWER_FALLBACK,
  NO_KEY_MESSAGE,
  PERSIST_FAILED_MESSAGE,
  RESTORED_NOTICE,
  RESTORED_WITH_KEY_NOTICE,
  allowsNewAttempt,
  describeFailure,
  isUnresolvedServerError,
  keyForSubmit,
  newAttemptWarning,
  normalizeQuestion,
  questionLength,
  questionProblem,
  unexpectedResponseMessage,
} from './conversationData'
import { consumePendingAsk, readPendingAsk, startPendingAsk, usePendingAsk } from './pendingAsks'
import { getToken, onSessionEnd } from './session'

// The key binding held in a saved draft, if it belongs to this conversation.
function bindingFrom(saved, conversationId) {
  if (saved === null || saved.key === null || saved.keyConversationId !== conversationId) {
    return null
  }

  return { key: saved.key, question: saved.keyQuestion, conversationId }
}

// Stores the question text and the binding held now (binding may be null), and whether the
// new-attempt offer is showing for it. True only if it was stored and read back.
function writeDraft(scope, owner, question, held, offer = false) {
  return saveDraft(scope, owner, {
    question,
    key: held === null ? null : held.key,
    keyQuestion: held === null ? null : held.question,
    keyConversationId: held === null ? null : held.conversationId,
    newAttemptOffer: held !== null && offer,
  })
}

// The question box of a conversation (conversationId) or of a conversation that does not exist yet
// (conversationId null). The page that renders it decides what an answer means (`onAnswered`).
// `onPendingChange`, if given, is told the question when it is sent and null when its result is
// handed over (before `onAnswered`).
//
// The request itself is tracked outside this component (pendingAsks.js), so leaving the page does
// not lose it: a form for the same conversation shows it as waiting, and takes its result once.
// A result is taken only while `ready` is true, which a page sets to false while it cannot show
// one. `onRetainedAnswer`, if given, is called instead of `onAnswered` for an answer that had
// already arrived when this form appeared. `getAfterSeq`, if given, is asked at sending time for
// the seq of the last message on screen. `canSubmit`, if given, is asked at the start of every
// submit (the button, Ctrl or Cmd with Enter, and a new attempt): false means nothing is sent and
// nothing changes.
//
// One request at a time, and one idempotency key per page: the key of the newest request that has
// no final answer yet, bound to the exact question and conversation it was sent with. Pressing
// submit again with the same question sends the same key (the backend never runs a key twice);
// any other question gets a new key, and the old one is forgotten. The key is kept after anything
// that leaves the request possibly alive: no response, a generic 500, an unknown error.
//
// The key and its question are saved to this tab's sessionStorage BEFORE every request is sent,
// and nothing is sent if that save fails, so a refresh while a request is on its way never loses
// the key that makes a retry safe.
function AskForm({
  conversationId,
  onAnswered,
  onRetainedAnswer,
  onNotFound,
  onPendingChange,
  getAfterSeq,
  canSubmit,
  ready = true,
}) {
  const scope = conversationId === null ? 'new' : conversationId
  const inputId = useId()

  // Fixed for the life of this form. The guard remounts the page when the identity changes, so the
  // token at mount time belongs to this form's session for as long as it exists. (When the session
  // ends the token is already gone, so it could not be read then.) Reading the token changes
  // nothing, so this is safe to compute during render.
  const [owner] = useState(() => ownerOf(getToken()))

  // Nobody else's draft may be left in storage while this user can see the box, but rendering must
  // not change storage (React may run a render twice, pause it or throw it away). So the form
  // renders nothing at first; a layout effect, which runs only for a render that was committed and
  // before the browser paints, removes the drafts of everyone else and then lets the box render.
  // Only drafts of other owners (or unreadable ones) go; with an unreadable token (owner null)
  // every draft goes, as before. This user's own draft, restored or not, is never touched.
  const [cleaned, setCleaned] = useState(false)

  // The request of this conversation that is waiting, or finished and not yet taken.
  const tracked = usePendingAsk(scope, owner)
  const pending = tracked !== null

  // What was tracked when this form appeared, and the draft saved for this conversation (by an
  // earlier request, or when an earlier session of this same user expired), if there is one.
  const [initial] = useState(() => readPendingAsk(scope, owner))
  const [saved] = useState(() => readDraft(scope, owner))

  const [text, setText] = useState(() => initial?.text ?? saved?.question ?? '')
  const [binding, setBinding] = useState(
    () => initial?.binding ?? bindingFrom(saved, conversationId),
  )
  const [error, setError] = useState('')
  const [notice, setNotice] = useState(() => {
    // A tracked request speaks for itself: nothing was "restored".
    if (initial !== null || saved === null) {
      return ''
    }

    return bindingFrom(saved, conversationId) === null ? RESTORED_NOTICE : RESTORED_WITH_KEY_NOTICE
  })

  // Only picks the wording of a repeated server error. It is never read when deciding about the
  // key.
  const [serverErrorCount, setServerErrorCount] = useState(initial?.serverErrorCount ?? 0)

  // True after a generic HTTP 500: the form then also offers "Start a new attempt anyway". Never
  // read when deciding about the key; clicking the action is the only thing that makes a new key
  // for an unchanged question.
  // It is restored only together with the key binding it was saved with.
  const [newAttemptOffered, setNewAttemptOffered] = useState(
    () =>
      initial === null &&
      bindingFrom(saved, conversationId) !== null &&
      saved.newAttemptOffer === true,
  )

  // True while storage holds an entry for this form's scope that this form restored (or has
  // since written). Restoring never deletes the entry, so a refresh restores it again; the entry
  // is only replaced (every submit, an expiry) or removed (a final answer, logout, a replaced
  // session, another user). Leaving the page does not remove it either: see the navigation
  // policy note below.
  const storedRef = useRef(saved !== null)

  // What the session-end listener needs, refreshed after every render.
  const latestRef = useRef({ text, binding, newAttemptOffered, tracked })

  useEffect(() => {
    latestRef.current = { text, binding, newAttemptOffered, tracked }
  })

  useLayoutEffect(() => {
    purgeForeignDrafts(owner)

    // The one deliberate state change in an effect: it is the signal that the clean-up above has
    // finished (the lint rule is aimed at effects that only copy state around). It is applied
    // before the browser paints, and the box is not in the page until it has been.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setCleaned(true)
  }, [owner])

  // Navigation policy (deliberate): leaving this page, by a link or the back button, keeps whatever
  // is stored. A stored draft is an unsent question or an unresolved request; it stays until that
  // question gets a final answer, the user logs out, the session is replaced, another user signs
  // in (see the owner above), or the tab is closed (sessionStorage).
  // Typing without submitting does not rewrite it; only the next expiry or a submit does. A draft
  // that was restored is not deleted when it is restored, so a refresh restores it again.

  // An expired session unmounts the page, so the draft is saved at that moment. A logout or a
  // replaced session saves nothing (SessionBridge clears every draft for those).
  useEffect(
    () =>
      onSessionEnd((reason) => {
        if (reason !== 'expired') {
          return
        }

        const latest = latestRef.current
        const { text: current } = latest
        let { binding: held, newAttemptOffered: offered } = latest
        // A result that arrived but that this page could not show yet (it was not ready).
        const outcome = latest.tracked?.outcome ?? null

        if (outcome !== null) {
          // An answered question is not saved again: there is nothing left to send.
          if (outcome.type === 'answered') {
            return
          }

          if (outcome.type === 'uncertain_failure') {
            offered = allowsNewAttempt(outcome.error)
          } else if (outcome.type !== 'unexpected') {
            // Final for its key: only the text is kept.
            held = null
          }
        }

        if (current.trim() === '' && held === null) {
          // Nothing left to keep. If an entry was restored earlier it describes a question the
          // user has since emptied, so it goes.
          if (storedRef.current) {
            clearDraft(scope)
            storedRef.current = false
          }
          return
        }

        // The offer is carried over, so an expiry after a generic 500 does not take it away.
        storedRef.current = writeDraft(scope, owner, current, held, offered)
      }),
    [owner, scope],
  )

  const problem = questionProblem(text)
  const trimmed = normalizeQuestion(text)
  const showWarning = binding !== null && trimmed !== binding.question

  // The request is finished with. Its saved draft was already removed by pendingAsks.js, which
  // checks that it is still this request's.
  function discardBinding() {
    setBinding(null)
    setNewAttemptOffered(false)
    storedRef.current = false
  }

  function handleAnswer({ type, response }, question, retained) {
    if (type === 'answered') {
      discardBinding()
      setText('')
      setError('')
      setNotice('')
      setServerErrorCount(0)
      setNewAttemptOffered(false)

      if (retained && onRetainedAnswer) {
        onRetainedAnswer(response, question)
      } else {
        onAnswered?.(response, question)
      }
      return
    }

    if (type === 'no_answer') {
      // Final for this question: nothing was stored. The question stays in the box.
      discardBinding()
      setError('')
      setServerErrorCount(0)
      setNotice(
        typeof response.detail === 'string' && response.detail.trim() !== ''
          ? response.detail
          : NO_ANSWER_FALLBACK,
      )
      return
    }

    // Not a shape the backend documents. The request may well exist, so the key stays.
    setNotice('')
    setServerErrorCount(0)
    setError(unexpectedResponseMessage(conversationId))
  }

  function handleFailure(err, serverErrorCountBefore) {
    // The session ended (this tab logged out or the token expired) or this request belongs to an
    // old session: the page is about to go away and the user is told by the login page, not here.
    if (isAbortError(err)) {
      return
    }

    // How many failures of this same unresolved request in a row, this one included. It only
    // changes the wording of the message; describeFailure decides everything else.
    const count = isUnresolvedServerError(err) ? serverErrorCountBefore + 1 : 0
    const failure = describeFailure(err, conversationId, count)

    if (failure.outcome === 'cancelled' || failure.outcome === 'session') {
      return
    }

    if (!failure.keepsKey) {
      discardBinding()
    }

    setNotice('')

    if (failure.outcome === 'not_found' && conversationId !== null) {
      onNotFound?.()
      return
    }

    setServerErrorCount(count)

    setNewAttemptOffered(allowsNewAttempt(err))
    setError(failure.message)
  }

  // Takes the result of the tracked request, once, as soon as the page can show it.
  const deliver = useEffectEvent((finished) => {
    if (!consumePendingAsk(finished)) {
      return
    }

    const { outcome, question } = finished

    onPendingChange?.(null)

    // The box shows what was sent: it was read-only from then on.
    setText(finished.text)
    setBinding(finished.binding)

    if (outcome.type === 'final_failure' || outcome.type === 'uncertain_failure') {
      handleFailure(outcome.error, finished.serverErrorCount)
    } else {
      // The same entry as when this form appeared: it had finished before.
      handleAnswer(outcome, question, finished === initial)
    }
  })

  useEffect(() => {
    if (cleaned && ready && tracked !== null && tracked.outcome !== null) {
      // A deliberate state change in an effect: the result belongs to a store outside React, and
      // may be taken only by a page that is on screen and ready (never during a render, which
      // React may run twice or throw away).
      // eslint-disable-next-line react-hooks/set-state-in-effect
      deliver(tracked)
    }
  }, [cleaned, ready, tracked])

  // newAttempt is true only for the "Start a new attempt anyway" action: the same question is sent
  // under a NEW key. It goes through the same guards as a normal submit.
  function submit(newAttempt = false) {
    // The page may forbid sending for now. It is asked at this moment, not read from a rendered
    // value, and before anything is saved or changed.
    if (canSubmit?.() === false) {
      return
    }

    // The registry is asked, not the rendered state, which closes the gap before React has
    // re-rendered the disabled button: a second click or Enter in that moment finds the entry.
    if (readPendingAsk(scope, owner) !== null || problem !== null) {
      return
    }

    const next = keyForSubmit(newAttempt ? null : binding, { question: trimmed, conversationId })

    if (next === null) {
      setError(NO_KEY_MESSAGE)
      return
    }

    // Save before anything else changes. The exact question and the exact key about to be sent
    // go to storage (offer false: this is a new outgoing request), and the write is read back. If
    // it fails (no usable owner, storage blocked or full, a question too long to store whole),
    // nothing is sent, nothing in memory changes, and the entry already stored is left as it was.
    if (
      text.length > MAX_STORED_QUESTION_LENGTH ||
      !writeDraft(scope, owner, text, next.binding, false)
    ) {
      setError(PERSIST_FAILED_MESSAGE)
      return
    }

    storedRef.current = true

    // A new key starts a new count of server errors; a reused key continues it.
    const countBefore = next.reused ? serverErrorCount : 0
    setError('')
    setNotice('')
    setNewAttemptOffered(false)
    setBinding(next.binding)
    onPendingChange?.(trimmed)

    startPendingAsk({
      scope,
      owner,
      binding: next.binding,
      text,
      question: trimmed,
      afterSeq: getAfterSeq?.() ?? 0,
      serverErrorCount: countBefore,
    })
  }

  const handleSubmit = (event) => {
    event.preventDefault()
    submit(false)
  }

  // Enter writes a new line (questions can have several); Ctrl or Cmd with Enter sends.
  const handleKeyDown = (event) => {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey) && !event.nativeEvent?.isComposing) {
      event.preventDefault()
      submit(false)
    }
  }

  if (!cleaned) {
    return null
  }

  // Offered only while the box still holds the question that failed.
  const showNewAttempt = newAttemptOffered && !pending && binding !== null && !showWarning
  const newAttemptNoteId = `${inputId}-new-attempt`

  return (
    <form className="ask-form" onSubmit={handleSubmit} aria-busy={pending}>
      <label htmlFor={inputId}>Your question</label>
      <textarea
        id={inputId}
        rows={4}
        value={text}
        readOnly={pending}
        onChange={(event) => setText(event.target.value)}
        onKeyDown={handleKeyDown}
      />

      {problem === 'too_long' && (
        <p role="alert">
          Your question is too long ({questionLength(text)} of {MAX_QUESTION_LENGTH} characters).
        </p>
      )}

      {showWarning && <p role="note">{DIFFERENT_QUESTION_WARNING}</p>}

      {pending && <p role="status">Waiting for the answer...</p>}
      {!pending && notice && <p role="status">{notice}</p>}
      {error && <p role="alert">{error}</p>}

      <button type="submit" disabled={pending || problem !== null}>
        {pending ? 'Asking...' : 'Ask'}
      </button>

      {showNewAttempt && (
        <div className="new-attempt">
          <p id={newAttemptNoteId}>{newAttemptWarning(conversationId)}</p>
          <button type="button" aria-describedby={newAttemptNoteId} onClick={() => submit(true)}>
            {NEW_ATTEMPT_LABEL}
          </button>
        </div>
      )}
    </form>
  )
}

export default AskForm
