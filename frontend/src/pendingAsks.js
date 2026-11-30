// The questions this tab has sent and not finished with, kept outside the pages so that leaving a
// page does not lose its request. An entry lives from the moment a question is sent until the page
// it belongs to has taken its result. It is held in memory only: a refresh or a closed tab loses
// it, and the saved draft (askDraft.js) then still holds the key for a safe retry.
//
// One entry per scope (a conversation id, or "new"). An entry is never changed, only replaced:
//   scope, owner      where it was asked, and whose it is
//   session           the session it was sent under (see captureSession)
//   conversationId    the id that was sent: null for a new conversation
//   question          the question that was sent
//   text              the text that was in the box (the question before trimming)
//   binding           { key, question, conversationId }: the idempotency key and its payload
//   afterSeq          the seq of the last message on screen when it was sent
//   serverErrorCount  failures of the same unresolved request before this one (wording only)
//   outcome           null while waiting, then one of
//                       { type: 'answered', response }  response.conversation_id is the result's
//                       { type: 'no_answer', response }
//                       { type: 'unexpected', response }
//                       { type: 'final_failure', error }       the key is finished with
//                       { type: 'uncertain_failure', error }   the key is kept
//
// Nothing here is history: the stored messages always come from the server.

import { useSyncExternalStore } from 'react'

import { askQuestion } from './api'
import { clearDraft, readDraft, saveDraft } from './askDraft'
import { allowsNewAttempt, classifyFailure } from './conversationData'
import { captureSession, isCurrentSession, onSessionEnd } from './session'

const entries = new Map()
const subscribers = new Set()

function notify() {
  for (const subscriber of [...subscribers]) {
    subscriber()
  }
}

export function subscribePendingAsks(subscriber) {
  subscribers.add(subscriber)

  return () => {
    subscribers.delete(subscriber)
  }
}

/**
 * The entry of a scope, but only for the owner and the session that sent it. Otherwise null.
 * @param {'new' | number} scope
 * @param {string | null} owner
 */
export function readPendingAsk(scope, owner) {
  const entry = entries.get(scope)

  return entry !== undefined && entry.owner === owner && isCurrentSession(entry.session)
    ? entry
    : null
}

/** readPendingAsk as React state: the component renders again whenever the entry changes. */
export function usePendingAsk(scope, owner) {
  return useSyncExternalStore(subscribePendingAsks, () => readPendingAsk(scope, owner))
}

// What a response or an error means for the request.
function outcomeOfResponse(response) {
  if (
    response?.status === 'answered' &&
    Number.isInteger(response.conversation_id) &&
    response.conversation_id > 0
  ) {
    return { type: 'answered', response }
  }

  return { type: response?.status === 'no_answer' ? 'no_answer' : 'unexpected', response }
}

function outcomeOfError(error) {
  return {
    type: classifyFailure(error).keepsKey ? 'uncertain_failure' : 'final_failure',
    error,
  }
}

// Brings the saved draft in line with the outcome, but only the draft that still belongs to this
// request: same scope, same owner, same key. (The session was checked by the caller.)
function settleDraft(entry, outcome) {
  const draft = readDraft(entry.scope, entry.owner)

  if (draft === null || draft.key !== entry.binding.key) {
    return
  }

  if (
    outcome.type === 'answered' ||
    outcome.type === 'no_answer' ||
    outcome.type === 'final_failure'
  ) {
    clearDraft(entry.scope)
  } else if (outcome.type === 'uncertain_failure' && allowsNewAttempt(outcome.error)) {
    // Saved next to the key so that the offer survives a refresh. If the write fails the earlier
    // entry (same key, no offer) stays.
    saveDraft(entry.scope, entry.owner, { ...draft, newAttemptOffer: true })
  }
}

function settle(entry, outcome) {
  // A late result of a request that is no longer tracked (the session ended or changed, or the
  // registry was cleared) changes nothing: no entry, no draft.
  if (entries.get(entry.scope) !== entry || !isCurrentSession(entry.session)) {
    return
  }

  settleDraft(entry, outcome)
  entries.set(entry.scope, { ...entry, outcome })
  notify()
}

/**
 * Sends a question and tracks it. The caller has already saved the draft with this key. Nothing is
 * sent, and false is returned, while this user still has an entry for the scope.
 */
export function startPendingAsk({
  scope,
  owner,
  binding,
  text,
  question,
  afterSeq,
  serverErrorCount,
}) {
  if (readPendingAsk(scope, owner) !== null) {
    return false
  }

  const entry = Object.freeze({
    scope,
    owner,
    session: captureSession(),
    conversationId: binding.conversationId,
    question,
    text,
    binding,
    afterSeq,
    serverErrorCount,
    outcome: null,
  })

  entries.set(scope, entry)

  const send = async () => askQuestion(question, binding.conversationId, binding.key)

  send().then(
    (response) => settle(entry, outcomeOfResponse(response)),
    (error) => settle(entry, outcomeOfError(error)),
  )

  notify()

  return true
}

/**
 * Takes a finished entry out of the registry. True exactly once for each finished entry, and only
 * for its owner and session: whoever gets true shows the result.
 */
export function consumePendingAsk(entry) {
  if (entry.outcome === null || readPendingAsk(entry.scope, entry.owner) !== entry) {
    return false
  }

  entries.delete(entry.scope)
  notify()

  return true
}

/** Forgets every entry. Requests still on their way are then ignored when they finish. */
export function clearPendingAsks() {
  entries.clear()
  notify()
}

// A logout, an expiry and another tab's sign-in all end the session: nothing survives it.
onSessionEnd(clearPendingAsks)
