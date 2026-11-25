// An unsent question, kept in this tab's sessionStorage so that it survives a session that
// expires while the user is typing (the user is sent to the login page and comes back).
//
// Who may see a draft. A draft can hold private text, so it is stored together with an "owner"
// label and only ever given back to the same owner. The label is the `sub` claim of the access
// token (the user's email). It is read WITHOUT verifying the token: it is only a local partition
// key, never proof of anything, and the server still checks every request against the real
// token. Known limit: an account that is deleted and registered again with the same email has the
// same label, so the two cannot be told apart from the token. The frontend does not (and cannot)
// guarantee that an owner label is one account instance.
//
// Everything fails closed. A token that cannot be read gives no owner, and with no owner nothing
// is saved, restored or kept. Every storage call is wrapped, so a blocked, full or broken
// sessionStorage means "no draft", never an error in the page.
//
// One entry per scope: the conversation id, or "new" for the new-conversation page. An entry is
// { v, owner, question, key, keyQuestion, keyConversationId, newAttemptOffer?, savedAt }:
//   question  the text in the composer
//   key       the idempotency key of an unresolved request, or null
//   keyQuestion / keyConversationId  the payload that key is bound to
//   newAttemptOffer  true only when the request that key belongs to got a generic HTTP 500 and the
//             page offered "Start a new attempt anyway". Optional: an entry without it means
//             false, a value that is not exactly true means false, and without a key it is always
//             false. It lives in the same entry as the key, so it can never outlive that key.
// (the composer text may differ from keyQuestion; the page then warns about it).
//
// The page writes this entry BEFORE it sends a request (see AskForm), so a refresh while the
// request is on its way still finds the key. saveDraft therefore reports a failure honestly: it
// returns true only when the value read back from storage is the value it wrote.

export const DRAFT_PREFIX = 'documind.askDraft.v1:'

// A stored question longer than this is cut when saved and refused when read. (The backend limit
// is 2000 characters; the composer may hold more while the user is still editing.)
export const MAX_STORED_QUESTION_LENGTH = 20000

// Same shape the backend accepts for an Idempotency-Key.
const KEY_PATTERN = /^[A-Za-z0-9._:-]{1,128}$/

// An email address cannot be longer than this, so neither can a sensible `sub`.
const MAX_OWNER_LENGTH = 320

// eslint-disable-next-line no-control-regex
const CONTROL_CHARACTERS = /[\u0000-\u001f\u007f]/

/**
 * The owner label of an access token: its `sub` claim, or null when there is none. The token is
 * NOT verified here. Null for anything that is not a three-part token with a JSON payload whose
 * `sub` is a plain, non-empty string.
 * @param {unknown} token
 * @returns {string | null}
 */
export function ownerOf(token) {
  try {
    if (typeof token !== 'string') {
      return null
    }

    const parts = token.split('.')

    if (parts.length !== 3 || parts[1] === '') {
      return null
    }

    // base64url -> base64, with the padding put back.
    const base64 = parts[1].replace(/-/g, '+').replace(/_/g, '/')
    const padded = base64 + '='.repeat((4 - (base64.length % 4)) % 4)
    const binary = atob(padded)
    const bytes = Uint8Array.from(binary, (character) => character.charCodeAt(0))
    const payload = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes))
    const sub = payload?.sub

    if (
      typeof sub !== 'string' ||
      sub.trim() === '' ||
      sub.length > MAX_OWNER_LENGTH ||
      CONTROL_CHARACTERS.test(sub)
    ) {
      return null
    }

    return sub
  } catch {
    return null
  }
}

// The storage key of a scope, or null for a scope that is neither "new" nor a positive integer.
function storageKey(scope) {
  if (scope === 'new' || (Number.isInteger(scope) && scope > 0)) {
    return `${DRAFT_PREFIX}${scope}`
  }

  return null
}

// A parsed entry that has exactly the expected shape, or null.
function validEntry(value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return null
  }

  const { v, owner, question, key, keyQuestion, keyConversationId, newAttemptOffer, savedAt } = value

  if (
    v !== 1 ||
    typeof owner !== 'string' ||
    owner === '' ||
    typeof question !== 'string' ||
    question.length > MAX_STORED_QUESTION_LENGTH ||
    typeof savedAt !== 'number'
  ) {
    return null
  }

  if (key !== null) {
    const keyConversationOk =
      keyConversationId === null ||
      (Number.isInteger(keyConversationId) && keyConversationId > 0)

    if (
      typeof key !== 'string' ||
      !KEY_PATTERN.test(key) ||
      typeof keyQuestion !== 'string' ||
      keyQuestion.length > MAX_STORED_QUESTION_LENGTH ||
      !keyConversationOk
    ) {
      return null
    }
  }

  // Without a key the binding fields mean nothing, whatever the entry says.
  return {
    v,
    owner,
    question,
    key,
    keyQuestion: key === null ? null : keyQuestion,
    keyConversationId: key === null ? null : keyConversationId,
    // Only a real boolean true counts, and only next to a key.
    newAttemptOffer: key !== null && newAttemptOffer === true,
    savedAt,
  }
}

function parseEntry(raw) {
  try {
    return validEntry(JSON.parse(raw))
  } catch {
    return null
  }
}

/**
 * The saved draft of a scope, but only for its owner. Null when there is none, when it belongs to
 * someone else, when it is malformed, when `owner` is null, or when storage fails.
 * @param {'new' | number} scope
 * @param {string | null} owner
 */
export function readDraft(scope, owner) {
  try {
    const name = storageKey(scope)

    if (name === null || owner === null) {
      return null
    }

    const raw = sessionStorage.getItem(name)
    const entry = raw === null ? null : parseEntry(raw)

    return entry !== null && entry.owner === owner ? entry : null
  } catch {
    return null
  }
}

/**
 * Saves the draft of a scope for `owner`. Nothing is saved without an owner. Returns whether it
 * was saved.
 * @param {'new' | number} scope
 * @param {string | null} owner
 * @param {{ question: string, key: string | null, keyQuestion: string | null,
 *   keyConversationId: number | null, newAttemptOffer?: boolean }} draft
 * @returns {boolean}
 */
export function saveDraft(scope, owner, draft) {
  let name
  let serialized
  let previous

  // Everything up to here changes nothing in storage, so any failure is simply "not saved".
  try {
    name = storageKey(scope)

    if (name === null || owner === null) {
      return false
    }

    const entry = {
      v: 1,
      owner,
      question: draft.question.slice(0, MAX_STORED_QUESTION_LENGTH),
      key: draft.key,
      keyQuestion: draft.key === null ? null : draft.keyQuestion,
      keyConversationId: draft.key === null ? null : draft.keyConversationId,
      savedAt: Date.now(),
    }

    // Stored only when true (an entry without the field means false).
    if (draft.key !== null && draft.newAttemptOffer === true) {
      entry.newAttemptOffer = true
    }

    // Written exactly as read back, so a draft that could not be read again is never saved.
    if (validEntry(entry) === null) {
      return false
    }

    serialized = JSON.stringify(entry)
    // What is there now (null: nothing). If this read fails nothing has been written yet.
    previous = sessionStorage.getItem(name)
  } catch {
    return false
  }

  // From the first write attempt on, EVERY way of not succeeding (the write throws, the read-back
  // throws, the read-back differs) puts the earlier entry back before reporting false, so a save
  // that is refused never leaves a different key in storage than the page still holds in memory.
  try {
    sessionStorage.setItem(name, serialized)

    if (sessionStorage.getItem(name) === serialized) {
      return true
    }
  } catch {
    // Handled below, like a read-back that differs.
  }

  // The result is not used to say "saved": whether or not the earlier entry could be put back, the
  // save did not succeed and the caller must not send. (restoreEntry tells the two apart for
  // tests; see its comment.)
  restoreEntry(name, previous)

  return false
}

// Puts a storage entry back to a value read earlier (null: it did not exist) and checks it by
// reading it back. Returns true only when the entry is verified to be what it was. A false means
// the entry is in an unknown state; saveDraft reports failure in both cases.
export function restoreEntry(name, previous) {
  try {
    if (previous === null) {
      sessionStorage.removeItem(name)
    } else {
      sessionStorage.setItem(name, previous)
    }

    return sessionStorage.getItem(name) === previous
  } catch {
    return false
  }
}

/** Removes the saved draft of one scope. */
export function clearDraft(scope) {
  try {
    const name = storageKey(scope)

    if (name !== null) {
      sessionStorage.removeItem(name)
    }
  } catch {
    // Nothing to do: a storage that fails keeps nothing we could leak into the page.
  }
}

// The storage keys of every draft, collected first so that removing does not disturb the walk.
function draftNames() {
  const names = []

  for (let index = 0; index < sessionStorage.length; index += 1) {
    const name = sessionStorage.key(index)

    if (typeof name === 'string' && name.startsWith(DRAFT_PREFIX)) {
      names.push(name)
    }
  }

  return names
}

/** Removes every saved draft (a logout, or another tab replacing the session). */
export function clearAllDrafts() {
  try {
    for (const name of draftNames()) {
      sessionStorage.removeItem(name)
    }
  } catch {
    // See clearDraft.
  }
}

/**
 * Removes every draft that is not `owner`'s: other users' drafts and malformed ones. With no
 * owner (an unreadable token) every draft is removed, because none may be shown to anyone.
 * @param {string | null} owner
 */
export function purgeForeignDrafts(owner) {
  try {
    for (const name of draftNames()) {
      const raw = sessionStorage.getItem(name)
      const entry = raw === null ? null : parseEntry(raw)

      if (entry === null || owner === null || entry.owner !== owner) {
        sessionStorage.removeItem(name)
      }
    }
  } catch {
    // See clearDraft.
  }
}
