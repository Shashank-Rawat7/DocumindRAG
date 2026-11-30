// The registry on its own: what it tracks, whose it is, what it does to the saved draft when a
// result arrives, and that a result is taken once. Only the request is replaced; the session and
// the drafts are the real ones.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { askQuestion } from './api'
import { ApiError } from './apiErrors'
import { readDraft, saveDraft } from './askDraft'
import {
  clearPendingAsks,
  consumePendingAsk,
  readPendingAsk,
  startPendingAsk,
  subscribePendingAsks,
} from './pendingAsks'
import { endSession, logout, setSessionExpiredHandler, setToken } from './session'

vi.mock('./api', () => ({ askQuestion: vi.fn() }))

const OWNER = 'a@example.com'
const OTHER = 'b@example.com'

function tokenFor(email) {
  const base64url = (text) => btoa(text).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
  return `${base64url('{"alg":"HS256"}')}.${base64url(JSON.stringify({ sub: email }))}.sig`
}

const settle = () => new Promise((resolve) => setTimeout(resolve, 0))

let requests

beforeEach(() => {
  setSessionExpiredHandler(vi.fn())
  setToken(tokenFor(OWNER))
  clearPendingAsks()
  requests = []
  vi.mocked(askQuestion).mockReset()
  vi.mocked(askQuestion).mockImplementation(
    () =>
      new Promise((resolve, reject) => {
        requests.push({ resolve, reject })
      }),
  )
})

afterEach(() => {
  clearPendingAsks()
  setSessionExpiredHandler(null)
  logout()
})

// Saves the draft as the form does, then starts the request.
function start({ scope = 12, owner = OWNER, key = 'key-1', question = 'Q' } = {}) {
  const conversationId = scope === 'new' ? null : scope
  saveDraft(scope, owner, {
    question: ` ${question} `,
    key,
    keyQuestion: question,
    keyConversationId: conversationId,
  })

  return startPendingAsk({
    scope,
    owner,
    binding: { key, question, conversationId },
    text: ` ${question} `,
    question,
    afterSeq: 4,
    serverErrorCount: 1,
  })
}

const entry = (scope = 12, owner = OWNER) => readPendingAsk(scope, owner)
const answered = (id = 12) => ({ status: 'answered', conversation_id: id })
const error = (status, detail, kind) => new ApiError(detail, status, { kind, detail })
const network = () => error(0, 'Unable to connect', 'network')
const generic500 = () => error(500, 'Internal server error', 'server_error')
const stored502 = () => error(502, 'The answer service could not provide an answer', 'server_error')

async function finish(how, index = 0) {
  how(requests[index])
  await settle()
}

describe('tracking a request', () => {
  it('sends it once and keeps everything needed to show it again', () => {
    expect(start()).toBe(true)

    expect(askQuestion).toHaveBeenCalledTimes(1)
    expect(askQuestion).toHaveBeenCalledWith('Q', 12, 'key-1')
    expect(entry()).toMatchObject({
      scope: 12,
      owner: OWNER,
      conversationId: 12,
      question: 'Q',
      text: ' Q ',
      binding: { key: 'key-1', question: 'Q', conversationId: 12 },
      afterSeq: 4,
      serverErrorCount: 1,
      outcome: null,
    })
    expect(entry().session).toMatchObject({ generation: expect.any(Number) })
  })

  it('refuses a second request for the same scope, also once it has finished but is not taken', async () => {
    start()
    expect(start({ key: 'key-2', question: 'other' })).toBe(false)
    await finish((request) => request.resolve(answered()))
    expect(start({ key: 'key-3' })).toBe(false)

    expect(askQuestion).toHaveBeenCalledTimes(1)
  })

  it('keeps the scopes apart, the new conversation among them', async () => {
    start()
    start({ scope: 13, key: 'key-13' })
    start({ scope: 'new', key: 'key-new' })

    await finish((request) => request.resolve(answered(31)), 2)

    expect(entry(12).outcome).toBeNull()
    expect(entry(13).outcome).toBeNull()
    expect(entry('new').conversationId).toBeNull()
    expect(entry('new').outcome.response.conversation_id).toBe(31)
    expect(readDraft('new', OWNER)).toBeNull()
    expect(readDraft(12, OWNER)).not.toBeNull()
  })

  it('tracks a request function that throws as an uncertain failure', async () => {
    vi.mocked(askQuestion).mockImplementation(() => {
      throw new Error('boom')
    })

    start()
    await settle()

    expect(entry().outcome.type).toBe('uncertain_failure')
    expect(readDraft(12, OWNER)).toMatchObject({ key: 'key-1' })
  })

  it('tells its subscribers of each change, until they unsubscribe', async () => {
    const subscriber = vi.fn()
    const unsubscribe = subscribePendingAsks(subscriber)

    start()
    await finish((request) => request.resolve(answered()))
    consumePendingAsk(entry())
    expect(subscriber).toHaveBeenCalledTimes(3)

    unsubscribe()
    start({ key: 'key-2' })
    expect(subscriber).toHaveBeenCalledTimes(3)
  })
})

describe('outcomes and the saved draft', () => {
  it.each([
    ['an answer', (r) => r.resolve(answered()), 'answered'],
    ['"no answer"', (r) => r.resolve({ status: 'no_answer', conversation_id: 12 }), 'no_answer'],
    ['a recorded failure', (r) => r.reject(stored502()), 'final_failure'],
    ['a refused question', (r) => r.reject(error(422, 'Refused', 'validation')), 'final_failure'],
  ])('%s is final: the draft goes', async (_, how, type) => {
    start()
    await finish(how)

    expect(entry().outcome.type).toBe(type)
    expect(readDraft(12, OWNER)).toBeNull()
  })

  it.each([
    ['a network failure', (r) => r.reject(network()), 'uncertain_failure'],
    ['a generic 500', (r) => r.reject(generic500()), 'uncertain_failure'],
    ['an unexpected response', (r) => r.resolve({ status: 'surprise' }), 'unexpected'],
    ['an answer without an id', (r) => r.resolve(answered(0)), 'unexpected'],
  ])('%s keeps the key', async (_, how, type) => {
    start()
    await finish(how)

    expect(entry().outcome.type).toBe(type)
    expect(readDraft(12, OWNER)).toMatchObject({ key: 'key-1', question: ' Q ' })
  })

  it('saves the new-attempt offer only for a generic 500', async () => {
    start()
    start({ scope: 13, key: 'key-13' })

    await finish((r) => r.reject(generic500()), 0)
    await finish((r) => r.reject(network()), 1)

    expect(readDraft(12, OWNER).newAttemptOffer).toBe(true)
    expect(readDraft(13, OWNER).newAttemptOffer).toBe(false)
  })

  it.each([
    ['success', (r) => r.resolve(answered())],
    ['final failure', (r) => r.reject(stored502())],
    ['generic 500', (r) => r.reject(generic500())],
  ])('a %s leaves a draft with another key or owner as it is', async (_, how) => {
    start()
    start({ scope: 13, key: 'key-13' })
    saveDraft(12, OWNER, { question: 'x', key: 'newer', keyQuestion: 'x', keyConversationId: 12 })
    saveDraft(13, OTHER, { question: 'y', key: 'key-13', keyQuestion: 'y', keyConversationId: 13 })
    const mine = readDraft(12, OWNER)
    const theirs = readDraft(13, OTHER)

    await finish(how, 0)
    await finish(how, 1)

    expect(readDraft(12, OWNER)).toEqual(mine)
    expect(readDraft(13, OTHER)).toEqual(theirs)
  })
})

describe('taking a result', () => {
  it('cannot be done while the request is waiting', () => {
    start()

    expect(consumePendingAsk(entry())).toBe(false)
    expect(entry()).not.toBeNull()
  })

  it('succeeds exactly once', async () => {
    start()
    await finish((request) => request.resolve(answered()))
    const finished = entry()

    expect(consumePendingAsk(finished)).toBe(true)
    expect(consumePendingAsk(finished)).toBe(false)
    expect(entry()).toBeNull()
  })

  it('is refused to another user and to a later session', async () => {
    start()
    await finish((request) => request.resolve(answered()))
    const finished = entry()

    expect(entry(12, OTHER)).toBeNull()
    setToken(tokenFor(OWNER)) // a new session, even for the same user

    expect(entry()).toBeNull()
    expect(consumePendingAsk(finished)).toBe(false)
  })
})

describe('sessions', () => {
  it.each([
    ['a logout', () => logout()],
    ['an expiry', () => endSession('expired')],
  ])('%s forgets every entry, and a late result changes nothing', async (_, end) => {
    start()
    start({ scope: 'new', key: 'key-new' })
    const draft = readDraft(12, OWNER)

    end()
    await finish((request) => request.resolve(answered()))
    setToken(tokenFor(OWNER))

    expect(entry()).toBeNull()
    expect(entry('new')).toBeNull()
    expect(readDraft(12, OWNER)).toEqual(draft)
  })

  it('ignores a late result after the token changed without the session ending first', async () => {
    start()
    const draft = readDraft(12, OWNER)
    setToken(tokenFor(OTHER))

    await finish((request) => request.resolve(answered()))

    expect(entry(12, OTHER)).toBeNull()
    expect(readDraft(12, OWNER)).toEqual(draft)
  })

  it.each([
    ['success', (r) => r.resolve(answered())],
    ['final failure', (r) => r.reject(stored502())],
    ['uncertain failure', (r) => r.reject(generic500())],
  ])('a late %s of a replaced request touches neither the newer entry nor its draft', async (_, how) => {
    start()
    setToken(tokenFor(OWNER))
    // The same key on purpose: only the request itself tells the two apart.
    expect(start()).toBe(true)
    const newer = entry()
    const draft = readDraft(12, OWNER)

    await finish(how, 0)

    expect(entry()).toBe(newer)
    expect(readDraft(12, OWNER)).toEqual(draft)
  })

  it('ignores a late result after the registry was cleared', async () => {
    start()
    const draft = readDraft(12, OWNER)
    clearPendingAsks()

    await finish((request) => request.resolve(answered()))

    expect(entry()).toBeNull()
    expect(readDraft(12, OWNER)).toEqual(draft)
  })
})
