// The saved unsent question: who a draft belongs to, what is accepted back, and that nothing ever
// throws when the token or the storage is bad.
import { describe, expect, it, vi } from 'vitest'

import {
  DRAFT_PREFIX,
  MAX_STORED_QUESTION_LENGTH,
  clearAllDrafts,
  clearDraft,
  ownerOf,
  purgeForeignDrafts,
  readDraft,
  restoreEntry,
  saveDraft,
} from './askDraft'

// An access token with the given payload. It is NOT signed: the code under test never checks.
function base64url(text) {
  const bytes = new TextEncoder().encode(text)
  let binary = ''
  for (const byte of bytes) {
    binary += String.fromCharCode(byte)
  }
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
}

const tokenFor = (payload) => `${base64url('{"alg":"HS256"}')}.${base64url(JSON.stringify(payload))}.sig`

const draft = (extra = {}) => ({
  question: 'What is X?',
  key: null,
  keyQuestion: null,
  keyConversationId: null,
  ...extra,
})

const entryName = (scope) => `${DRAFT_PREFIX}${scope}`

describe('ownerOf', () => {
  it('reads the sub claim of a token', () => {
    expect(ownerOf(tokenFor({ sub: 'a@example.com', exp: 1 }))).toBe('a@example.com')
  })

  it('reads a sub with non-ASCII characters', () => {
    expect(ownerOf(tokenFor({ sub: 'jürgen@example.com' }))).toBe('jürgen@example.com')
  })

  it('reads a payload that needs base64url padding and url-safe characters', () => {
    // "~~~?" style characters make the base64 contain - and _ after conversion.
    const sub = 'user?>>~~@example.com'
    expect(ownerOf(tokenFor({ sub }))).toBe(sub)
  })

  it.each([
    ['not a string', 123],
    ['null', null],
    ['an empty string', ''],
    ['two parts only', 'abc.def'],
    ['four parts', 'a.b.c.d'],
    ['an empty payload', 'a..c'],
    ['a payload that is not base64', 'a.@@@@.c'],
    ['a payload that is not JSON', `a.${base64url('not json')}.c`],
    ['a payload without sub', tokenFor({ exp: 1 })],
    ['a numeric sub', tokenFor({ sub: 7 })],
    ['a blank sub', tokenFor({ sub: '   ' })],
    ['a sub with a control character', tokenFor({ sub: 'a\u0000@example.com' })],
    ['a very long sub', tokenFor({ sub: 'a'.repeat(400) })],
    ['a payload that is not an object', tokenFor('text')],
  ])('gives no owner for %s', (name, token) => {
    expect(ownerOf(token)).toBeNull()
  })
})

describe('saving and reading a draft', () => {
  it('gives a saved draft back to its owner', () => {
    expect(saveDraft('new', 'a@x.com', draft())).toBe(true)

    expect(readDraft('new', 'a@x.com')).toMatchObject({
      v: 1,
      owner: 'a@x.com',
      question: 'What is X?',
      key: null,
    })
  })

  it('keeps the key and the payload it is bound to', () => {
    saveDraft(12, 'a@x.com', draft({ key: 'k-1', keyQuestion: 'Old?', keyConversationId: 12 }))

    expect(readDraft(12, 'a@x.com')).toMatchObject({
      question: 'What is X?',
      key: 'k-1',
      keyQuestion: 'Old?',
      keyConversationId: 12,
    })
  })

  it('never gives a draft to another owner', () => {
    saveDraft('new', 'a@x.com', draft())

    expect(readDraft('new', 'b@x.com')).toBeNull()
  })

  it('keeps one entry per scope', () => {
    saveDraft(1, 'a@x.com', draft({ question: 'one' }))
    saveDraft(2, 'a@x.com', draft({ question: 'two' }))
    saveDraft('new', 'a@x.com', draft({ question: 'new one' }))

    expect(readDraft(1, 'a@x.com').question).toBe('one')
    expect(readDraft(2, 'a@x.com').question).toBe('two')
    expect(readDraft('new', 'a@x.com').question).toBe('new one')
  })

  it('saves and reads nothing without an owner', () => {
    expect(saveDraft('new', null, draft())).toBe(false)
    expect(sessionStorage.length).toBe(0)

    saveDraft('new', 'a@x.com', draft())
    expect(readDraft('new', null)).toBeNull()
  })

  it.each([0, -1, 1.5, 'abc', undefined, null])('refuses the scope %j', (scope) => {
    expect(saveDraft(scope, 'a@x.com', draft())).toBe(false)
    expect(readDraft(scope, 'a@x.com')).toBeNull()
  })

  it('cuts a question that is too long when saving', () => {
    saveDraft('new', 'a@x.com', draft({ question: 'x'.repeat(MAX_STORED_QUESTION_LENGTH + 50) }))

    expect(readDraft('new', 'a@x.com').question).toHaveLength(MAX_STORED_QUESTION_LENGTH)
  })

  it.each([
    ['text that is not JSON', 'not json'],
    ['a JSON array', '[]'],
    ['an entry of another version', JSON.stringify({ v: 2, owner: 'a@x.com', question: 'q', key: null, savedAt: 1 })],
    ['an entry without a question', JSON.stringify({ v: 1, owner: 'a@x.com', key: null, savedAt: 1 })],
    [
      'a key that does not fit the backend pattern',
      JSON.stringify({ v: 1, owner: 'a@x.com', question: 'q', key: 'bad key!', keyQuestion: 'q', keyConversationId: null, savedAt: 1 }),
    ],
    [
      'a key without the question it is bound to',
      JSON.stringify({ v: 1, owner: 'a@x.com', question: 'q', key: 'k', keyQuestion: null, keyConversationId: null, savedAt: 1 }),
    ],
    [
      'a question over the stored limit',
      JSON.stringify({ v: 1, owner: 'a@x.com', question: 'x'.repeat(MAX_STORED_QUESTION_LENGTH + 1), key: null, savedAt: 1 }),
    ],
  ])('does not accept %s', (name, raw) => {
    sessionStorage.setItem(entryName('new'), raw)

    expect(readDraft('new', 'a@x.com')).toBeNull()
  })
})

describe('clearing and purging', () => {
  it('clearDraft removes one scope only', () => {
    saveDraft(1, 'a@x.com', draft())
    saveDraft(2, 'a@x.com', draft())

    clearDraft(1)

    expect(readDraft(1, 'a@x.com')).toBeNull()
    expect(readDraft(2, 'a@x.com')).not.toBeNull()
  })

  it('clearAllDrafts removes every draft and nothing else', () => {
    saveDraft(1, 'a@x.com', draft())
    saveDraft('new', 'b@x.com', draft())
    sessionStorage.setItem('something-else', 'keep me')

    clearAllDrafts()

    expect(readDraft(1, 'a@x.com')).toBeNull()
    expect(readDraft('new', 'b@x.com')).toBeNull()
    expect(sessionStorage.getItem('something-else')).toBe('keep me')
  })

  it("purgeForeignDrafts removes other owners' and malformed drafts, and keeps the owner's own", () => {
    saveDraft(1, 'a@x.com', draft())
    saveDraft(2, 'b@x.com', draft())
    sessionStorage.setItem(entryName(3), 'garbage')
    sessionStorage.setItem('something-else', 'keep me')

    purgeForeignDrafts('a@x.com')

    expect(readDraft(1, 'a@x.com')).not.toBeNull()
    expect(sessionStorage.getItem(entryName(2))).toBeNull()
    expect(sessionStorage.getItem(entryName(3))).toBeNull()
    expect(sessionStorage.getItem('something-else')).toBe('keep me')
  })

  it('purgeForeignDrafts with no owner removes every draft', () => {
    saveDraft(1, 'a@x.com', draft())
    saveDraft('new', 'b@x.com', draft())

    purgeForeignDrafts(null)

    expect(sessionStorage.getItem(entryName(1))).toBeNull()
    expect(sessionStorage.getItem(entryName('new'))).toBeNull()
  })
})

describe('when the storage fails', () => {
  const broken = () => {
    throw new Error('storage is not available')
  }

  it('nothing throws and nothing is saved or read', () => {
    saveDraft('new', 'a@x.com', draft())
    const proto = Object.getPrototypeOf(sessionStorage)

    vi.spyOn(proto, 'getItem').mockImplementation(broken)
    vi.spyOn(proto, 'setItem').mockImplementation(broken)
    vi.spyOn(proto, 'removeItem').mockImplementation(broken)
    vi.spyOn(proto, 'key').mockImplementation(broken)

    expect(readDraft('new', 'a@x.com')).toBeNull()
    expect(saveDraft('new', 'a@x.com', draft())).toBe(false)
    expect(() => clearDraft('new')).not.toThrow()
    expect(() => clearAllDrafts()).not.toThrow()
    expect(() => purgeForeignDrafts('a@x.com')).not.toThrow()
  })

  it('a full storage makes saving report false', () => {
    vi.spyOn(Object.getPrototypeOf(sessionStorage), 'setItem').mockImplementation(() => {
      throw new DOMException('quota', 'QuotaExceededError')
    })

    expect(saveDraft('new', 'a@x.com', draft())).toBe(false)
  })
})

describe('the new-attempt offer', () => {
  const bound = (extra = {}) => draft({ key: 'k-1', keyQuestion: 'Q', keyConversationId: 12, ...extra })
  const raw = (extra) =>
    JSON.stringify({
      v: 1,
      owner: 'a@x.com',
      question: 'Q',
      key: 'k-1',
      keyQuestion: 'Q',
      keyConversationId: 12,
      savedAt: 1,
      ...extra,
    })

  it('is saved and read back next to its key', () => {
    expect(saveDraft(12, 'a@x.com', bound({ newAttemptOffer: true }))).toBe(true)

    expect(readDraft(12, 'a@x.com')).toMatchObject({ key: 'k-1', newAttemptOffer: true })
  })

  it('is false when it was not asked for', () => {
    saveDraft(12, 'a@x.com', bound())
    expect(readDraft(12, 'a@x.com').newAttemptOffer).toBe(false)
    expect(JSON.parse(sessionStorage.getItem(entryName(12)))).not.toHaveProperty('newAttemptOffer')
  })

  it('an entry saved before the field existed is still valid and has no offer', () => {
    sessionStorage.setItem(entryName(12), raw())

    expect(readDraft(12, 'a@x.com')).toMatchObject({ key: 'k-1', newAttemptOffer: false })
  })

  it.each([['"yes"'], ['1'], ['null'], ['[]'], ['{}'], ['"true"']])(
    'a value of %s means no offer, and the draft is kept',
    (value) => {
      sessionStorage.setItem(entryName(12), raw({ newAttemptOffer: JSON.parse(value) }))

      expect(readDraft(12, 'a@x.com')).toMatchObject({ key: 'k-1', newAttemptOffer: false })
    },
  )

  it('is always false without a key, saved or read', () => {
    saveDraft(12, 'a@x.com', draft({ newAttemptOffer: true }))
    expect(readDraft(12, 'a@x.com').newAttemptOffer).toBe(false)

    sessionStorage.setItem(entryName(12), raw({ key: null, newAttemptOffer: true }))
    expect(readDraft(12, 'a@x.com')).toMatchObject({ key: null, newAttemptOffer: false })
  })

  it('is replaced by the next save of the same scope', () => {
    saveDraft(12, 'a@x.com', bound({ newAttemptOffer: true }))
    saveDraft(12, 'a@x.com', bound({ key: 'k-2' }))

    expect(readDraft(12, 'a@x.com')).toMatchObject({ key: 'k-2', newAttemptOffer: false })
  })
})

describe('a save that does not hold', () => {
  const proto = () => Object.getPrototypeOf(sessionStorage)
  const bound = (key) => draft({ key, keyQuestion: 'Q', keyConversationId: null })

  it('a setItem that throws leaves the earlier entry as it was and reports false', () => {
    saveDraft('new', 'a@x.com', bound('k-1'))
    const before = sessionStorage.getItem(entryName('new'))

    vi.spyOn(proto(), 'setItem').mockImplementation(() => {
      throw new DOMException('quota', 'QuotaExceededError')
    })

    expect(saveDraft('new', 'a@x.com', bound('k-2'))).toBe(false)
    expect(sessionStorage.getItem(entryName('new'))).toBe(before)
  })

  it('a value that does not read back reports false and puts the earlier entry back', () => {
    saveDraft('new', 'a@x.com', bound('k-1'))
    const before = sessionStorage.getItem(entryName('new'))
    const real = proto().setItem

    // The first write after this is silently altered; the restoring write is honest.
    let calls = 0
    vi.spyOn(proto(), 'setItem').mockImplementation(function (name, value) {
      calls += 1
      return real.call(this, name, calls === 1 ? `${value} ` : value)
    })

    expect(saveDraft('new', 'a@x.com', bound('k-2'))).toBe(false)
    expect(sessionStorage.getItem(entryName('new'))).toBe(before)
  })

  it('with no earlier entry a value that does not read back leaves nothing', () => {
    vi.spyOn(proto(), 'setItem').mockImplementation(() => {})

    expect(saveDraft('new', 'a@x.com', bound('k-1'))).toBe(false)
    expect(sessionStorage.getItem(entryName('new'))).toBeNull()
  })

  it('without an owner it reports false and writes nothing', () => {
    expect(saveDraft('new', null, bound('k-1'))).toBe(false)
    expect(sessionStorage.length).toBe(0)
  })
})

describe('a refused save puts the earlier entry back, and says so honestly', () => {
  const proto = () => Object.getPrototypeOf(sessionStorage)
  const bound = (key) => draft({ key, keyQuestion: 'Q', keyConversationId: null })
  const realGet = Object.getPrototypeOf(sessionStorage).getItem
  const realSet = Object.getPrototypeOf(sessionStorage).setItem

  // Records every value written to the draft entry, in order.
  const recordWrites = () => {
    const writes = []

    vi.spyOn(proto(), 'setItem').mockImplementation(function (name, value) {
      writes.push(value)
      return realSet.call(this, name, value)
    })

    return writes
  }

  // Makes the n-th read of the draft entry (1 is the read of the earlier entry) throw.
  const throwOnRead = (n) => {
    let reads = 0

    vi.spyOn(proto(), 'getItem').mockImplementation(function (name) {
      if (name === entryName('new')) {
        reads += 1
        if (reads === n) {
          throw new Error('read-back failed')
        }
      }
      return realGet.call(this, name)
    })
  }

  it('K1 stored, K2 written, the read-back throws: K1 is put back and verified', () => {
    saveDraft('new', 'a@x.com', bound('k-1'))
    const k1 = sessionStorage.getItem(entryName('new'))
    const writes = recordWrites()
    throwOnRead(2)

    expect(saveDraft('new', 'a@x.com', bound('k-2'))).toBe(false)

    expect(writes).toHaveLength(2)
    expect(JSON.parse(writes[0]).key).toBe('k-2')
    expect(writes[1]).toBe(k1)
    expect(sessionStorage.getItem(entryName('new'))).toBe(k1)
    expect(readDraft('new', 'a@x.com').key).toBe('k-1')
  })

  it('K1 stored, the read-back differs: K1 is put back and verified', () => {
    saveDraft('new', 'a@x.com', bound('k-1'))
    const k1 = sessionStorage.getItem(entryName('new'))
    const writes = []
    let calls = 0

    vi.spyOn(proto(), 'setItem').mockImplementation(function (name, value) {
      calls += 1
      writes.push(value)
      return realSet.call(this, name, calls === 1 ? `${value} ` : value)
    })

    expect(saveDraft('new', 'a@x.com', bound('k-2'))).toBe(false)

    expect(writes[1]).toBe(k1)
    expect(sessionStorage.getItem(entryName('new'))).toBe(k1)
  })

  it('the write itself throws: the earlier entry is still checked and stays', () => {
    saveDraft('new', 'a@x.com', bound('k-1'))
    const k1 = sessionStorage.getItem(entryName('new'))

    vi.spyOn(proto(), 'setItem').mockImplementation(() => {
      throw new DOMException('quota', 'QuotaExceededError')
    })

    expect(saveDraft('new', 'a@x.com', bound('k-2'))).toBe(false)
    expect(sessionStorage.getItem(entryName('new'))).toBe(k1)
  })

  it('nothing stored before and the read-back throws: no entry remains', () => {
    const writes = recordWrites()
    throwOnRead(2)

    expect(saveDraft('new', 'a@x.com', bound('k-2'))).toBe(false)

    expect(writes).toHaveLength(1)
    expect(sessionStorage.getItem(entryName('new'))).toBeNull()
    expect(readDraft('new', 'a@x.com')).toBeNull()
  })

  it('the earlier entry cannot be read: nothing is written at all', () => {
    saveDraft('new', 'a@x.com', bound('k-1'))
    const k1 = sessionStorage.getItem(entryName('new'))
    const writes = recordWrites()
    throwOnRead(1)

    expect(saveDraft('new', 'a@x.com', bound('k-2'))).toBe(false)

    expect(writes).toHaveLength(0)
    expect(sessionStorage.getItem(entryName('new'))).toBe(k1)
  })

  it('putting the entry back fails too: the save still reports false and never says it succeeded', () => {
    saveDraft('new', 'a@x.com', bound('k-1'))
    let writes = 0

    vi.spyOn(proto(), 'setItem').mockImplementation(function (name, value) {
      writes += 1
      if (writes > 1) {
        throw new Error('storage broke after the first write')
      }
      return realSet.call(this, name, value)
    })
    throwOnRead(2)

    expect(saveDraft('new', 'a@x.com', bound('k-2'))).toBe(false)
    expect(writes).toBe(2)
  })

  it('a restoring write that silently does not take also reports false', () => {
    saveDraft('new', 'a@x.com', bound('k-1'))
    const k1 = sessionStorage.getItem(entryName('new'))
    let writes = 0

    vi.spyOn(proto(), 'setItem').mockImplementation(function (name, value) {
      writes += 1
      if (writes === 1) {
        return realSet.call(this, name, value)
      }
      // the restoring write is lost: K2 stays
      return undefined
    })
    throwOnRead(2)

    expect(saveDraft('new', 'a@x.com', bound('k-2'))).toBe(false)
    expect(sessionStorage.getItem(entryName('new'))).not.toBe(k1)
  })

  describe('restoreEntry', () => {
    it('reports true only when the entry is verified to be what it was', () => {
      sessionStorage.setItem(entryName('new'), 'changed')
      expect(restoreEntry(entryName('new'), 'earlier')).toBe(true)
      expect(sessionStorage.getItem(entryName('new'))).toBe('earlier')

      expect(restoreEntry(entryName('new'), null)).toBe(true)
      expect(sessionStorage.getItem(entryName('new'))).toBeNull()
    })

    it('reports false when the write throws, when it is lost, and when the read throws', () => {
      vi.spyOn(proto(), 'setItem').mockImplementation(() => {
        throw new Error('no')
      })
      expect(restoreEntry(entryName('new'), 'earlier')).toBe(false)

      vi.restoreAllMocks()
      vi.spyOn(proto(), 'setItem').mockImplementation(() => {})
      expect(restoreEntry(entryName('new'), 'earlier')).toBe(false)

      vi.restoreAllMocks()
      vi.spyOn(proto(), 'getItem').mockImplementation(() => {
        throw new Error('no')
      })
      expect(restoreEntry(entryName('new'), null)).toBe(false)
    })
  })
})
