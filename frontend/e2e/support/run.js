/* global process */
// Settings of the browser smoke run (F1.9.3b), read from the environment of the Playwright process.
//
//   E2E_STAGE     must be exactly "b" for the 3b group; anything else (or unset) skips the group
//   E2E_RUN_ID    10-20 characters, lowercase letters and digits only; new for every full cycle
//   E2E_PASSWORD  12-72 printable ASCII characters, no spaces (the backend allows 8-72 and bcrypt
//                 counts bytes, so ASCII keeps characters and bytes equal)
//
// The same E2E_RUN_ID and E2E_PASSWORD are used by 3b and 3c. A run id is never reused: the backend
// identifies a user by email only, so a re-registered address would make an old token valid again.
//
// An error here names the variable, never its value.

export const BASE_URL = 'http://localhost:5173'
export const API_BASE = 'http://localhost:8000/api/v1'

const RUN_ID_PATTERN = /^[a-z0-9]{10,20}$/
const PASSWORD_PATTERN = /^[\x21-\x7e]{12,72}$/
const EMAIL_DOMAIN = 'example.com'
const ACCOUNT_LETTERS = ['a', 'b', 'c']

export const STAGE = process.env.E2E_STAGE ?? ''

/**
 * The email of one smoke account. Lowercase on purpose: the backend lowercases emails, and the
 * identity checks compare them exactly.
 *
 * @param {string} runId
 * @param {'a' | 'b' | 'c'} account
 */
export function emailFor(runId, account) {
  if (typeof runId !== 'string' || !RUN_ID_PATTERN.test(runId) || !ACCOUNT_LETTERS.includes(account)) {
    throw new Error('Cannot build a smoke-account email: invalid run id or account letter.')
  }

  return `smoke-${runId}-${account}@${EMAIL_DOMAIN}`
}

/**
 * Validates the environment and returns the settings of this run. Throws one error listing every
 * problem (by variable name only).
 */
export function readRunConfig() {
  const problems = []

  if (STAGE !== 'b') {
    problems.push('E2E_STAGE must be exactly "b"')
  }

  const runId = process.env.E2E_RUN_ID ?? ''
  if (!RUN_ID_PATTERN.test(runId)) {
    problems.push('E2E_RUN_ID must be 10-20 characters: lowercase letters and digits only')
  }

  const password = process.env.E2E_PASSWORD ?? ''
  if (!PASSWORD_PATTERN.test(password)) {
    problems.push('E2E_PASSWORD must be 12-72 printable ASCII characters with no spaces')
  }

  if (problems.length > 0) {
    throw new Error(`Invalid smoke-run settings: ${problems.join('; ')}.`)
  }

  return Object.freeze({
    runId,
    password,
    emails: Object.freeze({
      a: emailFor(runId, 'a'),
      b: emailFor(runId, 'b'),
      c: emailFor(runId, 'c'),
    }),
  })
}
