// Runs once before every test file (see setupFiles in vitest.config.js).
import '@testing-library/jest-dom/vitest'
import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach, vi } from 'vitest'

// Makes the browser storage that code under test sees be jsdom's own.
//
// Why this is needed: Vitest copies jsdom's window properties onto the Node global, but it skips
// any name that Node already defines itself (unless the name is on its own short list, and the
// storage names are not). Node 25 and later define `localStorage` and `sessionStorage` globally.
// Without the `--localstorage-file` flag Node's `localStorage` is `undefined` (and reading it
// prints an ExperimentalWarning), and Node's `sessionStorage` is a different, in-memory object
// that is not jsdom's. So on Node 26 an unqualified `localStorage` (as api.js uses) was
// `undefined` inside the tests.
//
// The fix replaces those two globals with jsdom's own Storage objects. It runs once per test file
// at load time and is a plain property definition, not `vi.stubGlobal`, so the per-test
// `unstubGlobals` reset in vitest.config.js never touches it. Node's own getters are replaced
// without being read, so nothing is suppressed and Node's warning is not triggered by this code.
// On Node versions that do not predefine these globals the result is the same.
function exposeJsdomStorage() {
  const jsdomWindow = globalThis.jsdom?.window
  if (!jsdomWindow) {
    throw new Error(
      'setup.js: the jsdom instance is not available as globalThis.jsdom. ' +
        'Check `environment: "jsdom"` in vitest.config.js.',
    )
  }
  for (const name of ['localStorage', 'sessionStorage']) {
    Object.defineProperty(globalThis, name, {
      value: jsdomWindow[name],
      configurable: true,
      enumerable: true,
      writable: true,
    })
  }
}

exposeJsdomStorage()

// Puts the shared browser-like environment back to a blank state. It is exported so that one
// harness test can call it directly and check what it does; afterEach below calls it after every
// test, so no test can see what an earlier one left behind.
export function resetTestEnvironment() {
  cleanup() // unmounts everything React Testing Library rendered (automatic only with globals on)
  localStorage.clear()
  sessionStorage.clear()
  window.history.replaceState({}, '', '/')
}

// No test may reach a real server: a backend may be running on localhost:8000 while the tests
// run. A test that needs fetch replaces this with its own stub (vi.stubGlobal). Vitest's
// `unstubGlobals` removes such a stub at the start of the next test, before this hook runs, and
// this hook then installs the guard again.
beforeEach(() => {
  vi.stubGlobal('fetch', () => Promise.reject(new Error('Unexpected network call in a test')))
})

afterEach(() => {
  resetTestEnvironment()
})
