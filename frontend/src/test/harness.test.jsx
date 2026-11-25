// Proves that the test tooling itself works. It tests no DocuMind code.
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { describe, expect, it, vi } from 'vitest'

import { resetTestEnvironment } from './setup.js'

function Counter() {
  const [count, setCount] = useState(0)

  return (
    <button type="button" onClick={() => setCount((previous) => previous + 1)}>
      Count: {count}
    </button>
  )
}

describe('test environment', () => {
  it('runs in a browser-like jsdom environment at the Vite dev origin', () => {
    expect(typeof window).toBe('object')
    expect(document.body).toBeInTheDocument()
    expect(window.location.origin).toBe('http://localhost:5173')

    localStorage.setItem('probe', '1')
    expect(localStorage.getItem('probe')).toBe('1')
  })

  // Regression test for Node 25+, which defines its own global localStorage/sessionStorage that
  // Vitest does not replace (see exposeJsdomStorage in setup.js). Code under test, such as the
  // unqualified `localStorage` in api.js, must get jsdom's storage on every Node version.
  it('gives code under test the jsdom storage objects, not Node built-in Web Storage', () => {
    const jsdomWindow = globalThis.jsdom.window

    expect(localStorage).toBe(jsdomWindow.localStorage)
    expect(sessionStorage).toBe(jsdomWindow.sessionStorage)
    expect(window.localStorage).toBe(jsdomWindow.localStorage)
    expect(window.sessionStorage).toBe(jsdomWindow.sessionStorage)

    localStorage.setItem('shared', 'yes')
    expect(jsdomWindow.localStorage.getItem('shared')).toBe('yes')
  })

  it('keeps the storage objects when vitest removes stubbed globals', () => {
    vi.stubGlobal('somethingElse', 1)
    vi.unstubAllGlobals()

    expect(localStorage).toBeDefined()
    expect(sessionStorage).toBeDefined()
    localStorage.setItem('after-unstub', '1')
    expect(localStorage.getItem('after-unstub')).toBe('1')
  })

  it('provides the jest-dom matchers', () => {
    render(<button disabled>Go</button>)

    expect(screen.getByRole('button', { name: 'Go' })).toBeDisabled()
  })

  it('renders a React 19 component and reacts to a real user interaction', async () => {
    const user = userEvent.setup()
    render(<Counter />)

    await user.click(screen.getByRole('button', { name: 'Count: 0' }))

    expect(screen.getByRole('button', { name: 'Count: 1' })).toBeInTheDocument()
  })

  it('refuses real network calls unless a test stubs fetch itself', async () => {
    await expect(fetch('http://localhost:8000/api/v1/health')).rejects.toThrow(
      'Unexpected network call in a test',
    )
  })
})

describe('resetTestEnvironment', () => {
  it('unmounts rendered output, empties both storages and returns the URL to "/"', () => {
    render(<p>leftover</p>)
    localStorage.setItem('a', '1')
    sessionStorage.setItem('b', '2')
    window.history.pushState({}, '', '/somewhere')

    resetTestEnvironment()

    expect(screen.queryByText('leftover')).not.toBeInTheDocument()
    expect(localStorage).toHaveLength(0)
    expect(sessionStorage).toHaveLength(0)
    expect(window.location.pathname).toBe('/')
  })
})

// The ONE deliberate order dependency in the suite. Vitest runs the tests of a file one after
// another in the order written, so the second test can only pass if the afterEach hook in
// setup.js really ran after the first one. Every other test is independent of test order.
describe('afterEach isolation (order-dependent by design)', () => {
  it('step 1: leaves a rendered element and storage entries behind', () => {
    render(<p>left by step 1</p>)
    localStorage.setItem('left-by-step-1', 'x')
    sessionStorage.setItem('left-by-step-1', 'x')
    window.history.pushState({}, '', '/left-by-step-1')

    expect(screen.getByText('left by step 1')).toBeInTheDocument()
  })

  it('step 2: sees none of it', () => {
    expect(screen.queryByText('left by step 1')).not.toBeInTheDocument()
    expect(localStorage.getItem('left-by-step-1')).toBeNull()
    expect(sessionStorage.getItem('left-by-step-1')).toBeNull()
    expect(window.location.pathname).toBe('/')
  })
})
