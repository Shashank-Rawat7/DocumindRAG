import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { StrictMode, useState } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import ErrorBoundary from './ErrorBoundary'

const SECRET_MESSAGE = 'internal-failure-detail-do-not-show'

function Boom() {
  throw new Error(SECRET_MESSAGE)
}

function Fine() {
  return <p>CHILD CONTENT</p>
}

describe('ErrorBoundary', () => {
  beforeEach(() => {
    // React logs every caught render error to the console; that is expected noise here.
    // restoreMocks in vitest.config.js puts the real console.error back for the next test.
    vi.spyOn(console, 'error').mockImplementation(() => {})
  })

  it('renders its children when nothing throws', () => {
    render(
      <ErrorBoundary>
        <Fine />
      </ErrorBoundary>,
    )

    expect(screen.getByText('CHILD CONTENT')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Reload page' })).not.toBeInTheDocument()
  })

  it('shows the fallback instead of an empty page when a child throws while rendering', () => {
    render(
      <ErrorBoundary>
        <Boom />
      </ErrorBoundary>,
    )

    expect(screen.getByRole('alert')).toBeInTheDocument()
    expect(screen.getByRole('heading', { level: 1, name: 'Something went wrong' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Reload page' })).toBeEnabled()
  })

  it('does not show the exception message or a stack trace', () => {
    const { container } = render(
      <ErrorBoundary>
        <Boom />
      </ErrorBoundary>,
    )

    const shown = container.textContent + container.innerHTML
    expect(shown).not.toContain(SECRET_MESSAGE)
    expect(shown).not.toContain('Boom')
    expect(shown).not.toMatch(/\bat\s+\S+\s*\(/) // "at Function (file:line)" stack lines
    expect(shown).not.toMatch(/\.jsx?:\d+/)
  })

  it('does not hide the failure from the rest of the page: siblings outside the boundary stay', () => {
    render(
      <>
        <p>OUTSIDE</p>
        <ErrorBoundary>
          <Boom />
        </ErrorBoundary>
      </>,
    )

    expect(screen.getByText('OUTSIDE')).toBeInTheDocument()
    expect(screen.getByRole('alert')).toBeInTheDocument()
  })

  it('reloads the page through onReload when the button is pressed', async () => {
    const onReload = vi.fn()
    const user = userEvent.setup()
    render(
      <ErrorBoundary onReload={onReload}>
        <Boom />
      </ErrorBoundary>,
    )

    await user.click(screen.getByRole('button', { name: 'Reload page' }))

    expect(onReload).toHaveBeenCalledTimes(1)
  })

  it('reloads with window.location.reload by default', async () => {
    const reload = vi.fn()
    // jsdom's real location.reload is not implemented, so the whole location is replaced for
    // this test. vitest.config.js (unstubGlobals) puts it back before the next test.
    vi.stubGlobal('location', { ...window.location, reload })
    const user = userEvent.setup()
    render(
      <ErrorBoundary>
        <Boom />
      </ErrorBoundary>,
    )

    await user.click(screen.getByRole('button', { name: 'Reload page' }))

    expect(reload).toHaveBeenCalledTimes(1)
  })

  describe('under StrictMode', () => {
    it('renders its children normally', () => {
      render(
        <StrictMode>
          <ErrorBoundary>
            <Fine />
          </ErrorBoundary>
        </StrictMode>,
      )

      expect(screen.getByText('CHILD CONTENT')).toBeInTheDocument()
      expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    })

    it('shows the same single fallback when a child throws (render runs twice in development)', () => {
      render(
        <StrictMode>
          <ErrorBoundary>
            <Boom />
          </ErrorBoundary>
        </StrictMode>,
      )

      expect(screen.getAllByRole('alert')).toHaveLength(1)
      expect(screen.getAllByRole('button', { name: 'Reload page' })).toHaveLength(1)
      expect(document.body.textContent).not.toContain(SECRET_MESSAGE)
    })
  })

  it('stays in the fallback after a re-render of the parent (it does not retry by itself)', async () => {
    function Parent() {
      const [count, setCount] = useState(0)
      return (
        <>
          <button type="button" onClick={() => setCount(count + 1)}>
            rerender {count}
          </button>
          <ErrorBoundary>
            <Boom />
          </ErrorBoundary>
        </>
      )
    }
    const user = userEvent.setup()
    render(<Parent />)

    await user.click(screen.getByRole('button', { name: 'rerender 0' }))

    expect(screen.getByRole('alert')).toBeInTheDocument()
  })
})
