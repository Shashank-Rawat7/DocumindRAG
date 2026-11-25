// The source panel of one citation: what it shows for each state, plain-text handling of the
// untrusted passage, Retry and Close, and focus. It makes no request; the state is handed in.
import { fireEvent, render, screen } from '@testing-library/react'
import { Fragment, StrictMode } from 'react'
import { describe, expect, it, vi } from 'vitest'

import CitationSource from './CitationSource'
import { describeSpanFailure } from './conversationData'

const SOURCE = { filename: 'handbook.pdf', pages: null, text: 'The cited passage.' }

// A failure the way the hook will hand it over: the real describeSpanFailure of an error kind.
const failureOf = (kind, status = 0) => describeSpanFailure({ kind, status })

function panel(props = {}) {
  return (
    <CitationSource
      id="citation-source-test"
      marker={3}
      status="ready"
      source={SOURCE}
      onClose={() => {}}
      onRetry={() => {}}
      {...props}
    />
  )
}

const heading = () => screen.getByRole('heading', { level: 2 })
const retry = () => screen.queryByRole('button', { name: 'Retry' })
const close = () => screen.getByRole('button', { name: 'Close' })

describe('the panel itself', () => {
  it('is a region named by its heading, with the id it was given', () => {
    render(panel())
    const region = screen.getByRole('region', { name: 'Source [3]' })

    expect(region).toHaveAttribute('id', 'citation-source-test')
    expect(heading()).toHaveTextContent('Source [3]')
    expect(heading()).toHaveAttribute('id', 'citation-source-test-heading')
    expect(region).toHaveAttribute('aria-labelledby', 'citation-source-test-heading')
  })

  it('names itself without a marker when the marker is not a positive whole number', () => {
    for (const marker of [undefined, null, 0, -1, 1.5, '3']) {
      const { unmount } = render(panel({ marker }))
      expect(heading()).toHaveTextContent(/^Source$/)
      unmount()
    }
  })

  it('makes up its own id when none is given, and still names the region', () => {
    render(panel({ id: undefined }))
    const region = screen.getByRole('region', { name: 'Source [3]' })

    expect(region.id).not.toBe('')
    expect(region.getAttribute('aria-labelledby')).toBe(heading().id)
  })

  it('makes no network request', () => {
    const fetchSpy = vi.fn(async () => new Response('{}'))
    vi.stubGlobal('fetch', fetchSpy)

    const { rerender } = render(panel({ status: 'loading' }))
    rerender(panel())
    rerender(panel({ status: 'error', failure: failureOf('network') }))

    expect(fetchSpy).not.toHaveBeenCalled()
  })
})

describe('loading', () => {
  it('says so in a polite status, with no passage, no Retry, and a Close button', () => {
    render(panel({ status: 'loading', source: undefined }))

    expect(screen.getByRole('status')).toHaveTextContent('Loading source text...')
    expect(screen.queryByText('Document:')).not.toBeInTheDocument()
    expect(retry()).not.toBeInTheDocument()
    expect(close()).toBeEnabled()
  })

  it('treats an unknown status as loading', () => {
    render(panel({ status: 'whatever' }))
    expect(screen.getByRole('status')).toHaveTextContent('Loading source text...')
  })
})

describe('a retrieved passage', () => {
  it('shows the document, the passage and Close, and nothing is announced', () => {
    const { container } = render(panel())

    expect(container.querySelector('bdi')).toHaveTextContent('handbook.pdf')
    expect(screen.getByText('The cited passage.')).toBeInTheDocument()
    expect(screen.getByRole('status')).toBeEmptyDOMElement()
    expect(retry()).not.toBeInTheDocument()
    expect(close()).toBeInTheDocument()
  })

  it('adds the pages after the document name, only when it was given some', () => {
    const { container, rerender } = render(panel({ source: { ...SOURCE, pages: 'pages 3–4' } }))
    expect(container.querySelector('p').textContent).toBe('Document: handbook.pdf, pages 3–4')

    rerender(panel({ source: { ...SOURCE, pages: null } }))
    expect(container.querySelector('p').textContent).toBe('Document: handbook.pdf')

    rerender(panel({ source: { ...SOURCE, pages: 7 } }))
    expect(container.querySelector('p').textContent).toBe('Document: handbook.pdf')
  })

  it('shows the passage and the file name as plain text, never as HTML or Markdown', () => {
    const text = '<b>bold</b> <img src=x onerror=alert(1)> **x** [link](http://example.com) [1]'
    const filename = '<script>alert(1)</script>.pdf'
    const { container } = render(panel({ source: { filename, pages: null, text } }))

    expect(container.querySelector('b, img, script, a, strong:not(:first-of-type)')).toBeNull()
    expect(container.querySelectorAll('strong')).toHaveLength(1) // only the "Document:" label
    expect(screen.getByText(text)).toBeInTheDocument()
    expect(container.querySelector('bdi').textContent).toBe(filename)
  })

  it('keeps line breaks and spaces (pre-wrap) and lets long words wrap', () => {
    const text = 'line one\n\n  indented line two\r\nline three'
    render(panel({ source: { ...SOURCE, text } }))

    const passage = screen.getByText((content, node) => node.tagName === 'P' && node.textContent === text)
    expect(passage.style.whiteSpace).toBe('pre-wrap')
    expect(passage.style.overflowWrap).toBe('anywhere')
    expect(passage).toHaveAttribute('dir', 'auto')
  })

  it('shows a whitespace-only passage without failing', () => {
    render(panel({ source: { ...SOURCE, text: '   \n ' } }))
    expect(screen.queryByText(/could not be loaded/)).not.toBeInTheDocument()
    expect(close()).toBeInTheDocument()
  })

  it('shows nothing but the document, the pages and the passage, even if given more', () => {
    const { container } = render(
      panel({
        source: {
          ...SOURCE,
          pages: 'page 2',
          document_id: 4242,
          chunk_index: 31,
          start_offset: 17,
          span_sha256: 'a'.repeat(64),
          source_version: 9,
        },
      }),
    )

    expect(container.textContent).not.toMatch(/4242|31|17|a{64}|version/i)
  })

  it('shows an unexpected failure, not a blank panel, when "ready" has no usable passage', () => {
    for (const source of [
      undefined,
      null,
      {},
      { text: 'x' },
      { filename: 'f' },
      { filename: 'f', text: 5 },
      { filename: 5, text: 'x' },
      { filename: 'f', text: '' },
      { filename: '', text: 'x' },
      { filename: '   ', text: 'x' },
    ]) {
      const { unmount } = render(panel({ source }))
      expect(screen.getByRole('status')).toHaveTextContent('The source text could not be loaded. Try again.')
      expect(retry()).toBeInTheDocument()
      unmount()
    }
  })
})

describe('failures', () => {
  // [kind, status, whether Retry is offered]
  const CASES = [
    ['unauthorized', 401, false],
    ['not_found', 404, false],
    ['source_unavailable', 409, false],
    ['source_changed', 409, false],
    ['document_unavailable', 410, false],
    ['citation_integrity_error', 500, false],
    ['rate_limited', 429, true],
    ['network', 0, true],
    ['server_error', 500, true],
    ['something_new', 418, true],
  ]

  it.each(CASES)('%s: shows its own text and %s Retry', (kind, status, offersRetry) => {
    const failure = failureOf(kind, status)
    render(panel({ status: 'error', failure, source: undefined }))

    expect(screen.getByRole('status')).toHaveTextContent(failure.message)
    expect(failure.message).not.toBe('')
    expect(screen.queryByText('Document:')).not.toBeInTheDocument()
    expect(close()).toBeInTheDocument()
    expect(Boolean(retry())).toBe(offersRetry)
  })

  it('shows a 429 that the error model read as a quota failure as the rate limit', () => {
    render(panel({ status: 'error', failure: describeSpanFailure({ kind: 'quota_exceeded', status: 429 }) }))
    expect(screen.getByRole('status')).toHaveTextContent('Too many source requests')
    expect(retry()).toBeInTheDocument()
  })

  it('offers no Retry when no retry handler was given', () => {
    render(panel({ status: 'error', failure: failureOf('network'), onRetry: undefined }))
    expect(retry()).not.toBeInTheDocument()
    expect(close()).toBeInTheDocument()
  })

  it('shows an unexpected failure for a missing or malformed failure', () => {
    for (const failure of [undefined, null, 'x', {}, { outcome: 'network' }, { message: 'm' }, { outcome: 1, message: 2 }]) {
      const { unmount } = render(panel({ status: 'error', failure }))
      expect(screen.getByRole('status')).toHaveTextContent('The source text could not be loaded. Try again.')
      expect(retry()).toBeInTheDocument()
      unmount()
    }
  })

  it('shows only a recognised outcome with its own text: any other { outcome, message } is the unexpected-failure text', () => {
    const UNEXPECTED = 'The source text could not be loaded. Try again.'
    const rows = [
      { outcome: 'network', message: 'RAW BACKEND ERROR' },
      { outcome: 'unknown', message: 'RAW BACKEND ERROR' },
      { outcome: 'source_changed', message: 'source_changed' },
      { outcome: 'made_up', message: 'Something the backend said' },
      { outcome: 'made_up', message: UNEXPECTED },
      // Each text under another outcome's name.
      { outcome: 'network', message: failureOf('source_changed', 409).message },
      { outcome: 'document_gone', message: failureOf('network').message },
      // The right outcome, the text altered a little.
      { outcome: 'rate_limited', message: `${failureOf('rate_limited', 429).message} ` },
      { outcome: 'rate_limited', message: '' },
    ]

    for (const failure of rows) {
      const { container, unmount } = render(panel({ status: 'error', failure }))

      expect(screen.getByRole('status')).toHaveTextContent(UNEXPECTED)
      expect(container.textContent).not.toMatch(/RAW BACKEND ERROR|Something the backend said/)
      // It is the unexpected-failure path: Retry is offered, and the fallback text is shown once.
      expect(retry()).toBeInTheDocument()
      expect(container.querySelectorAll('[role="status"] p')).toHaveLength(1)
      unmount()
    }
  })

  it('shows every legitimate failure of describeSpanFailure as it is, unchanged', () => {
    const kinds = [
      ['unauthorized', 401],
      ['not_found', 404],
      ['source_unavailable', 409],
      ['source_changed', 409],
      ['document_unavailable', 410],
      ['citation_integrity_error', 500],
      ['rate_limited', 429],
      ['network', 0],
      ['server_error', 500],
    ]

    for (const [kind, status] of kinds) {
      const failure = failureOf(kind, status)
      const { unmount } = render(panel({ status: 'error', failure }))

      expect(screen.getByRole('status')).toHaveTextContent(failure.message)
      unmount()
    }
  })

  it('offers no Retry for a timeout, which the citation request cannot produce today', () => {
    const failure = failureOf('timeout')
    render(panel({ status: 'error', failure }))

    expect(failure.outcome).toBe('timeout')
    expect(screen.getByRole('status')).toHaveTextContent(failure.message)
    expect(retry()).not.toBeInTheDocument()
    expect(close()).toBeInTheDocument()
  })

  it('shows nothing of a raw error: only the failure message', () => {
    const failure = { ...failureOf('source_changed', 409), detail: 'source_changed', raw: 'RAW BACKEND TEXT' }
    const { container } = render(panel({ status: 'error', failure }))

    expect(container.textContent).not.toMatch(/RAW BACKEND TEXT|source_changed/)
  })

  it('shows no text for a cancelled request, and the panel still has its heading and Close', () => {
    render(panel({ status: 'error', failure: failureOf('aborted') }))
    expect(screen.getByRole('status')).toBeEmptyDOMElement()
    expect(close()).toBeInTheDocument()
  })
})

describe('Retry and Close', () => {
  it('Retry calls onRetry once, and not onClose', () => {
    const onRetry = vi.fn()
    const onClose = vi.fn()
    render(panel({ status: 'error', failure: failureOf('network'), onRetry, onClose }))

    fireEvent.click(retry())

    expect(onRetry).toHaveBeenCalledTimes(1)
    expect(onRetry).toHaveBeenCalledWith()
    expect(onClose).not.toHaveBeenCalled()
  })

  it('Close calls onClose once, and not onRetry', () => {
    const onRetry = vi.fn()
    const onClose = vi.fn()
    render(panel({ status: 'error', failure: failureOf('network'), onRetry, onClose }))

    fireEvent.click(close())

    expect(onClose).toHaveBeenCalledTimes(1)
    expect(onRetry).not.toHaveBeenCalled()
  })

  it('Close works with no handler', () => {
    render(panel({ onClose: undefined }))
    expect(() => fireEvent.click(close())).not.toThrow()
  })

  it('both are plain buttons that submit nothing', () => {
    render(panel({ status: 'error', failure: failureOf('network') }))
    expect(retry()).toHaveAttribute('type', 'button')
    expect(close()).toHaveAttribute('type', 'button')
  })

  it('moves focus to the heading when Retry is pressed, so it is not lost when the button goes', () => {
    const onRetry = vi.fn()
    const { rerender } = render(panel({ status: 'error', failure: failureOf('network'), onRetry }))

    retry().focus()
    expect(retry()).toHaveFocus()
    fireEvent.click(retry())
    expect(heading()).toHaveFocus()

    // The caller now shows the new request: the Retry button is gone, focus stays on the heading.
    rerender(panel({ status: 'loading', onRetry }))
    expect(retry()).not.toBeInTheDocument()
    expect(heading()).toHaveFocus()
  })
})

describe('Escape', () => {
  it.each([
    ['the heading', () => heading()],
    ['the Close button', () => close()],
    ['the Retry button', () => retry()],
    ['the passage', () => screen.getByText('The cited passage.')],
  ])('closes the panel once when pressed on %s', (name, target) => {
    const onClose = vi.fn()
    const failure = failureOf('network')
    // The Retry button exists only in a failure; the passage only in a result.
    const props = name === 'the Retry button' ? { status: 'error', failure, onClose } : { onClose }
    render(panel(props))

    fireEvent.keyDown(target(), { key: 'Escape' })

    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it('does not close for other keys', () => {
    const onClose = vi.fn()
    render(panel({ onClose }))

    for (const key of ['Enter', ' ', 'Tab', 'ArrowDown', 'a']) {
      fireEvent.keyDown(heading(), { key })
    }

    expect(onClose).not.toHaveBeenCalled()
  })

  it('does not close for an Escape pressed outside the panel', () => {
    const onClose = vi.fn()
    render(
      <>
        <button type="button">outside</button>
        {panel({ onClose })}
      </>,
    )

    fireEvent.keyDown(screen.getByRole('button', { name: 'outside' }), { key: 'Escape' })
    fireEvent.keyDown(document.body, { key: 'Escape' })

    expect(onClose).not.toHaveBeenCalled()
  })

  it('keeps the key to itself: it does not reach a parent handler', () => {
    const outer = vi.fn()
    const onClose = vi.fn()
    render(<div onKeyDown={outer}>{panel({ onClose })}</div>)

    fireEvent.keyDown(heading(), { key: 'Escape' })

    expect(onClose).toHaveBeenCalledTimes(1)
    expect(outer).not.toHaveBeenCalled()
  })

  it('does nothing while an input method is composing', () => {
    const onClose = vi.fn()
    render(panel({ onClose }))

    fireEvent.keyDown(heading(), { key: 'Escape', isComposing: true })

    expect(onClose).not.toHaveBeenCalled()
  })

  it('does not fail with no close handler', () => {
    render(panel({ onClose: undefined }))
    expect(() => fireEvent.keyDown(heading(), { key: 'Escape' })).not.toThrow()
  })
})

describe('focus', () => {
  it('puts focus on the heading when the panel opens (the heading is focusable by script only)', () => {
    render(panel({ status: 'loading' }))

    expect(heading()).toHaveFocus()
    expect(heading()).toHaveAttribute('tabindex', '-1')
  })

  it('puts focus on the heading of a new panel when another citation is shown (new key)', () => {
    const { rerender } = render(<StrictMode>
        <Fragment key="a">{panel({ marker: 1 })}</Fragment>
      </StrictMode>)
    expect(heading()).toHaveFocus()

    // The user moves on to something else, then the caller switches the citation.
    heading().blur()
    expect(heading()).not.toHaveFocus()
    rerender(<StrictMode>
        <Fragment key="b">{panel({ marker: 2 })}</Fragment>
      </StrictMode>)

    expect(heading()).toHaveTextContent('Source [2]')
    expect(heading()).toHaveFocus()
  })

  it('does not take focus again when the state changes in the same panel', () => {
    const { rerender } = render(panel({ status: 'loading' }))
    expect(heading()).toHaveFocus()

    close().focus()
    rerender(panel({ status: 'ready' }))
    expect(close()).toHaveFocus()

    rerender(panel({ status: 'error', failure: failureOf('network') }))
    expect(close()).toHaveFocus()
  })

  it('does not take focus from the page when it is rendered with other things on it', () => {
    render(
      <>
        <button type="button">before</button>
        {panel({ status: 'loading' })}
      </>,
    )
    // Opening is the one time it takes focus, on purpose.
    expect(heading()).toHaveFocus()
  })
})
