import { useEffect, useId, useRef } from 'react'

import { describeSpanFailure } from './conversationData'

// The panel that shows the source passage of one citation, under the answer that cited it. It only
// SHOWS what it is given: it makes no request, keeps no result and knows nothing about the API.
// The caller (the hook of the next step) owns the request and passes the state:
//
//   status   'loading' | 'ready' | 'error' (anything else is shown as loading)
//   source   for 'ready': { filename, pages, text } as readCitationSpan returns it
//   failure  for 'error': { outcome, message } as describeSpanFailure returns it
//   marker   the n of "[n]", only for the heading
//   id       the id of the panel, so a trigger can name it in aria-controls
//   onClose  closes the panel; the caller puts focus back on the trigger it was opened from
//   onRetry  asks again for the same citation; without it no Retry button is offered
//
// The caller renders it with a key of the citation it shows, so a different citation is a new
// panel: that is what moves focus to the new heading (see the effect below).
//
// The passage and the file name come from an uploaded document and are untrusted. They are only
// ever text nodes (React escapes them): never HTML, never Markdown, never links.

// The failures that Retry is offered for: the ones that can pass by themselves or may have been
// one-off. The others (session ended, not found, source text missing or changed, document deleted,
// citation not verified) would fail the same way again, so there is no button for them.
const RETRYABLE_OUTCOMES = new Set(['rate_limited', 'network', 'unknown'])

const isPositiveInteger = (value) => Number.isInteger(value) && value > 0

// The failure texts the panel is willing to show: exactly the { outcome, message } pairs that
// describeSpanFailure produces, one per error kind it knows (the outcome of an unrecognised kind
// is 'unknown'). They are built from that function, not copied, so a reworded text there reaches
// the panel and the two can never drift apart.
const KNOWN_FAILURE_MESSAGES = new Map(
  [
    'aborted',
    'unauthorized',
    'not_found',
    'source_unavailable',
    'source_changed',
    'document_unavailable',
    'rate_limited',
    'citation_integrity_error',
    'network',
    'timeout',
    'unknown',
  ].map((kind) => {
    const { outcome, message } = describeSpanFailure({ kind })

    return [outcome, message]
  }),
)

// A failure the panel can show: only a recognised outcome together with its own exact text. This is
// the panel's own rule, not trust in the caller: any other { outcome, message }, however well
// formed (for example a raw backend message), and any other value at all, is shown as the
// unexpected-failure text, so nothing but these texts can reach the page.
function shownFailure(failure) {
  if (
    typeof failure?.outcome === 'string' &&
    typeof failure?.message === 'string' &&
    KNOWN_FAILURE_MESSAGES.get(failure.outcome) === failure.message
  ) {
    return { outcome: failure.outcome, message: failure.message }
  }

  return describeSpanFailure(null)
}

// The passage to show, or null when `source` is not what readCitationSpan returns: a non-empty
// string `text` (a whitespace-only passage is valid, so `text` is never trimmed) and a non-blank
// string `filename`.
function shownSource(source) {
  if (
    typeof source?.text !== 'string' ||
    source.text.length === 0 ||
    typeof source?.filename !== 'string' ||
    source.filename.trim() === ''
  ) {
    return null
  }

  return {
    filename: source.filename,
    text: source.text,
    pages: typeof source.pages === 'string' ? source.pages : null,
  }
}

function CitationSource({ id, marker, status, source, failure, onClose, onRetry }) {
  const generatedId = useId()
  const panelId = typeof id === 'string' && id !== '' ? id : generatedId
  const headingId = `${panelId}-heading`
  const headingRef = useRef(null)

  // Opening (or switching to another citation, which is a new panel) puts focus on the heading.
  // Nothing else does: a change from loading to the result must not take focus from the user.
  useEffect(() => {
    headingRef.current?.focus()
  }, [])

  const passage = status === 'ready' ? shownSource(source) : null
  const loading = status !== 'ready' && status !== 'error'
  let problem = null

  if (status === 'error') {
    problem = shownFailure(failure)
  } else if (status === 'ready' && passage === null) {
    // "Ready" without a usable passage is a bug of the caller: show an unexpected failure.
    problem = describeSpanFailure(null)
  }

  const canRetry = problem !== null && RETRYABLE_OUTCOMES.has(problem.outcome) && typeof onRetry === 'function'

  const handleKeyDown = (event) => {
    // Escape inside the panel closes it. (Keys pressed elsewhere never reach this handler.)
    if (event.key === 'Escape' && !event.nativeEvent?.isComposing) {
      event.preventDefault()
      event.stopPropagation()
      onClose?.()
    }
  }

  const handleRetry = () => {
    // The Retry button disappears while the request runs, so focus goes to the heading first
    // rather than to the page.
    headingRef.current?.focus()
    onRetry()
  }

  return (
    <section
      id={panelId}
      aria-labelledby={headingId}
      onKeyDown={handleKeyDown}
      className="source-panel"
    >
      <h2 id={headingId} ref={headingRef} tabIndex={-1}>
        {isPositiveInteger(marker) ? `Source [${marker}]` : 'Source'}
      </h2>

      {/* Always in the page, so that a screen reader announces the text put into it. The passage
          itself is not in a live region. */}
      <div role="status">
        {loading && <p>Loading source text...</p>}
        {problem !== null && problem.message !== '' && <p>{problem.message}</p>}
      </div>

      {passage !== null && (
        <>
          <p>
            <strong>Document:</strong> <bdi>{passage.filename}</bdi>
            {passage.pages !== null && `, ${passage.pages}`}
          </p>
          <p
            className="source-passage"
            dir="auto"
            style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}
          >
            {passage.text}
          </p>
        </>
      )}

      <div className="actions">
        {canRetry && (
          <button type="button" onClick={handleRetry}>
            Retry
          </button>
        )}

        <button type="button" onClick={() => onClose?.()}>
          Close
        </button>
      </div>
    </section>
  )
}

export default CitationSource
