import { isValidElement, useMemo } from 'react'

import { splitAnswerText } from './citationText'

// How a message's text is shown. The text stays one pre-wrapped paragraph (React escapes it, so
// HTML in a message is shown as typed). In an assistant answer, each "[n]" that belongs to one of
// the message's citations is shown in bold, so it can be told from ordinary text. A "[n]" with no
// citation, or inside code, is ordinary text.
//
// Below an assistant answer that has citations, a Sources list names each one by the marker the
// reader sees in the text. A citation whose marker is not in the text (outside code) is listed too,
// and is said not to be marked in the answer, so nothing is made up about where it was cited. The
// list shows only the marker and, when the message has a valid page range, the pages: no document
// id, chunk, hash or code, and no file name (that needs the source request).
//
// Only assistant messages carry citations. A user message is plain text whatever it contains.
//
// INTERACTION. The citations can be opened when the page gives this component what it needs:
//
//   onOpenCitation(citation, trigger)  called when a citation is chosen, with
//                                      { messageId, ordinal, marker } and the button that was used
//   selectedOrdinal                    the ordinal of this message's citation that is open, or null
//   renderSource()                     returns the panel for the open citation, a React element to
//                                      be shown under the Sources list (see the panel contract)
//
// Without a usable `onOpenCitation` (or with a message that has no usable id) nothing here is a
// control: markers are plain bold text and the Sources list is plain text, exactly as before, so no
// button is ever shown that could do nothing. With it, every marker and every Sources entry is a
// native button (Enter and Space work, and each is in the tab order). All of them open the citation
// by its ORDINAL, never by the number shown: a marker is the n of "[n]" in the text and the
// ordinal is the citation's place in the message's list, and they differ. Every repeat of a marker
// is the same citation, and so is its entry in the Sources list.
//
// Each button says whether its citation is open (aria-expanded). A button names the panel in
// aria-controls only while that panel is on the page: a citation that is not open, or one whose
// panel was not rendered, never points at an element that does not exist.
//
// THE PANEL CONTRACT. This component, not the page, puts the id on the page: it wraps the panel in
// a <div> that carries the id (`citation-source-<messageId>`) and that is what aria-controls names.
// React cannot see what a custom component will put in the DOM, so no id can be trusted to arrive
// from inside the panel; a wrapper that this component renders itself always exists whenever a
// button points at it. `renderSource()` is therefore called with no argument and must NOT be given
// that id (it would be on the page twice). It counts as a panel only if it returns a React element;
// null, undefined, false, a string, a number, an array or any other value is not rendered, no wrapper
// is added, and no button says "expanded" or points anywhere.

// A button that looks like the text around it.
const MARKER_BUTTON_STYLE = {
  font: 'inherit',
  fontWeight: 'bold',
  padding: 0,
  margin: 0,
  border: 'none',
  background: 'none',
  color: 'inherit',
  textDecoration: 'underline',
  cursor: 'pointer',
}

const isPositiveInteger = (value) => Number.isInteger(value) && value > 0

function AnswerText({ message, onOpenCitation, selectedOrdinal = null, renderSource }) {
  const content = typeof message?.content === 'string' ? message.content : ''
  const isAssistant = message?.role === 'assistant'
  const citations = message?.citations

  const parts = useMemo(
    () => (isAssistant ? splitAnswerText(content, citations) : null),
    [isAssistant, content, citations],
  )

  if (parts === null) {
    return <p style={{ whiteSpace: 'pre-wrap' }}>{content}</p>
  }

  const messageId = message.id
  const interactive = typeof onOpenCitation === 'function' && isPositiveInteger(messageId)
  const panelId = `citation-source-${messageId}`

  // The panel of the open citation, only if it is one of this message's citations and the page
  // gave a way to render it, and only if what it returned is a React element (see the contract).
  const isSelectedHere =
    isPositiveInteger(selectedOrdinal) &&
    parts.sources.some((source) => source.ordinal === selectedOrdinal)
  const returned =
    interactive && isSelectedHere && typeof renderSource === 'function' ? renderSource() : null
  const hasPanel = isValidElement(returned)

  // The attributes that say whether one citation is open. Only the open one, and only while its
  // panel is rendered (inside the wrapper that has the id), is expanded and points at it.
  const stateOf = (ordinal) => {
    const expanded = hasPanel && ordinal === selectedOrdinal

    return expanded
      ? { 'aria-expanded': true, 'aria-controls': panelId }
      : { 'aria-expanded': false }
  }

  const open = (ordinal, marker) => (event) => {
    onOpenCitation({ messageId, ordinal, marker }, event.currentTarget)
  }

  return (
    <>
      <p style={{ whiteSpace: 'pre-wrap' }}>
        {parts.segments.map((segment, index) => {
          if (segment.type !== 'marker') {
            return segment.text
          }

          if (!interactive) {
            return (
              <span
                key={index}
                style={{ fontWeight: 'bold' }}
                data-citation-marker={segment.marker}
                data-citation-ordinal={segment.ordinal}
              >
                {segment.text}
              </span>
            )
          }

          return (
            <button
              key={index}
              type="button"
              style={MARKER_BUTTON_STYLE}
              data-citation-marker={segment.marker}
              data-citation-ordinal={segment.ordinal}
              aria-label={`Show source [${segment.marker}]`}
              onClick={open(segment.ordinal, segment.marker)}
              {...stateOf(segment.ordinal)}
            >
              {segment.text}
            </button>
          )
        })}
      </p>

      {parts.sources.length > 0 && (
        <div>
          <p id={`sources-${message.id}`}>
            <strong>Sources</strong>
          </p>
          <ul aria-labelledby={`sources-${message.id}`}>
            {parts.sources.map((source) => (
              <li key={source.ordinal} data-citation-ordinal={source.ordinal}>
                [{source.marker}] cited source
                {source.pages !== null && `, ${source.pages}`}
                {!source.referenced && ' (not marked in the answer text)'}
                {interactive && (
                  <>
                    {' '}
                    <button
                      type="button"
                      data-citation-source-ordinal={source.ordinal}
                      onClick={open(source.ordinal, source.marker)}
                      {...stateOf(source.ordinal)}
                    >
                      Show source [{source.marker}]
                    </button>
                  </>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}

      {hasPanel && <div id={panelId}>{returned}</div>}
    </>
  )
}

export default AnswerText
