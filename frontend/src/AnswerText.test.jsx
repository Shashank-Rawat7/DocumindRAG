// How a message's text is shown: markers marked, a Sources list, user messages left alone, and
// nothing requested from the server while rendering. Without an `onOpenCitation` nothing is a
// control; with one, every marker and Sources entry is a button that opens the citation by its
// ordinal, and the open one says so (aria-expanded / aria-controls).
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { StrictMode } from 'react'
import { describe, expect, it, vi } from 'vitest'

import AnswerText from './AnswerText'

const cite = (ordinal, marker, extra = {}) => ({
  ordinal,
  marker,
  document_id: 4242,
  chunk_index: 31,
  start_offset: 0,
  end_offset: 5,
  page_start: null,
  page_end: null,
  span_sha256: 'a'.repeat(64),
  source_version: 1,
  source_sha256: 'b'.repeat(64),
  ...extra,
})

const answer = (content, citations, extra = {}) => ({
  id: 2,
  seq: 2,
  role: 'assistant',
  content,
  created_at: '2026-01-01T12:00:00Z',
  citations,
  ...extra,
})

const markerNodes = (container) => [...container.querySelectorAll('[data-citation-marker]')]

describe('an assistant answer without citations', () => {
  it('is one paragraph, with a marker that cites nothing left as text', () => {
    const { container } = render(<AnswerText message={answer('See [1] and [2].\nNext line.', [])} />)
    const paragraph = container.querySelector('p')

    expect(paragraph.textContent).toBe('See [1] and [2].\nNext line.')
    expect(markerNodes(container)).toEqual([])
    expect(screen.queryByText('Sources')).not.toBeInTheDocument()
    expect(screen.queryByRole('list')).not.toBeInTheDocument()
  })

  it('shows HTML as typed', () => {
    const { container } = render(<AnswerText message={answer('a <b>not bold</b>', [])} />)
    expect(container.textContent).toBe('a <b>not bold</b>')
    expect(container.querySelector('b')).toBeNull()
  })
})

describe('an assistant answer with citations', () => {
  it('marks each marker in bold and keeps the text exactly', () => {
    const { container } = render(<AnswerText message={answer('Fact [1], and more [2].', [cite(1, 1), cite(2, 2)])} />)
    const nodes = markerNodes(container)

    expect(container.querySelector('p').textContent).toBe('Fact [1], and more [2].')
    expect(nodes.map((node) => node.textContent)).toEqual(['[1]', '[2]'])
    expect(nodes.every((node) => node.style.fontWeight === 'bold')).toBe(true)
  })

  it('maps a marker to the citation ordinal, not to the marker', () => {
    const { container } = render(
      <AnswerText message={answer('b [2] then a [1] and [2].', [cite(1, 2), cite(2, 1)])} />,
    )
    const nodes = markerNodes(container)

    expect(nodes.map((node) => [node.textContent, node.dataset.citationMarker, node.dataset.citationOrdinal])).toEqual([
      ['[2]', '2', '1'],
      ['[1]', '1', '2'],
      ['[2]', '2', '1'],
    ])
  })

  it('gives repeated occurrences of one marker the same citation', () => {
    const { container } = render(<AnswerText message={answer('[7] x [7]', [cite(3, 7)])} />)
    expect(markerNodes(container).map((node) => node.dataset.citationOrdinal)).toEqual(['3', '3'])
  })

  it('makes nothing focusable or clickable', () => {
    const { container } = render(<AnswerText message={answer('Fact [1].', [cite(1, 1)])} />)

    expect(screen.queryByRole('button')).not.toBeInTheDocument()
    expect(screen.queryByRole('link')).not.toBeInTheDocument()
    expect(container.querySelector('a, button, [tabindex], [role="button"], [onclick]')).toBeNull()
    for (const node of markerNodes(container)) {
      expect(node.tagName).toBe('SPAN')
    }
  })

  it('lists the sources under the answer, named by marker, in an accessibly named list', () => {
    render(<AnswerText message={answer('A [3] and B [1].', [cite(1, 3), cite(2, 1)], { id: 8 })} />)

    const list = screen.getByRole('list', { name: 'Sources' })
    const items = within(list).getAllByRole('listitem')

    expect(items.map((item) => item.textContent)).toEqual(['[3] cited source', '[1] cited source'])
  })

  it('adds the pages only for a valid range', () => {
    render(
      <AnswerText
        message={answer('[1] [2] [3] [4]', [
          cite(1, 1, { page_start: 4, page_end: 4 }),
          cite(2, 2, { page_start: 3, page_end: 4 }),
          cite(3, 3, { page_start: 3, page_end: null }),
          cite(4, 4, { page_start: 9, page_end: 2 }),
        ])}
      />,
    )

    expect(screen.getAllByRole('listitem').map((item) => item.textContent)).toEqual([
      '[1] cited source, page 4',
      '[2] cited source, pages 3–4',
      '[3] cited source',
      '[4] cited source',
    ])
  })

  it('lists a citation that has no marker in the text, and says so', () => {
    const { container } = render(<AnswerText message={answer('Text only [1].', [cite(1, 1), cite(2, 5)])} />)

    expect(markerNodes(container).map((node) => node.textContent)).toEqual(['[1]'])
    expect(screen.getAllByRole('listitem').map((item) => item.textContent)).toEqual([
      '[1] cited source',
      '[5] cited source (not marked in the answer text)',
    ])
  })

  it('leaves a marker with no citation, and one inside code, as plain text', () => {
    const { container } = render(<AnswerText message={answer('a [1] b [2] `[1]`', [cite(1, 1)])} />)

    expect(markerNodes(container)).toHaveLength(1)
    expect(container.querySelector('p').textContent).toBe('a [1] b [2] [1]')
    expect(container.querySelector('code').textContent).toBe('[1]')
  })

  it('shows the same list for repeated markers once', () => {
    render(<AnswerText message={answer('[1] [1] [1]', [cite(1, 1)])} />)
    expect(screen.getAllByRole('listitem')).toHaveLength(1)
  })

  it('gives each answer its own list name', () => {
    render(
      <>
        <AnswerText message={answer('[1]', [cite(1, 1)], { id: 2 })} />
        <AnswerText message={answer('[1]', [cite(1, 1)], { id: 4 })} />
      </>,
    )
    const lists = screen.getAllByRole('list', { name: 'Sources' })
    expect(lists).toHaveLength(2)
    expect(lists[0].getAttribute('aria-labelledby')).not.toBe(lists[1].getAttribute('aria-labelledby'))
  })

  it('renders the same under StrictMode', () => {
    const { container } = render(
      <StrictMode>
        <AnswerText message={answer('Fact [1].', [cite(1, 1)])} />
      </StrictMode>,
    )
    expect(markerNodes(container)).toHaveLength(1)
    expect(screen.getAllByRole('listitem')).toHaveLength(1)
  })
})

describe('what is never shown or requested', () => {
  it('shows no filename, id, chunk, offset, hash or code', () => {
    const { container } = render(
      <AnswerText
        message={answer('Fact [1].', [cite(1, 1, { filename: 'secret.pdf', page_start: 2, page_end: 2 })])}
      />,
    )
    const html = container.innerHTML

    expect(html).not.toMatch(/secret\.pdf|\.pdf/)
    expect(html).not.toContain('4242')
    expect(html).not.toContain('31')
    expect(html).not.toMatch(/a{64}|b{64}/)
    expect(html).not.toMatch(/document|chunk|offset|sha256|source_version/i)
  })

  it('makes no network request while rendering', () => {
    const fetchSpy = vi.fn(async () => new Response('{}'))
    vi.stubGlobal('fetch', fetchSpy)

    const { rerender } = render(<AnswerText message={answer('Fact [1].', [cite(1, 1)])} />)
    rerender(<AnswerText message={answer('Fact [1] and [2].', [cite(1, 1), cite(2, 2)])} />)

    expect(fetchSpy).not.toHaveBeenCalled()
  })
})

describe('user messages and unusual data', () => {
  it('never marks anything in a user message, even with a marker and citations', () => {
    const { container } = render(
      <AnswerText message={answer('Is [1] true?', [cite(1, 1)], { id: 1, role: 'user' })} />,
    )

    expect(container.querySelector('p').textContent).toBe('Is [1] true?')
    expect(container.querySelector('p').style.whiteSpace).toBe('pre-wrap')
    expect(markerNodes(container)).toEqual([])
    expect(screen.queryByRole('list')).not.toBeInTheDocument()
  })

  it.each([undefined, null, 'x', 7, {}, [null], [{}], [{ ordinal: 'a', marker: null }], [cite(1, 1000)]])(
    'does not fail on malformed citations %#',
    (citations) => {
      const { container } = render(<AnswerText message={answer('Text [1].', citations)} />)

      expect(container.querySelector('p').textContent).toBe('Text [1].')
      expect(markerNodes(container)).toEqual([])
      expect(screen.queryByRole('list')).not.toBeInTheDocument()
    },
  )

  it('does not fail on a missing or non-string content, or a missing message', () => {
    for (const message of [answer(undefined, []), answer(null, [cite(1, 1)]), answer(5, [cite(1, 1)]), undefined, null, {}]) {
      const { container, unmount } = render(<AnswerText message={message} />)
      expect(container.querySelector('.message-text').textContent).toBe('')
      unmount()
    }
  })

  it('keeps a valid citation when another is malformed', () => {
    const { container } = render(<AnswerText message={answer('A [1] B [2]', [null, cite(1, 1), { ordinal: 2 }])} />)

    expect(markerNodes(container).map((node) => node.textContent)).toEqual(['[1]'])
    expect(screen.getAllByRole('listitem')).toHaveLength(1)
  })
})

// ---- Interaction ----------------------------------------------------------------------------

// A message whose marker numbers and ordinals differ, with a citation that has no marker in the
// text, and the marker 2 shown twice:
//   marker 2 = ordinal 1 (page 3), marker 1 = ordinal 2, marker 7 = ordinal 3 (not in the text).
const INTERACTIVE_TEXT = 'b [2] then a [1] and [2] again.'
const INTERACTIVE_CITATIONS = [
  cite(1, 2, { page_start: 3, page_end: 3 }),
  cite(2, 1),
  cite(3, 7),
]

// A panel that, like CitationSource, is given no id: AnswerText puts the id on a wrapper.
const PANEL = () => <section>the source panel</section>

function interactive(props = {}, message = answer(INTERACTIVE_TEXT, INTERACTIVE_CITATIONS, { id: 8 })) {
  const onOpenCitation = vi.fn()
  const view = render(<AnswerText message={message} onOpenCitation={onOpenCitation} {...props} />)

  return { onOpenCitation, ...view }
}

// The text of a Sources entry without its button.
const entryText = (item) =>
  [...item.childNodes]
    .filter((node) => node.nodeType === Node.TEXT_NODE)
    .map((node) => node.textContent)
    .join('')
    .trim()

const triggers = (container, ordinal) => [
  ...container.querySelectorAll(
    `[data-citation-ordinal="${ordinal}"] button, button[data-citation-ordinal="${ordinal}"]`,
  ),
]

describe('markers and Sources entries as buttons', () => {
  it('makes every marker a native button that keeps the text and the bold look', () => {
    const { container } = interactive()
    const buttons = [...container.querySelectorAll('p button')]

    expect(buttons.map((button) => button.textContent)).toEqual(['[2]', '[1]', '[2]'])
    for (const button of buttons) {
      expect(button.tagName).toBe('BUTTON')
      expect(button).toHaveAttribute('type', 'button')
      expect(button.style.fontWeight).toBe('bold')
      expect(button).not.toHaveAttribute('tabindex')
      expect(button).toBeEnabled()
    }
    expect(container.querySelector('p').textContent).toBe(INTERACTIVE_TEXT)
  })

  it('names a marker button "Show source [n]", which contains the text that is shown', () => {
    const { container } = interactive()

    for (const button of container.querySelectorAll('p button')) {
      expect(button).toHaveAccessibleName(`Show source ${button.textContent}`)
    }
    expect(screen.getAllByRole('button', { name: 'Show source [2]' })).toHaveLength(3) // 2 markers + 1 entry
  })

  it('keeps the data attributes of the non-interactive version', () => {
    const { container } = interactive()

    expect(
      [...container.querySelectorAll('p [data-citation-marker]')].map((node) => [
        node.dataset.citationMarker,
        node.dataset.citationOrdinal,
      ]),
    ).toEqual([
      ['2', '1'],
      ['1', '2'],
      ['2', '1'],
    ])
  })

  it('makes every Sources entry a button too, after the same text as before', () => {
    const { container } = interactive()
    const items = within(screen.getByRole('list', { name: 'Sources' })).getAllByRole('listitem')

    expect(items.map(entryText)).toEqual([
      '[2] cited source, page 3',
      '[1] cited source',
      '[7] cited source (not marked in the answer text)',
    ])
    expect(items.map((item) => within(item).getByRole('button').textContent)).toEqual([
      'Show source [2]',
      'Show source [1]',
      'Show source [7]',
    ])
    expect(container.querySelectorAll('li button')).toHaveLength(3)
  })

  it('leaves a marker without a citation, and one inside code, as plain text', () => {
    const { container } = interactive({}, answer('a [1] b [9] `[1]`', [cite(1, 1)], { id: 8 }))

    expect(container.querySelectorAll('p button')).toHaveLength(1)
    expect(container.querySelector('p').textContent).toBe('a [1] b [9] [1]')
    expect(container.querySelector('code button')).toBeNull()
  })

  it('does not fail on malformed citations: no buttons, no list', () => {
    for (const citations of [undefined, null, 'x', {}, [null], [{ ordinal: 'a' }], [cite(1, 1000)]]) {
      const { container, unmount } = interactive({}, answer('Text [1].', citations, { id: 8 }))

      expect(container.querySelector('button')).toBeNull()
      expect(screen.queryByRole('list')).not.toBeInTheDocument()
      unmount()
    }
  })

  it('keeps HTML in the answer as typed, and shows no id, hash or file name', () => {
    const { container } = interactive(
      {},
      answer('<b>x</b> [1]', [cite(1, 1, { filename: 'secret.pdf' })], { id: 8 }),
    )

    expect(container.querySelector('b')).toBeNull()
    expect(container.innerHTML).not.toMatch(/secret|4242|a{64}|b{64}|document_id|chunk/i)
  })

  it('makes no network request, and calls nothing, when only rendered', () => {
    const fetchSpy = vi.fn(async () => new Response('{}'))
    vi.stubGlobal('fetch', fetchSpy)
    const { onOpenCitation } = interactive()

    expect(fetchSpy).not.toHaveBeenCalled()
    expect(onOpenCitation).not.toHaveBeenCalled()
  })
})

describe('choosing a citation', () => {
  it('opens it by its ordinal and the message id, not by the number shown', async () => {
    const user = userEvent.setup()
    const { onOpenCitation, container } = interactive()

    // The marker "[1]" in the text is the citation whose ordinal is 2.
    await user.click(container.querySelector('p button[data-citation-marker="1"]'))

    expect(onOpenCitation).toHaveBeenCalledTimes(1)
    expect(onOpenCitation.mock.calls[0][0]).toEqual({ messageId: 8, ordinal: 2, marker: 1 })
  })

  it('sends the button that was used as the trigger', async () => {
    const user = userEvent.setup()
    const { onOpenCitation, container } = interactive()
    const [first, second] = container.querySelectorAll('p button[data-citation-marker="2"]')

    await user.click(second)
    await user.click(first)

    expect(onOpenCitation.mock.calls[0][1]).toBe(second)
    expect(onOpenCitation.mock.calls[1][1]).toBe(first)
  })

  it('makes every repeat of a marker, and its Sources entry, the same citation', async () => {
    const user = userEvent.setup()
    const { onOpenCitation, container } = interactive()

    for (const button of triggers(container, 1)) {
      await user.click(button)
    }

    expect(triggers(container, 1)).toHaveLength(3) // two markers and the entry
    expect(onOpenCitation).toHaveBeenCalledTimes(3)
    for (const [citation] of onOpenCitation.mock.calls) {
      expect(citation).toEqual({ messageId: 8, ordinal: 1, marker: 2 })
    }
  })

  it('opens a citation that has no marker in the text from its Sources entry', async () => {
    const user = userEvent.setup()
    const { onOpenCitation } = interactive()

    await user.click(screen.getByRole('button', { name: 'Show source [7]' }))

    expect(onOpenCitation).toHaveBeenCalledTimes(1)
    expect(onOpenCitation.mock.calls[0][0]).toEqual({ messageId: 8, ordinal: 3, marker: 7 })
  })

  it('uses the id of the message it is shown for', async () => {
    const user = userEvent.setup()
    const { onOpenCitation } = interactive({}, answer('[1]', [cite(4, 1)], { id: 66 }))

    await user.click(screen.getAllByRole('button', { name: 'Show source [1]' })[0])

    expect(onOpenCitation.mock.calls[0][0]).toEqual({ messageId: 66, ordinal: 4, marker: 1 })
  })

  it('works from the keyboard: each button is in the tab order and Enter and Space choose it', async () => {
    const user = userEvent.setup()
    const { onOpenCitation, container } = interactive({}, answer('See [1].', [cite(1, 1)], { id: 8 }))
    const marker = container.querySelector('p button')
    const entry = container.querySelector('li button')

    await user.tab()
    expect(marker).toHaveFocus()
    await user.keyboard('{Enter}')
    expect(onOpenCitation).toHaveBeenCalledTimes(1)

    await user.tab()
    expect(entry).toHaveFocus()
    await user.keyboard(' ')
    expect(onOpenCitation).toHaveBeenCalledTimes(2)
  })

  it('chooses exactly once per click', async () => {
    const user = userEvent.setup()
    const { onOpenCitation, container } = interactive()

    await user.click(container.querySelector('p button'))

    expect(onOpenCitation).toHaveBeenCalledTimes(1)
  })
})

describe('when nothing can be opened', () => {
  it.each([
    ['no handler', {}],
    ['a handler that is not a function', { onOpenCitation: 'open' }],
    ['a null handler', { onOpenCitation: null }],
  ])('shows plain text and no button: %s', (name, props) => {
    const { container } = render(
      <AnswerText message={answer(INTERACTIVE_TEXT, INTERACTIVE_CITATIONS, { id: 8 })} {...props} />,
    )

    expect(container.querySelector('button')).toBeNull()
    expect(container.querySelectorAll('span[data-citation-marker]')).toHaveLength(3)
    expect(screen.getAllByRole('listitem').map((item) => item.textContent)).toEqual([
      '[2] cited source, page 3',
      '[1] cited source',
      '[7] cited source (not marked in the answer text)',
    ])
    expect(container.querySelector('[aria-expanded], [aria-controls]')).toBeNull()
  })

  it.each([undefined, null, 0, -1, 1.5, '8'])('shows no button for a message whose id is %j', (id) => {
    const onOpenCitation = vi.fn()
    const { container } = render(
      <AnswerText
        message={answer('Fact [1].', [cite(1, 1)], { id })}
        onOpenCitation={onOpenCitation}
        selectedOrdinal={1}
        renderSource={PANEL}
      />,
    )

    expect(container.querySelector('button')).toBeNull()
    expect(screen.queryByText('the source panel')).not.toBeInTheDocument()
    expect(onOpenCitation).not.toHaveBeenCalled()
  })

  it('never shows a button in a user message, even with a handler, a marker and citations', () => {
    const { container } = interactive({ selectedOrdinal: 1, renderSource: PANEL }, answer('Is [1] true?', [cite(1, 1)], { id: 1, role: 'user' }))

    expect(container.querySelector('button')).toBeNull()
    expect(container.querySelector('p').textContent).toBe('Is [1] true?')
    expect(screen.queryByText('the source panel')).not.toBeInTheDocument()
  })

  it('shows no button, list or panel for an answer without citations', () => {
    const { container } = interactive({ selectedOrdinal: 1, renderSource: PANEL }, answer('No citations [1].', [], { id: 8 }))

    expect(container.querySelector('button')).toBeNull()
    expect(screen.queryByRole('list')).not.toBeInTheDocument()
    expect(screen.queryByText('the source panel')).not.toBeInTheDocument()
  })
})

describe('the open citation: aria-expanded, aria-controls and the panel', () => {
  const expandedOf = (container) =>
    [...container.querySelectorAll('button')].map((button) => [
      button.textContent,
      button.dataset.citationOrdinal ?? button.dataset.citationSourceOrdinal,
      button.getAttribute('aria-expanded'),
      button.getAttribute('aria-controls'),
    ])

  it('says every control is closed, and points nowhere, when nothing is open', () => {
    const renderSource = vi.fn(PANEL)
    const { container } = interactive({ selectedOrdinal: null, renderSource })

    for (const [, , expanded, controls] of expandedOf(container)) {
      expect(expanded).toBe('false')
      expect(controls).toBeNull()
    }
    expect(renderSource).not.toHaveBeenCalled()
  })

  it('expands every control of the open citation, and only those, and points them at the panel', () => {
    const { container } = interactive({ selectedOrdinal: 1, renderSource: PANEL })

    const rows = expandedOf(container)
    const open = rows.filter(([, , expanded]) => expanded === 'true')

    // Ordinal 1: the marker "[2]" twice in the text, and its Sources entry.
    expect(open).toHaveLength(3)
    for (const [, ordinal, expanded, controls] of rows) {
      if (ordinal === '1') {
        expect(expanded).toBe('true')
        expect(controls).toBe('citation-source-8')
      } else {
        expect(expanded).toBe('false')
        expect(controls).toBeNull()
      }
    }
  })

  it('renders the panel once, under the Sources list, with the id that aria-controls names', () => {
    const renderSource = vi.fn(PANEL)
    const { container } = interactive({ selectedOrdinal: 2, renderSource })

    expect(renderSource).toHaveBeenCalledWith()
    expect(screen.getAllByText('the source panel')).toHaveLength(1)

    const panel = container.querySelector('#citation-source-8')
    const list = screen.getByRole('list', { name: 'Sources' })

    expect(panel).toBeInTheDocument()
    expect(list.compareDocumentPosition(panel) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    for (const button of container.querySelectorAll('[aria-controls]')) {
      expect(document.getElementById(button.getAttribute('aria-controls'))).toBe(panel)
    }
  })

  it('has no aria-controls without a rendered panel, so none can dangle', () => {
    const cases = [
      { selectedOrdinal: 1 }, // no way to render a panel
      { selectedOrdinal: 1, renderSource: () => null },
      { selectedOrdinal: 1, renderSource: () => undefined },
      { selectedOrdinal: 1, renderSource: () => false },
      { selectedOrdinal: 1, renderSource: 'panel' },
    ]

    for (const props of cases) {
      const { container, unmount } = interactive(props)

      expect(container.querySelector('[aria-controls]')).toBeNull()
      expect(container.querySelector('[aria-expanded="true"]')).toBeNull()
      expect(container.querySelectorAll('[aria-expanded="false"]')).toHaveLength(container.querySelectorAll('button').length)
      unmount()
    }
  })

  describe('what renderSource may return', () => {
    // A panel counts only if it is a React element. AnswerText renders the id itself, on a wrapper,
    // so whenever a button points at the panel the target is on the page: whatever the element is,
    // and whether or not it uses an id of its own.
    const noPanel = (container) => {
      expect(document.getElementById('citation-source-8')).toBeNull()
      expect(container.querySelector('[aria-controls]')).toBeNull()
      expect(container.querySelector('[aria-expanded="true"]')).toBeNull()
      expect(container.querySelectorAll('[aria-expanded="false"]')).toHaveLength(container.querySelectorAll('button').length)
    }

    // Every aria-controls resolves to exactly one element, the wrapper, which holds the panel.
    const pointsAtThePanel = (container, content) => {
      const controlled = [...container.querySelectorAll('[aria-controls]')]

      expect(controlled).toHaveLength(3) // the marker "[2]" twice and its entry
      for (const button of controlled) {
        const target = document.getElementById(button.getAttribute('aria-controls'))

        expect(target).not.toBeNull()
        expect(target).toHaveTextContent(content)
      }
      expect(document.querySelectorAll('#citation-source-8')).toHaveLength(1)
      expect(container.querySelectorAll('[aria-expanded="true"]')).toHaveLength(3)
    }

    it('wraps a valid element in a div that carries the id, and nothing else has that id', () => {
      const { container } = interactive({ selectedOrdinal: 1, renderSource: () => <section>valid panel</section> })
      const wrapper = document.getElementById('citation-source-8')

      expect(wrapper.tagName).toBe('DIV')
      expect(wrapper.children).toHaveLength(1)
      expect(wrapper.firstElementChild.tagName).toBe('SECTION')
      pointsAtThePanel(container, 'valid panel')
    })

    it('resolves aria-controls even for a custom component that takes an id and never forwards it', () => {
      function Panel() {
        return (
          <div>
            <section>panel without any id</section>
          </div>
        )
      }
      // The component is even handed an id prop; it ignores it, which is the case that cannot be
      // seen from the element.
      const { container } = interactive({ selectedOrdinal: 1, renderSource: () => <Panel id="citation-source-8" /> })

      pointsAtThePanel(container, 'panel without any id')
      expect(container.querySelectorAll('[id="citation-source-8"]')).toHaveLength(1)
    })

    it('resolves aria-controls for components of every kind, whatever they render', () => {
      const renderers = [
        () => <Echo>plain</Echo>,
        () => <>fragment panel</>,
        () => <section id="my-own-id">own id</section>,
        () => <span>inline panel</span>,
      ]

      function Echo({ children }) {
        return <p>{children}</p>
      }

      for (const renderSource of renderers) {
        const { container, unmount } = interactive({ selectedOrdinal: 1, renderSource })

        pointsAtThePanel(container, /plain|fragment panel|own id|inline panel/)
        unmount()
      }
    })

    it('works with a panel that renders nothing of its own', () => {
      function Empty() {
        return null
      }
      const { container } = interactive({ selectedOrdinal: 1, renderSource: () => <Empty /> })
      const wrapper = document.getElementById('citation-source-8')

      expect(wrapper).toBeInTheDocument()
      expect(wrapper).toBeEmptyDOMElement()
      expect(container.querySelectorAll('[aria-controls="citation-source-8"]')).toHaveLength(3)
    })

    it('calls renderSource with no argument, so the panel is never given the id', () => {
      const renderSource = vi.fn(PANEL)
      interactive({ selectedOrdinal: 1, renderSource })

      expect(renderSource).toHaveBeenCalledTimes(1)
      expect(renderSource.mock.calls[0]).toEqual([])
    })

    it.each([
      ['a string', () => 'panel text'],
      ['an empty string', () => ''],
      ['a number', () => 42],
      ['zero', () => 0],
      ['true', () => true],
      ['an array of elements', () => [<section key="a">in an array</section>]],
      ['an object that is not an element', () => ({ id: 'citation-source-8' })],
      ['an object that only looks like an element', () => ({ props: { id: 'citation-source-8' } })],
      ['null', () => null],
      ['undefined', () => undefined],
      ['false', () => false],
    ])('rejects %s: no wrapper, nothing rendered, nothing points at it', (name, renderSource) => {
      const { container } = interactive({ selectedOrdinal: 1, renderSource })

      expect(container.textContent).not.toMatch(/panel text|in an array|42/)
      expect(container.querySelector('section')).toBeNull()
      noPanel(container)
    })

    it('does not fail when the renderer returns something unusual', () => {
      for (const value of [Symbol('x'), () => 'fn', new Date(0), NaN, BigInt(1)]) {
        const { container, unmount } = interactive({ selectedOrdinal: 1, renderSource: () => value })
        noPanel(container)
        unmount()
      }
    })

    it('does not fail when the renderer throws: the error is the page\'s own', () => {
      const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})

      expect(() => interactive({ selectedOrdinal: 1, renderSource: () => { throw new Error('boom') } })).toThrow('boom')
      errorSpy.mockRestore()
    })
  })

  it('shows no panel, and expands nothing, for an ordinal that is not one of this message\'s citations', () => {
    for (const selectedOrdinal of [9, 0, -1, 1.5, '1', undefined]) {
      const renderSource = vi.fn(PANEL)
      const { container, unmount } = interactive({ selectedOrdinal, renderSource })

      expect(renderSource).not.toHaveBeenCalled()
      expect(screen.queryByText('the source panel')).not.toBeInTheDocument()
      expect(container.querySelector('[aria-expanded="true"], [aria-controls]')).toBeNull()
      unmount()
    }
  })

  it('shows no panel without a handler, even when an ordinal and a renderer are given', () => {
    const renderSource = vi.fn(PANEL)
    render(<AnswerText message={answer(INTERACTIVE_TEXT, INTERACTIVE_CITATIONS, { id: 8 })} selectedOrdinal={1} renderSource={renderSource} />)

    expect(renderSource).not.toHaveBeenCalled()
    expect(screen.queryByText('the source panel')).not.toBeInTheDocument()
  })

  it('follows the selection: opening, switching and closing change the attributes and the panel', () => {
    const message = answer(INTERACTIVE_TEXT, INTERACTIVE_CITATIONS, { id: 8 })
    const onOpenCitation = vi.fn()
    const { container, rerender } = render(
      <AnswerText message={message} onOpenCitation={onOpenCitation} selectedOrdinal={null} renderSource={PANEL} />,
    )
    expect(container.querySelector('[aria-expanded="true"]')).toBeNull()

    rerender(<AnswerText message={message} onOpenCitation={onOpenCitation} selectedOrdinal={1} renderSource={PANEL} />)
    expect(container.querySelectorAll('[aria-expanded="true"]')).toHaveLength(3)
    expect(screen.getAllByText('the source panel')).toHaveLength(1)

    rerender(<AnswerText message={message} onOpenCitation={onOpenCitation} selectedOrdinal={2} renderSource={PANEL} />)
    expect(container.querySelectorAll('[aria-expanded="true"]')).toHaveLength(2) // marker "[1]" and its entry
    expect(screen.getAllByText('the source panel')).toHaveLength(1)

    rerender(<AnswerText message={message} onOpenCitation={onOpenCitation} selectedOrdinal={null} renderSource={PANEL} />)
    expect(container.querySelector('[aria-expanded="true"], [aria-controls]')).toBeNull()
    expect(screen.queryByText('the source panel')).not.toBeInTheDocument()
  })

  it('opens the right citation from an unreferenced entry, and marks only that entry as open', () => {
    const { container } = interactive({ selectedOrdinal: 3, renderSource: PANEL })
    const open = [...container.querySelectorAll('[aria-expanded="true"]')]

    expect(open).toHaveLength(1)
    expect(open[0].textContent).toBe('Show source [7]')
    expect(open[0].getAttribute('aria-controls')).toBe('citation-source-8')
  })

  it('does not call onOpenCitation just because a citation is selected', () => {
    const { onOpenCitation } = interactive({ selectedOrdinal: 1, renderSource: PANEL })
    expect(onOpenCitation).not.toHaveBeenCalled()
  })

  it('renders the same under StrictMode', async () => {
    const onOpenCitation = vi.fn()
    const user = userEvent.setup()
    const { container } = render(
      <StrictMode>
        <AnswerText
          message={answer(INTERACTIVE_TEXT, INTERACTIVE_CITATIONS, { id: 8 })}
          onOpenCitation={onOpenCitation}
          selectedOrdinal={1}
          renderSource={PANEL}
        />
      </StrictMode>,
    )

    expect(screen.getAllByText('the source panel')).toHaveLength(1)
    await user.click(container.querySelector('p button'))
    expect(onOpenCitation).toHaveBeenCalledTimes(1)
  })
})

// ---- Markdown -------------------------------------------------------------------------------

describe('Markdown in an assistant answer', () => {
  const show = (content, citations = [], props = {}) =>
    render(<AnswerText message={answer(content, citations)} {...props} />)

  it('renders headings, bold, italic and both kinds of list', () => {
    const { container } = show('### Title\n\n**bold** and *italic*\n\n- one\n- two\n\n1. first\n2. second')

    expect(screen.getByRole('heading', { level: 3, name: 'Title' })).toBeInTheDocument()
    expect(container.querySelector('strong').textContent).toBe('bold')
    expect(container.querySelector('em').textContent).toBe('italic')
    expect(container.querySelectorAll('ul > li')).toHaveLength(2)
    expect(container.querySelectorAll('ol > li')).toHaveLength(2)
    expect(container.textContent).not.toMatch(/[#*]/)
  })

  it('renders a table inside its own scrolling box, keeping column alignment', () => {
    const { container } = show('| Name | Score |\n| --- | ---: |\n| A | 1 |')

    expect(container.querySelector('.table-scroll > table')).not.toBeNull()
    expect(screen.getAllByRole('columnheader').map((cell) => cell.textContent)).toEqual(['Name', 'Score'])
    expect(screen.getByRole('cell', { name: '1' })).toHaveStyle({ textAlign: 'right' })
  })

  it('tells inline code from a fenced block, and keeps the block as written', () => {
    const { container } = show('Use `x = 1`.\n\n```python\ndef f():\n    return [1]\n```', [cite(1, 1)])

    expect(container.querySelector('p code').textContent).toBe('x = 1')
    expect(container.querySelector('pre code').textContent).toBe('def f():\n    return [1]\n')
    expect(markerNodes(container)).toEqual([])
  })

  it('keeps citation markers working in headings, bold text, lists and tables', () => {
    const { container } = show(
      '## Head [1]\n\n**Note:**[1] and **bold [1]**\n\n- item [1]\n\n| a |\n| - |\n| cell [1] |',
      [cite(1, 1)],
      { onOpenCitation: () => {} },
    )

    expect(screen.getAllByRole('button', { name: 'Show source [1]' })).toHaveLength(6) // 5 + the entry
    expect([...container.querySelectorAll('strong')].map((node) => node.textContent)).toEqual([
      'Note:',
      'bold [1]',
      'Sources',
    ])
  })

  it('opens http links in a new tab and makes no link of anything else', () => {
    const { container } = show('[site](https://example.com) [bad](javascript:alert(1)) [local](/documents)')

    const links = container.querySelectorAll('a')
    expect(links).toHaveLength(1)
    expect(links[0]).toHaveAttribute('href', 'https://example.com')
    expect(links[0]).toHaveAttribute('target', '_blank')
    expect(links[0]).toHaveAttribute('rel', 'noopener noreferrer nofollow')
  })

  it('loads no image and builds no element from raw HTML', () => {
    const { container } = show('![a chart](https://example.com/x.png)\n\n<img src="x" onerror="alert(1)">')

    expect(container.querySelector('img')).toBeNull()
    expect(container).toHaveTextContent('a chart')
    expect(container).toHaveTextContent('<img src="x" onerror="alert(1)">')
  })

  it('leaves single tildes alone', () => {
    const { container } = show('Takes ~5 to ~10 minutes.')

    expect(container.querySelector('del')).toBeNull()
    expect(container).toHaveTextContent('Takes ~5 to ~10 minutes.')
  })

  it('leaves Markdown in a user message as typed', () => {
    const { container } = render(<AnswerText message={answer('**not bold**', [], { role: 'user' })} />)

    expect(container.querySelector('p').textContent).toBe('**not bold**')
    expect(container.querySelector('strong')).toBeNull()
  })
})

describe('a hybrid answer', () => {
  const HEADING = 'General knowledge (not from your documents):'
  const block = () => screen.queryByRole('note', { name: HEADING.slice(0, -1) })

  it('puts what follows the heading in its own labelled block, keeping citations outside it', () => {
    const { container } = render(
      <AnswerText
        message={answer(`The document says so [1].\n\n${HEADING}\nParis is in **France**.`, [cite(1, 1)])}
      />,
    )

    expect(block()).toHaveTextContent('Paris is in France.')
    expect(block()).not.toHaveTextContent('The document says so')
    expect(markerNodes(container)).toHaveLength(1)
    expect(block().querySelector('[data-citation-marker]')).toBeNull()
    expect(screen.getByText('Sources')).toBeInTheDocument()
    expect(container.textContent.match(/General knowledge/g)).toHaveLength(1)
  })

  it.each([
    ['on the same line', `${HEADING} Paris is in France.`],
    ['bold', `**${HEADING}**\nParis is in France.`],
    ['bold with the colon outside', `**${HEADING.slice(0, -1)}**: Paris is in France.`],
    ['as a Markdown heading', `### ${HEADING}\nParis is in France.`],
  ])('recognises the heading %s', (_, tail) => {
    render(<AnswerText message={answer(`Nothing in the sources.\n${tail}`, [])} />)

    expect(block().querySelector('.markdown').textContent).toBe('Paris is in France.')
  })

  it.each([
    ['there is no heading', 'The document says so.'],
    ['nothing follows the heading', `The document says so.\n${HEADING}`],
    ['the heading is inside code', `\`\`\`\n${HEADING}\ntext\n\`\`\``],
    ['it is in the middle of a sentence', `It prints "${HEADING}" before the rest.`],
    ['it only starts a sentence', 'General knowledge (not from your documents) is marked.'],
  ])('adds no block when %s', (_, content) => {
    render(<AnswerText message={answer(content, [])} />)

    expect(block()).toBeNull()
  })

  it('leaves a user message as typed', () => {
    render(<AnswerText message={answer(`${HEADING} mine`, [], { role: 'user' })} />)

    expect(block()).toBeNull()
  })
})
