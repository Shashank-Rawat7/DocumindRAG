// Keeping citation markers working inside Markdown.
//
// Which "[n]" is a citation is decided on the raw answer text by splitAnswerText (the backend's
// own rules). Each such marker is replaced by a placeholder before the Markdown is parsed, and the
// plugin below turns the placeholder back into a marker element in the parsed tree. Wherever a
// button cannot or must not appear (code, link text, a URL), the original "[n]" is put back.

// Brackets that Markdown treats like "[" and "]" (punctuation), around a private-use character
// that ordinary text does not contain.
const PLACEHOLDER = /⟦([0-9]+)⟧/g
const placeholder = (index) => `⟦${index}⟧`

/**
 * @param {Array<{ type: string, text: string }>} segments  from splitAnswerText
 * @returns {{ source: string, markers: Array<object> }}  the Markdown to parse, and the marker
 *   segments in the order of their placeholders
 */
export function withPlaceholders(segments) {
  const markers = []
  const source = segments
    .map((segment) =>
      segment.type === 'marker' ? placeholder(markers.push(segment) - 1) : segment.text,
    )
    .join('')

  return { source, markers }
}

/** A remark plugin: placeholders become <span data-citation-index>, or the original text. */
export function remarkCitations({ markers }) {
  const restore = (text) =>
    text.replace(PLACEHOLDER, (found, index) => markers[Number(index)]?.text ?? found)

  const splitText = (node) =>
    // split() with one capture group alternates text, index, text, index, ..., text.
    node.value.split(PLACEHOLDER).flatMap((piece, position) => {
      if (position % 2 === 0) {
        return piece === '' ? [] : [{ type: 'text', value: piece }]
      }

      const index = Number(piece)

      if (markers[index] === undefined) {
        return [{ type: 'text', value: placeholder(index) }]
      }

      return [
        {
          type: 'citation',
          data: {
            hName: 'span',
            hProperties: { dataCitationIndex: index },
            hChildren: [{ type: 'text', value: markers[index].text }],
          },
        },
      ]
    })

  const visit = (node, inLink) => {
    for (const key of ['value', 'url', 'title', 'alt', 'label', 'lang', 'meta']) {
      if (typeof node[key] === 'string') {
        node[key] = restore(node[key])
      }
    }

    if (Array.isArray(node.children)) {
      const linked = inLink || node.type === 'link' || node.type === 'linkReference'

      node.children = node.children.flatMap((child) =>
        child.type === 'text' && !linked ? splitText(child) : [visit(child, linked)],
      )
    }

    return node
  }

  return (tree) => {
    visit(tree, false)
  }
}
