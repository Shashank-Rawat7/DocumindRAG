// Where the general-knowledge part of a hybrid answer starts.
//
// The backend asks the model to write this heading on its own line before anything that is not
// from the documents (HYBRID_GENERAL_HEADING in app/rag/chat_prompt.py). The model does not
// always do that exactly: the text may follow on the same line, and the heading may come bold or
// as a Markdown heading. A heading in the middle of a line, or inside code, is ordinary text.

export const GENERAL_KNOWLEDGE_LABEL = 'General knowledge (not from your documents)'

const HEADING =
  /^ {0,3}(?:#{1,6} +)?(?:\*\*|__|\*|_)?General knowledge \(not from your documents\)(?=:|\*|_|[ \t]*$)(?::(?:\*\*|__|\*|_)?|(?:\*\*|__|\*|_):?)?[ \t]*(.*)$/i
const FENCE = /^ {0,3}(`{3,}|~{3,})/

/**
 * @param {string} source  the answer's Markdown
 * @returns {{ before: string, general: string } | null}  null if there is no heading, or nothing
 *   follows it
 */
export function splitGeneralKnowledge(source) {
  const lines = source.split('\n')
  let fence = null

  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index].replace(/\r$/, '')
    const mark = FENCE.exec(line)?.[1]

    if (fence !== null) {
      if (mark?.startsWith(fence) && line.trim() === mark) {
        fence = null
      }
    } else if (mark !== undefined) {
      fence = mark
    } else {
      const found = HEADING.exec(line)

      if (found !== null) {
        const general = [found[1], ...lines.slice(index + 1)].join('\n').trim()

        return general === ''
          ? null
          : { before: lines.slice(0, index).join('\n').trim(), general }
      }
    }
  }

  return null
}
