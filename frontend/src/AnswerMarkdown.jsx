import { createContext, useContext } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

import { remarkCitations } from './citationMarkdown'

// An assistant answer rendered as Markdown (GitHub flavour: tables, strikethrough, task lists).
// The text is model output, so it is not trusted:
//  - raw HTML is never turned into elements (react-markdown shows it as typed);
//  - images are not loaded, only their description is shown: loading one would send a request to
//    whatever address the model wrote;
//  - only http, https and mailto links are links, and they open in a new tab.
//
// The element renderers are defined once, outside any component. New ones on every render would
// make React rebuild the answer each time, and a citation button would lose focus. What changes
// between renders (which citation is open) reaches them through the context.

const CitationContext = createContext(null)

// react-markdown also passes the parsed node, which is not an HTML attribute.
function htmlProps(props) {
  const rest = { ...props }
  delete rest.node
  return rest
}

function Span(props) {
  const renderMarker = useContext(CitationContext)
  const index = props['data-citation-index']

  return index === undefined ? <span {...htmlProps(props)} /> : renderMarker(Number(index))
}

function MarkdownLink({ href, title, children }) {
  if (!/^(https?:|mailto:)/i.test(href ?? '')) {
    return <span>{children}</span>
  }

  return (
    <a href={href} title={title} target="_blank" rel="noopener noreferrer nofollow">
      {children}
    </a>
  )
}

function ImageDescription({ alt }) {
  return alt ? <span>{alt}</span> : null
}

// A wide table scrolls inside its own box instead of stretching the page.
function Table(props) {
  return (
    <div className="table-scroll">
      <table {...htmlProps(props)} />
    </div>
  )
}

const COMPONENTS = { span: Span, a: MarkdownLink, img: ImageDescription, table: Table }

// "~5 minutes" is common in answers, so only "~~text~~" strikes text out.
const GFM_OPTIONS = { singleTilde: false }

function AnswerMarkdown({ source, markers, renderMarker }) {
  return (
    <CitationContext.Provider value={renderMarker}>
      <div className="message-text markdown">
        <ReactMarkdown
          remarkPlugins={[
            [remarkGfm, GFM_OPTIONS],
            [remarkCitations, { markers }],
          ]}
          components={COMPONENTS}
        >
          {source}
        </ReactMarkdown>
      </div>
    </CitationContext.Provider>
  )
}

export default AnswerMarkdown
