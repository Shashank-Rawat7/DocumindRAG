import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'

import AskForm from './AskForm'

// Starts a conversation by asking its first question. The conversation does not exist until the
// backend has stored an answer: it is created together with the first question and its answer, and
// a question that finds nothing relevant creates nothing. So there is no id to show until then.
//
// On an answer the page goes to the new conversation (replacing this page in the history, so Back
// does not return to an empty question box), and that page loads the stored messages itself.
//
// An answer that arrived while the user was somewhere else does not move them: when they come back
// here, it is offered as a link.
function NewConversation() {
  const navigate = useNavigate()

  // The conversation to link to: one answered while the user was away, or (briefly) one the page
  // is navigating to, so that a link is still there if the navigation does not take place.
  const [answeredId, setAnsweredId] = useState(null)

  const handleAnswered = (response) => {
    setAnsweredId(response.conversation_id)
    navigate(`/conversations/${response.conversation_id}`, { replace: true })
  }

  return (
    <div className="page chat">
      <p className="back-link">
        <Link to="/conversations">Back to conversations</Link>
      </p>

      <h1>New conversation</h1>

      <div className="composer composer--start">
        <AskForm
          conversationId={null}
          onAnswered={handleAnswered}
          onRetainedAnswer={(response) => setAnsweredId(response.conversation_id)}
          // A new question: the link to an earlier answer goes.
          onPendingChange={(question) => question !== null && setAnsweredId(null)}
        />
      </div>

      {answeredId !== null && (
        <p>
          Your question was answered.{' '}
          <Link to={`/conversations/${answeredId}`}>Open conversation #{answeredId}</Link>
        </p>
      )}
    </div>
  )
}

export default NewConversation
