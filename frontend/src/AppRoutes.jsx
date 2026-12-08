import { Navigate, Route, Routes } from 'react-router-dom'

import AppLayout from './AppLayout'
import ConversationDetail from './ConversationDetail'
import Conversations from './Conversations'
import Documents from './Documents'
import Login from './Login'
import NewConversation from './NewConversation'
import Register from './Register'
import RequireAuth from './RequireAuth'
import SessionBridge from './SessionBridge'

function NotFound() {
  return (
    <div className="page state-page">
      <h1>Page not found</h1>
      <p>The page you are looking for does not exist.</p>
    </div>
  )
}

// Every page of the app. It needs a router around it (BrowserRouter in App, MemoryRouter in tests).
function AppRoutes() {
  return (
    <>
      {/* Wires the session (expiry, logout, other tabs) to the router. Renders nothing. */}
      <SessionBridge />

      <Routes>
        <Route element={<AppLayout />}>
          {/* "/" has no page of its own; the guard on /documents decides between the page and login. */}
          <Route path="/" element={<Navigate to="/documents" replace />} />
          <Route path="/login" element={<Login />} />
          <Route path="/register" element={<Register />} />
          <Route
            path="/documents"
            element={
              <RequireAuth>
                <Documents />
              </RequireAuth>
            }
          />
          <Route
            path="/conversations"
            element={
              <RequireAuth>
                <Conversations />
              </RequireAuth>
            }
          />
          {/* Before the ":conversationId" route; a fixed path outranks a parameter either way. */}
          <Route
            path="/conversations/new"
            element={
              <RequireAuth>
                <NewConversation />
              </RequireAuth>
            }
          />
          <Route
            path="/conversations/:conversationId"
            element={
              <RequireAuth>
                <ConversationDetail />
              </RequireAuth>
            }
          />
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>
    </>
  )
}

export default AppRoutes
