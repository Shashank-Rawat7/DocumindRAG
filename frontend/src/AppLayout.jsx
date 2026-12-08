import { useSyncExternalStore } from 'react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'

import { getToken, logout, subscribeSession } from './session'

// Whether a token is stored. A boolean, so React sees a stable snapshot between changes.
function hasToken() {
  return Boolean(getToken())
}

// The frame around every page: a sidebar (a top bar on a narrow window), then the page itself. The
// sidebar shows the navigation and the Logout button only while there is a session, and follows the
// session as it changes (this tab or another one). It holds navigation only, and loads nothing.
function AppLayout() {
  const isAuthenticated = useSyncExternalStore(subscribeSession, hasToken)
  const { pathname } = useLocation()

  return (
    <div className={isAuthenticated ? 'app' : 'app app--signed-out'}>
      <header className="sidebar">
        <strong className="brand">DocuMind</strong>

        {isAuthenticated && (
          <nav aria-label="Main">
            <NavLink to="/conversations/new" end className="new-chat">
              New Chat
            </NavLink>
            {/* Current for the list and for one conversation, but not for the New Chat page. */}
            <NavLink to="/conversations" end={pathname.startsWith('/conversations/new')}>
              Conversations
            </NavLink>
            <NavLink to="/documents">Documents</NavLink>

            {/* Logout is client-side only: the API has no logout endpoint, and DELETE /auth/me
                deletes the account, so nothing here calls the server. The session listener in
                SessionBridge takes the user to the login page. */}
            <button
              type="button"
              onClick={() => {
                logout()
              }}
            >
              Logout
            </button>
          </nav>
        )}
      </header>

      <main className="content">
        <Outlet />
      </main>
    </div>
  )
}

export default AppLayout
