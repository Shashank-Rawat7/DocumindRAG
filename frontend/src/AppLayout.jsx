import { useSyncExternalStore } from 'react'
import { Link, Outlet } from 'react-router-dom'

import { getToken, logout, subscribeSession } from './session'

// Whether a token is stored. A boolean, so React sees a stable snapshot between changes.
function hasToken() {
  return Boolean(getToken())
}

// The frame around every page: a header, then the page itself. The header shows the Logout button
// only while there is a session, and follows the session as it changes (this tab or another one).
function AppLayout() {
  const isAuthenticated = useSyncExternalStore(subscribeSession, hasToken)

  return (
    <div>
      <header>
        <strong>DocuMind</strong>

        {isAuthenticated && (
          <nav>
            <Link to="/documents">Documents</Link>
            <Link to="/conversations">Conversations</Link>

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

      <main>
        <Outlet />
      </main>
    </div>
  )
}

export default AppLayout
