import { Fragment, useEffect, useState, useSyncExternalStore } from 'react'
import { Navigate, useLocation } from 'react-router-dom'

import { buildLoginUrl, captureSession, getToken, onSessionEnd, subscribeSession } from './session'

// Both are plain functions defined once, so React sees stable snapshots between changes.
function currentGeneration() {
  return captureSession().generation
}

function hasToken() {
  return Boolean(getToken())
}

// Guards a page that needs a session. Without a token the visitor goes to the login page, which
// remembers where they were. This only checks that there is a token: the server stays the
// authority on whether it is valid, and an expired one is handled when a request is refused.
//
// The page is keyed by the session generation, which changes exactly when the identity does (a new
// login, or a session adopted from another tab). A changed key remounts the page, so nothing the
// previous user saw or typed can survive into the next session. Ordinary re-renders, other storage
// events and anything else that leaves the identity alone keep the key, and so keep the page state.
function RequireAuth({ children }) {
  const location = useLocation()
  const generation = useSyncExternalStore(subscribeSession, currentGeneration)
  const isAuthenticated = useSyncExternalStore(subscribeSession, hasToken)

  // The session generation at which the user logged out (here or in another tab), or null. A
  // logout is deliberate, so the login page it leads to must not remember this page; an expiry or
  // a first visit without a session must. The session tells its listeners before it notifies its
  // subscribers, so this is set in the same render that finds the token gone. A new identity
  // changes the generation, which makes an old value stop applying without any reset.
  const [loggedOutAt, setLoggedOutAt] = useState(null)

  useEffect(
    () =>
      onSessionEnd((reason) => {
        if (reason === 'logout') {
          setLoggedOutAt(currentGeneration())
        }
      }),
    [],
  )

  if (!isAuthenticated) {
    const loggedOut = loggedOutAt === currentGeneration()
    return <Navigate to={loggedOut ? '/login' : buildLoginUrl(location)} replace />
  }

  return <Fragment key={generation}>{children}</Fragment>
}

export default RequireAuth
