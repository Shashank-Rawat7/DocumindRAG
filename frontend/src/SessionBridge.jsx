import { useEffect, useRef } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'

import { clearAllDrafts } from './askDraft'
import {
  buildLoginUrl,
  isAuthPagePath,
  onSessionEnd,
  setSessionExpiredHandler,
  startStorageSync,
} from './session'

// Connects the session (session.js knows nothing about the router) to the router. It renders
// nothing. While it is mounted:
//  - an expired session sends the user to the login page, remembering where they were
//  - a logout (here, or in another tab) sends the user to the login page
//  - another tab signing in as someone else sends the user to "/", where the guard shows the
//    new user's page
//  - changes made by other tabs are followed (the storage sync)
//  - on a logout or a replaced session, every saved unsent question is removed (an expiry keeps
//    them: that is what they are saved for)
// Every redirect replaces the current history entry, so Back never returns to a page the user can
// no longer use.
function SessionBridge() {
  const navigate = useNavigate()
  const location = useLocation()

  // The effect below must run once, because starting the storage sync reads the baseline it
  // judges other tabs by, and starting it again at a bad moment could swallow a pending change.
  // So the values it needs live in refs that are refreshed after every render. (navigate changes
  // whenever the location does.)
  const navigateRef = useRef(navigate)
  const locationRef = useRef(location)

  useEffect(() => {
    navigateRef.current = navigate
    locationRef.current = location
  })

  useEffect(() => {
    // The login URL is built from the router's location (not window.location), so it is right
    // under any router. Never redirect away from the login or register page itself.
    setSessionExpiredHandler(() => {
      if (isAuthPagePath(locationRef.current.pathname)) {
        return
      }

      navigateRef.current(buildLoginUrl(locationRef.current), { replace: true })
    })

    const stopListening = onSessionEnd((reason) => {
      if (reason === 'logout' || reason === 'replaced') {
        clearAllDrafts()
      }

      if (reason === 'logout') {
        // A visitor already on the login or register page has nowhere to be sent.
        if (!isAuthPagePath(locationRef.current.pathname)) {
          navigateRef.current('/login', { replace: true })
        }
      } else if (reason === 'replaced') {
        // Known inefficiency (accepted in the F1.3 review, to be revisited in F1.4): the guard
        // remounts the protected page when the new identity is adopted, and this redirect then
        // mounts it a second time, so the new user's page asks for its data twice. Both mounts use
        // the new token and nothing of the old user is shown.
        navigateRef.current('/', { replace: true })
      }
    })

    const stopSync = startStorageSync()

    return () => {
      stopSync()
      stopListening()
      // Back to the default handler (a full-page navigation).
      setSessionExpiredHandler(null)
    }
  }, [])

  return null
}

export default SessionBridge
