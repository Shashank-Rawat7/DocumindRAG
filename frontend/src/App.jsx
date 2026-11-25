import { BrowserRouter } from 'react-router-dom'

import AppRoutes from './AppRoutes'
import ErrorBoundary from './ErrorBoundary'

// The browser router only. The routes live in AppRoutes so tests can mount them in a MemoryRouter.
// The error boundary is outside the router so that it also covers a failure in the router's own
// children (the session bridge, the layout and every page).
function App() {
  return (
    <ErrorBoundary>
      <BrowserRouter>
        <AppRoutes />
      </BrowserRouter>
    </ErrorBoundary>
  )
}

export default App
