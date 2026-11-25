import { BrowserRouter } from 'react-router-dom'

import AppRoutes from './AppRoutes'

// The browser router only. The routes live in AppRoutes so tests can mount them in a MemoryRouter.
function App() {
  return (
    <BrowserRouter>
      <AppRoutes />
    </BrowserRouter>
  )
}

export default App
