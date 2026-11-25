import { render, screen } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import App from './App'

// A page that throws while rendering, standing in for any bug in the app below the router.
vi.mock('./AppRoutes', () => ({
  default: function ThrowingRoutes() {
    throw new Error('internal-failure-detail-do-not-show')
  },
}))

describe('App', () => {
  beforeEach(() => {
    vi.spyOn(console, 'error').mockImplementation(() => {}) // React logs the caught error
  })

  it('has an error boundary around the router: a failing page shows the fallback, not a blank page', () => {
    const { container } = render(<App />)

    expect(screen.getByRole('alert')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Reload page' })).toBeInTheDocument()
    expect(container.textContent).not.toContain('internal-failure-detail')
  })
})
