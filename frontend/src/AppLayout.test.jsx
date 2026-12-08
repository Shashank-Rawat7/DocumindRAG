import { act, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'

import AppLayout from './AppLayout'
import { logout } from './session'

function Where() {
  return <p data-testid="location">{useLocation().pathname}</p>
}

// The frame alone, with a stand-in for every page, so that nothing here depends on a page.
function renderAt(path) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route element={<AppLayout />}>
          <Route path="*" element={<Where />} />
        </Route>
      </Routes>
    </MemoryRouter>,
  )
}

const signIn = () => localStorage.setItem('access_token', 'tok-layout')
const links = () => within(screen.getByRole('navigation', { name: 'Main' })).getAllByRole('link')
const currentLinks = () =>
  links()
    .filter((link) => link.getAttribute('aria-current') === 'page')
    .map((link) => link.textContent)

describe('the sidebar', () => {
  it('offers New Chat, Conversations, Documents and Logout, in that order, and nothing else', () => {
    signIn()
    renderAt('/documents')

    const nav = screen.getByRole('navigation', { name: 'Main' })

    expect(links().map((link) => [link.textContent, link.getAttribute('href')])).toEqual([
      ['New Chat', '/conversations/new'],
      ['Conversations', '/conversations'],
      ['Documents', '/documents'],
    ])
    expect(within(nav).getAllByRole('button').map((button) => button.textContent)).toEqual([
      'Logout',
    ])
  })

  it('makes no request of its own', () => {
    const fetchSpy = vi.fn()
    vi.stubGlobal('fetch', fetchSpy)
    signIn()

    renderAt('/documents')

    expect(fetchSpy).not.toHaveBeenCalled()
  })

  it.each([
    ['/documents', 'Documents'],
    ['/conversations', 'Conversations'],
    ['/conversations/12', 'Conversations'],
    ['/conversations/new', 'New Chat'],
  ])('marks one link as the current page at %s', (path, name) => {
    signIn()
    renderAt(path)

    expect(currentLinks()).toEqual([name])
  })

  it('goes to the new-chat page', async () => {
    signIn()
    renderAt('/documents')

    await userEvent.setup().click(screen.getByRole('link', { name: 'New Chat' }))

    expect(screen.getByTestId('location')).toHaveTextContent('/conversations/new')
  })

  it('shows only the name when signed out, and follows a logout', () => {
    signIn()
    renderAt('/documents')

    act(() => {
      logout()
    })

    expect(screen.queryByRole('navigation')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Logout' })).not.toBeInTheDocument()
    expect(screen.getByText('DocuMind')).toBeInTheDocument()
  })
})
