import { describe, expect, it } from 'vitest'

// frontend/index.html is the one page the browser loads; its title is what appears in the tab and
// in the history. `?raw` makes Vite hand over the file's text (the test environment's
// import.meta.url is an http address, so the file cannot be read from disk by URL).
import html from '../index.html?raw'

const page = new DOMParser().parseFromString(html, 'text/html')

describe('index.html', () => {
  it('has the title "DocuMind"', () => {
    expect(page.title).toBe('DocuMind')
  })

  it('still has the root element the app mounts into', () => {
    expect(page.getElementById('root')).not.toBeNull()
  })
})
