// Saving a Blob as a file: the temporary link and object URL, and that both are cleaned up.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { downloadFile } from './downloadFile'

// jsdom has neither of the object URL functions, so they are put there for these tests.
beforeEach(() => {
  URL.createObjectURL = vi.fn(() => 'blob:test-url')
  URL.revokeObjectURL = vi.fn()
  vi.useFakeTimers()
})

afterEach(() => {
  vi.useRealTimers()
  delete URL.createObjectURL
  delete URL.revokeObjectURL
})

// What the link looked like at the moment it was clicked.
function recordClicks() {
  const clicks = []

  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function click() {
    clicks.push({
      href: this.getAttribute('href'),
      download: this.download,
      connected: this.isConnected,
      revoked: URL.revokeObjectURL.mock.calls.length,
    })
  })

  return clicks
}

describe('downloadFile', () => {
  it('clicks a link to the Blob, under the given name, once', () => {
    const clicks = recordClicks()
    const blob = new Blob(['hello'])

    downloadFile(blob, 'Q3 report — 日本.pdf')

    expect(URL.createObjectURL).toHaveBeenCalledTimes(1)
    expect(URL.createObjectURL).toHaveBeenCalledWith(blob)
    expect(clicks).toEqual([
      { href: 'blob:test-url', download: 'Q3 report — 日本.pdf', connected: true, revoked: 0 },
    ])
  })

  it('removes the link at once and releases the URL only in a later task', () => {
    recordClicks()

    downloadFile(new Blob(['x']), 'a.txt')

    expect(document.querySelector('a')).toBeNull()
    expect(URL.revokeObjectURL).not.toHaveBeenCalled()

    vi.runAllTimers()

    expect(URL.revokeObjectURL).toHaveBeenCalledTimes(1)
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:test-url')
  })

  it('removes the link and releases the URL when the click throws', () => {
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {
      throw new Error('blocked')
    })

    expect(() => downloadFile(new Blob(['x']), 'a.txt')).toThrow('blocked')
    vi.runAllTimers()

    expect(document.querySelector('a')).toBeNull()
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:test-url')
  })

  it('releases the URL when the link cannot be made', () => {
    vi.spyOn(document, 'createElement').mockImplementation(() => {
      throw new Error('no element')
    })

    expect(() => downloadFile(new Blob(['x']), 'a.txt')).toThrow('no element')
    vi.runAllTimers()

    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:test-url')
  })
})
