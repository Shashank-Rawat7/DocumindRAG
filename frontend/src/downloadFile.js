// Hands a file that is already in memory to the browser, to be saved under `filename`. This is the
// one place that touches object URLs: temporary browser addresses that point at a Blob. The browser
// may still adjust the name (for example, it replaces characters a file name cannot hold).

/**
 * @param {Blob} blob
 * @param {string} filename
 */
export function downloadFile(blob, filename) {
  const url = URL.createObjectURL(blob)
  let link = null

  try {
    link = document.createElement('a')
    link.href = url
    // Makes the browser save the file instead of opening it.
    link.download = filename
    document.body.append(link)
    link.click()
  } finally {
    // Both are removed even if something above threw.
    link?.remove()
    // Released in a later task, not at once: a browser may read the URL after click() returns.
    setTimeout(() => URL.revokeObjectURL(url), 0)
  }
}
