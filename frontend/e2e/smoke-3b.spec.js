/* global Buffer */
// F1.9.3b browser smoke scenarios: S1a, S1b, S1c, S2, S3 and S6, in ONE serial group.
//
// Run only on purpose, from the frontend folder, after the backend (scratch database) and Vite are
// up and E2E_STAGE=b, E2E_RUN_ID and E2E_PASSWORD are set in that window:
//   npx playwright test e2e/smoke-3b.spec.js --max-failures=1
//
// All six tests share one browser context and page, so the login of S1c carries into S2 and S3.
// A failed test skips the rest of the group (serial mode), and a halt (see support/guard.js) stops
// everything after a 429 or a 5xx. There are no retries.
//
// No trace is recorded for this file: a trace holds request bodies and headers, that is, the
// password and the bearer token (see the top-level test.use below for why it must be switched off
// here and not in the config or the group). A failed test gets a screenshot and a
// "METHOD path status" log. Also set PLAYWRIGHT_NO_COPY_PROMPT=1 in the run window: without it
// Playwright writes an error-context.md whose page snapshot includes typed field values.
//
// This group never deletes an account except C, inside S6 (that is the scenario). A and B are
// left alone; their cleanup belongs to 3c. What the run may have created is reported (printed, and
// attached when available) after the group, for information only; nothing is deleted because of
// that report.
import { expect, test } from '@playwright/test'

import {
  assertNotHalted,
  assertTokenIsFor,
  attachDiagnostics,
  attachGuard,
  fillSecret,
  noteApiResponse,
  pace,
} from './support/guard.js'
import { API_BASE, BASE_URL, STAGE, readRunConfig } from './support/run.js'

// Always differs from the real password (its last character is changed), so S1b can never be a
// successful login by accident. Same length and charset, so it stays valid input for the backend.
const wrongPasswordFor = (password) => `${password.slice(0, -1)}${password.endsWith('x') ? 'y' : 'x'}`

const EXTRACTION_TIMEOUT_MS = 60_000
const INDEXING_TIMEOUT_MS = 180_000
const INDEXING_TEST_TIMEOUT_MS = 240_000
const INDEXING_RELOAD_INTERVAL_MS = 5_000

// Whatever a not-yet-indexed document could offer as an action (see ACTION_LABELS in indexingRequest.js).
const INDEX_ACTION_BUTTON = /^(Index now|Retry indexing|Re-index|Request indexing again)/

// Top level on purpose. Playwright refuses test.use({ trace }) inside a describe ("forces a new
// worker"), and the config's trace: 'retain-on-failure' would otherwise start a trace chunk on
// every browser context that exists when a test starts, the manually created shared one and its
// API request context included. With 'off' no chunk is started, so no trace.zip can hold the
// password, the bearer token or a request body. This file holds only the smoke group.
test.use({ trace: 'off' })

test.describe('F1.9.3b smoke: S1a, S1b, S1c, S2, S3, S6', () => {
  test.describe.configure({ mode: 'serial' })
  test.skip(
    STAGE !== 'b',
    'Set E2E_STAGE=b (with E2E_RUN_ID and E2E_PASSWORD) to run the F1.9.3b smoke scenarios.',
  )

  let config
  let context
  let page

  // The token itself: only for the identity check and the DELETE. Never put it in an assertion,
  // because a failed assertion prints the received value.
  const readToken = () => page.evaluate(() => window.localStorage.getItem('access_token'))

  // For assertions: a boolean, so a failure message cannot contain the token.
  const hasToken = async () => (await readToken()) !== null

  const uploadName = () => `smoke-${config.runId}.txt`

  // What this run may have created. A state becomes 'possible' BEFORE the click that attempts the
  // request: the click may fail before anything is sent, or the request may reach the server and
  // its answer may never reach the browser, and the code cannot tell which. So 'possible' means
  // "attempted", never "sent". It becomes 'confirmed' only when the page shows the success text,
  // and C becomes 'deleted' only on a 204. cDeleteAttempted is set just before the DELETE call,
  // with the same meaning.
  const leftovers = { a: 'none', c: 'none', cDeleteAttempted: false, upload: 'none' }

  // A plain-text, secret-free account of the above (emails and a file name only), or '' when the
  // run created nothing. Informational: nothing is deleted because of it.
  const leftoverReport = () => {
    if (!config) {
      return ''
    }

    const lines = []

    for (const letter of ['a', 'c']) {
      const email = config.emails[letter]
      const state = leftovers[letter]

      if (state === 'possible') {
        lines.push(`- ${email}: POTENTIALLY created (a registration was attempted; whether the server created the account is not confirmed)`)
      } else if (state === 'deleted') {
        lines.push(`- ${email}: was created and then deleted (HTTP 204 confirmed)`)
      } else if (state === 'confirmed' && letter === 'c' && leftovers.cDeleteAttempted) {
        lines.push(`- ${email}: was created; its deletion was attempted but not confirmed, so it may or may not still exist`)
      } else if (state === 'confirmed') {
        lines.push(`- ${email}: was created (the success message was shown); this run did not delete it`)
      }
    }

    if (leftovers.upload === 'possible') {
      lines.push(`- ${uploadName()} (A's upload): POTENTIALLY stored (an upload was attempted; whether the server stored it is not confirmed)`)
    } else if (leftovers.upload === 'confirmed') {
      lines.push(`- ${uploadName()} (A's upload): was stored (the success message was shown); this run did not delete it`)
    }

    if (lines.length === 0) {
      return ''
    }

    return [
      ...lines,
      'Informational only: nothing is deleted because of this report. The only deletion this run attempts is C, inside S6.',
      'Use a NEW E2E_RUN_ID for any re-run; 3c is where A (and its file) is removed.',
    ].join('\n')
  }

  // Playwright's failure snapshot (error-context.md) lists the VALUE of every input except
  // checkbox, radio and file, password fields included. Emptying them first keeps a typed password
  // out of that file. Best effort: it never throws, never waits more than 3 s, and prints nothing,
  // so it cannot hide or replace the failure that is being reported.
  const clearPasswordFields = async () => {
    if (!page) {
      return
    }

    let timer
    try {
      const clearing = page
        .locator('input[type="password"]')
        .evaluateAll((inputs) => {
          for (const input of inputs) {
            input.value = ''
          }
        })
        .catch(() => {})

      await Promise.race([
        clearing,
        new Promise((resolve) => {
          timer = setTimeout(resolve, 3_000)
        }),
      ])
    } catch {
      // Ignored on purpose; see above.
    } finally {
      clearTimeout(timer)
    }
  }

  test.beforeAll(async ({ browser }) => {
    config = readRunConfig()
    context = await browser.newContext({ baseURL: BASE_URL })
    attachGuard(context)
    page = await context.newPage()
  })

  test.afterAll(async () => {
    const report = leftoverReport()

    if (report !== '') {
      // The printed copy is the report. The attachment below is a bonus: Playwright runs afterAll
      // hooks inside the last test that ran, with that test's info still current, so test.info()
      // is available here and the file is attached to that test (worker/workerProcessEntry.js,
      // around lines 1589, 1676-1700 and 1722). If it ever is not, nothing is lost.
      console.log(`\nF1.9.3b run ${config.runId}: what this run may have left behind\n${report}\n`)

      try {
        await test.info().attach('leftovers.txt', { body: report, contentType: 'text/plain' })
      } catch {
        // The printed copy above is enough.
      }
    }

    await context?.close()
  })

  test.beforeEach(() => {
    assertNotHalted()
  })

  test.afterEach(async () => {
    const info = test.info()

    await clearPasswordFields()

    if (info.status !== info.expectedStatus && page) {
      try {
        await attachDiagnostics(info, page)
      } catch {
        // Diagnostics are a courtesy; they must not replace the real failure.
      }
    }

    // A halt during a test that itself passed still fails it, so nothing after it can run.
    assertNotHalted()
  })

  test('S1a: register user A', async () => {
    await page.goto('/register')
    await expect(page.getByRole('heading', { name: 'Create your DocuMind account' })).toBeVisible()

    await page.getByLabel('Email', { exact: true }).fill(config.emails.a)
    await fillSecret(page.getByLabel('Password', { exact: true }), config.password, 'password')

    await pace('register')
    leftovers.a = 'possible'
    await page.getByRole('button', { name: 'Register', exact: true }).click()

    await expect(page.getByText('Account created successfully!')).toBeVisible()
    leftovers.a = 'confirmed'
  })

  test('S1b: a wrong password is refused and leaves the visitor on the login page', async () => {
    await page.goto('/login')
    await expect(page.getByRole('heading', { name: 'Login to DocuMind' })).toBeVisible()

    await page.getByLabel('Email', { exact: true }).fill(config.emails.a)
    await fillSecret(page.getByLabel('Password', { exact: true }), wrongPasswordFor(config.password), 'password')

    await pace('login')
    await page.getByRole('button', { name: 'Login', exact: true }).click()

    await expect(page.getByText('Incorrect email or password')).toBeVisible()
    await expect(page).toHaveURL(/\/login$/)
    expect(await hasToken()).toBe(false)
  })

  test('S1c: login as user A reaches the documents page', async () => {
    await page.goto('/login')
    await expect(page.getByRole('heading', { name: 'Login to DocuMind' })).toBeVisible()

    await page.getByLabel('Email', { exact: true }).fill(config.emails.a)
    await fillSecret(page.getByLabel('Password', { exact: true }), config.password, 'password')

    await pace('login')
    await page.getByRole('button', { name: 'Login', exact: true }).click()

    await expect(page).toHaveURL(/\/documents$/)
    await expect(page.getByRole('heading', { name: 'My Documents' })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Logout' })).toBeVisible()

    assertTokenIsFor(await readToken(), config.emails.a)
  })

  test('S2: upload a text file and wait for extraction', async () => {
    const text =
      `DocuMind browser smoke test ${config.runId}. ` +
      'This short paragraph exists only so that text extraction and indexing have something to process.\n'

    // In memory: no file on disk. The name and type pass both the page's check and the backend's
    // (extension .txt, MIME type stored but not validated, non-empty UTF-8, far below 10 MB).
    await page.getByLabel('File', { exact: true }).setInputFiles({
      name: uploadName(),
      mimeType: 'text/plain',
      buffer: Buffer.from(text, 'utf8'),
    })

    await pace('upload')
    leftovers.upload = 'possible'
    await page.getByRole('button', { name: 'Upload Document', exact: true }).click()

    await expect(page.getByText('Document uploaded successfully!')).toBeVisible()
    leftovers.upload = 'confirmed'
    await expect(page.getByRole('heading', { name: uploadName(), level: 2 })).toBeVisible()

    // The page polls the extraction status by itself. Stop as soon as it is Completed or Failed.
    const extraction = async () => {
      if ((await page.getByText('Status: Failed').count()) > 0) {
        return 'failed'
      }
      if ((await page.getByText('Status: Completed').count()) > 0) {
        return 'completed'
      }
      return 'waiting'
    }

    await expect.poll(extraction, { timeout: EXTRACTION_TIMEOUT_MS, intervals: [1_000] }).not.toBe('waiting')
    expect(await extraction()).toBe('completed')
  })

  test('S3: automatic indexing makes the document indexed', async () => {
    test.setTimeout(INDEXING_TEST_TIMEOUT_MS)

    // The index status is read once per page load, so each look is a reload.
    const deadline = Date.now() + INDEXING_TIMEOUT_MS
    let lastLine = '(not read yet)'
    let indexed = false

    while (!indexed && Date.now() < deadline) {
      await page.reload()
      await expect(page.getByRole('heading', { name: uploadName(), level: 2 })).toBeVisible()

      const statusLine = page.getByText(/^Index status/).first()
      await statusLine.waitFor({ timeout: 30_000 })
      lastLine = ((await statusLine.textContent()) ?? '').trim()

      if (lastLine === 'Index status: Indexed') {
        indexed = true
      } else if (/failed/i.test(lastLine)) {
        throw new Error(`Indexing failed: "${lastLine}"`)
      } else {
        await page.waitForTimeout(INDEXING_RELOAD_INTERVAL_MS)
      }
    }

    if (!indexed) {
      throw new Error(`Indexing did not finish within ${INDEXING_TIMEOUT_MS / 1000} s. Last status line: "${lastLine}"`)
    }

    await expect(page.getByRole('button', { name: INDEX_ACTION_BUTTON })).toHaveCount(0)
  })

  test('S6: a deleted user is sent to the login page by the next protected request', async () => {
    // A leaves explicitly: registering and logging in while A is signed in would replace the
    // session and muddy what this scenario shows.
    await page.getByRole('button', { name: 'Logout' }).click()
    await expect(page).toHaveURL(/\/login$/)
    expect(await hasToken()).toBe(false)

    // Register C (public page, reached through the link: no reload).
    await page.getByRole('link', { name: 'Register', exact: true }).click()
    await expect(page.getByRole('heading', { name: 'Create your DocuMind account' })).toBeVisible()
    await page.getByLabel('Email', { exact: true }).fill(config.emails.c)
    await fillSecret(page.getByLabel('Password', { exact: true }), config.password, 'password')
    await pace('register')
    leftovers.c = 'possible'
    await page.getByRole('button', { name: 'Register', exact: true }).click()
    await expect(page.getByText('Account created successfully!')).toBeVisible()
    leftovers.c = 'confirmed'

    // Log C in. The page's own first document list is waited for (registered before the click,
    // so it cannot be missed): it shows this token WORKED before C is deleted.
    await page.getByRole('link', { name: 'Login', exact: true }).click()
    await expect(page.getByRole('heading', { name: 'Login to DocuMind' })).toBeVisible()
    await page.getByLabel('Email', { exact: true }).fill(config.emails.c)
    await fillSecret(page.getByLabel('Password', { exact: true }), config.password, 'password')
    const firstDocumentList = page.waitForResponse(
      (response) => response.request().method() === 'GET' && response.url() === `${API_BASE}/documents?skip=0&limit=100`,
    )
    // If the test fails before this is awaited, the rejection must not surface on its own.
    firstDocumentList.catch(() => {})
    await pace('login')
    await page.getByRole('button', { name: 'Login', exact: true }).click()
    await expect(page).toHaveURL(/\/documents$/)
    await expect(page.getByRole('heading', { name: 'My Documents' })).toBeVisible()
    expect((await firstDocumentList).status()).toBe(200)

    // Let the page finish its own requests, so none is still in flight when C is deleted (such a
    // request could end the session early and remove the link clicked below).
    await expect(page.getByText('Loading documents...')).toHaveCount(0)
    await page.waitForLoadState('networkidle')

    // Delete exactly C, and only after the stored token is shown to be C's.
    const token = await readToken()
    assertTokenIsFor(token, config.emails.c)

    leftovers.cDeleteAttempted = true
    let deleteStatus
    try {
      const response = await context.request.delete(`${API_BASE}/auth/me`, {
        headers: { Authorization: `Bearer ${token}` },
      })
      deleteStatus = response.status()
    } catch {
      throw new Error('DELETE /auth/me raised an error; whether C was deleted is unknown.')
    }
    noteApiResponse('DELETE', '/auth/me', deleteStatus)
    expect(deleteStatus).toBe(204)
    leftovers.c = 'deleted'

    // A guaranteed fresh protected request: the Conversations page is a different route from the
    // one the login landed on, so clicking its link always mounts it, and it loads its list on mount.
    const conversationsRequest = page.waitForResponse(
      (response) =>
        response.request().method() === 'GET' && response.url().startsWith(`${API_BASE}/conversations`),
    )
    await page.getByRole('link', { name: 'Conversations', exact: true }).click()
    const refused = await conversationsRequest

    expect(refused.status()).toBe(401)

    let body
    try {
      body = await refused.json()
    } catch {
      throw new Error('The 401 answer arrived but its body could not be read.')
    }
    expect(body?.detail).toBe('User not found')

    // The session ended: back on the login page, remembering where the user was, with no token.
    await expect(page).toHaveURL(/\/login\?/)
    expect(new URL(page.url()).searchParams.get('next')).toBe('/conversations')
    await expect(page.getByRole('heading', { name: 'Login to DocuMind' })).toBeVisible()
    expect(await hasToken()).toBe(false)
  })
})
