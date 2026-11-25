import { expect, test } from '@playwright/test'

// F1.9.3a: the only test at this stage. It proves the harness works end to end and sends no
// application API request: an unauthenticated visit to "/" is redirected to the login page by the
// client itself (RequireAuth reads the session only), so the backend is never called by the page.
test('the app opens and an unauthenticated visitor lands on the login page', async ({ page }) => {
  await page.goto('/')
  await expect(page).toHaveURL(/\/login/)
  await expect(page.getByRole('heading', { name: 'Login to DocuMind' })).toBeVisible()
})
