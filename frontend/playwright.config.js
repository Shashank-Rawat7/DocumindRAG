// Browser smoke test (F1.9.3). Chromium only, one worker, no retries.
//
// This config does NOT start any server. The backend must be started by hand in a terminal where
// the scratch DATABASE_URL and the other settings are set; started any other way it would fall
// back to .env, which names the production database. Vite must run on exactly port 5173
// (`npm run dev -- --port 5173 --strictPort`), because the backend CORS rule allows only
// http://localhost:5173.
//
// WARNING: a trace (trace: 'retain-on-failure' below) records every request and response of the
// failed test, including request headers and bodies. That means passwords and bearer tokens can be
// inside it. Only ever generate traces with disposable smoke-test accounts, keep test-results/
// out of Git (it is ignored) and delete it after reviewing a failure.
import { defineConfig, devices } from '@playwright/test'

export default defineConfig({
  testDir: './e2e',
  testMatch: '**/*.spec.js',
  outputDir: './test-results',
  globalSetup: './e2e/global-setup.js',

  // Serial: the scenarios share users and a rate-limit budget (5 per minute per route).
  fullyParallel: false,
  workers: 1,
  retries: 0,
  forbidOnly: true,

  timeout: 120_000,
  globalTimeout: 20 * 60_000,
  expect: { timeout: 10_000 },

  // The list reporter only. The HTML reporter writes JavaScript assets into playwright-report/,
  // which `eslint .` would then lint.
  reporter: 'list',

  use: {
    baseURL: 'http://localhost:5173',
    actionTimeout: 15_000,
    navigationTimeout: 30_000,
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    video: 'off',
  },

  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
})
