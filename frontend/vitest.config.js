import { defineConfig, mergeConfig } from 'vitest/config'

import viteConfig from './vite.config.js'

// Test-only configuration. It is kept apart from vite.config.js (which it extends) so that the
// dev server and `vite build` never see any test setting.
export default mergeConfig(
  viteConfig,
  defineConfig({
    test: {
      // A simulated browser (window, document, localStorage, FormData). The URL is the Vite dev
      // server's origin so relative URLs and window.location behave as they do in the browser.
      environment: 'jsdom',
      environmentOptions: { jsdom: { url: 'http://localhost:5173/' } },

      // Runs before every test file: matchers, DOM cleanup, and the "no real network" guard.
      setupFiles: ['./src/test/setup.js'],

      // Only these files are tests, so nothing else under src/ can be picked up by accident.
      include: ['src/**/*.test.{js,jsx}'],

      // Tests import describe/it/expect/vi explicitly. That keeps ESLint's config unchanged
      // (no extra globals to declare) and makes every test file say where its tools come from.
      globals: false,

      // Before each test, calls recorded by vi.fn() are cleared, vi.spyOn() spies are restored,
      // and globals set with vi.stubGlobal() are put back. Vitest does this at the START of the
      // next test, before beforeEach hooks, so an afterEach hook still sees the stubs. It only
      // touches vi.stubGlobal() stubs, never the storage objects that setup.js defines. Mock
      // *implementations* are not reset here: tests that use them set their own up (see
      // Login.test.jsx).
      clearMocks: true,
      restoreMocks: true,
      unstubGlobals: true,
    },
  }),
)
