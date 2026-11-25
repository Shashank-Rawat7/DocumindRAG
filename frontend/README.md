# DocuMind frontend

The browser application for DocuMind: register and log in, upload documents and watch their
extraction and indexing status, ask questions, and read past conversations with their citations.

It is a single-page application built with React 19, Vite 8 and React Router 7, written in plain
JavaScript (JSX) with JSDoc. Tests use Vitest (jsdom and React Testing Library); browser tests use
Playwright (Chromium only). The frontend communicates with the project's FastAPI backend.

The commands below are run from this `frontend/` folder in Windows PowerShell. No command here was
executed while this file was written; they come from `package.json` and the configuration files.
This guide does not specify minimum supported Node.js or npm versions.

## Setup and running

```powershell
npm install
npm run dev -- --port 5173 --strictPort
```

**The frontend must be served from the origin `http://localhost:5173`.** The backend's CORS
configuration currently permits exactly that one origin (`allow_origins` in `app/main.py`), so the
scheme, host name and port all have to match. `http://127.0.0.1:5173`, or the same host on any other
port, is a different origin and is **not** equivalent under the current configuration: the browser
would block the page's API requests. `--strictPort` makes Vite fail instead of silently choosing
another port.

This restriction is about the origin of the *frontend*. It does not mean the backend cannot be
reached through a `127.0.0.1` address.

The backend must be running separately; the frontend development server does not start it.

## Scripts

| Command | What it does (`package.json`) |
|---|---|
| `npm run dev` | starts the Vite development server (`vite`) |
| `npm run build` | production build into `dist/` (`vite build`) |
| `npm run preview` | serves the production build locally (`vite preview`) |
| `npm run lint` | ESLint over the whole folder (`eslint .`) |
| `npm test` | Vitest, single run (`vitest run`) |
| `npm run test:watch` | Vitest in watch mode (`vitest`) |
| `npm run test:e2e` | Playwright tests (`playwright test`); read the E2E runbook first |

## API base URL

The API base URL defaults to `http://localhost:8000/api/v1` (`src/api.js`). Override it with the
`VITE_API_BASE_URL` variable, for example in a Vite environment file such as `frontend/.env.local`
(`*.local` files are ignored by `frontend/.gitignore`). Trailing slashes are removed. Vite reads the
variable when the dev server or the build starts, so restart after changing it.

Pointing the frontend at a backend on another host or port does not change the CORS rule above: the
backend still permits browser requests only from the frontend origin `http://localhost:5173`.

## Pages

Routes are defined in `src/AppRoutes.jsx`.

| Route | Page |
|---|---|
| `/` | redirects to `/documents` |
| `/login`, `/register` | sign in and account creation (no sign-in required) |
| `/documents` | uploads, document list and indexing status |
| `/conversations` | conversation history |
| `/conversations/new` | ask a first question |
| `/conversations/:conversationId` | a conversation, its answers and citations |

The documents and conversations pages require a signed-in user. The access token is kept in the
browser's `localStorage` under the key `access_token` (`src/session.js`). When the backend answers
a protected request with 401, the session ends and the app redirects to `/login?next=<path>`.

## Testing

```powershell
npm test          # unit and component tests (Vitest, jsdom)
npm run lint      # ESLint
npm run build     # production build
```

Vitest runs `src/**/*.test.{js,jsx}` in a simulated browser at `http://localhost:5173/`
(`vitest.config.js`). A setup file (`src/test/setup.js`) prepares matchers and DOM cleanup and
guards against real network requests, so these tests do not need the backend.

## Browser (Playwright) tests

The Playwright tests are different: they drive a real browser against a manually started backend
and frontend, create real accounts and leave data behind. They need a scratch database and
precautions about credentials in traces and screenshots. Follow
[`../docs/e2e-smoke-testing.md`](../docs/e2e-smoke-testing.md) and do not run `npm run test:e2e`
without reading it.
