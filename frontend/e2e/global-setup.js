// Runs once before the tests. It only CHECKS that the two servers are up: it starts nothing and
// retries nothing. It sends exactly two plain GET requests:
//   1. the frontend page (the Vite server), and
//   2. GET /api/v1/health on the backend. That route has no dependencies: it was verified in the
//      backend source to touch no database, no embedding model and no LLM provider.
// It cannot tell which database the backend is connected to; that is checked separately, before
// the backend is started.
const FRONTEND_URL = 'http://localhost:5173/'
const HEALTH_URL = 'http://localhost:8000/api/v1/health'

async function get(label, url) {
  let response
  try {
    response = await fetch(url, { signal: AbortSignal.timeout(5000) })
  } catch {
    throw new Error(`${label} is not reachable at ${url}. Start it first (see the F1.9 runbook).`)
  }
  if (!response.ok) {
    throw new Error(`${label} answered HTTP ${response.status} at ${url}.`)
  }
  return response
}

export default async function globalSetup() {
  const page = await (await get('The frontend (Vite)', FRONTEND_URL)).text()
  if (!page.includes('id="root"')) {
    throw new Error(`Something is listening on ${FRONTEND_URL} but it is not the DocuMind frontend.`)
  }
  const health = await (await get('The backend', HEALTH_URL)).json()
  if (health?.status !== 'ok') {
    throw new Error('The backend health route did not report status "ok".')
  }
}
