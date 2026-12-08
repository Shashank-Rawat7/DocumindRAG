import { useState } from 'react'
import { login } from './api'
import { Link } from 'react-router-dom'
import { useLocation, useNavigate, useSearchParams } from 'react-router-dom'
import { isAbortError } from './apiErrors'
import { safeNextPath } from './session'

function Login() {
  const navigate = useNavigate()
  const [searchParams] = useSearchParams()
  // Set by the registration page when it sends a new user here.
  const registered = useLocation().state?.registered === true

  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')

  const handleSubmit = async (event) => {
        event.preventDefault()

        // The last attempt's error must not be read as the answer to this one.
        setError('')
        setLoading(true)

        // True when a newer login attempt replaced this one (see login() in api.js).
        let superseded = false

        try {
            await login(email, password)

            setSuccess('Login successful!')
            setError('')

            // Back to where an expired session left off, when that is a safe same-origin path.
            navigate(safeNextPath(searchParams.get('next')) ?? '/documents', { replace: true })
        }
        catch (err) {
            // A replaced attempt ends quietly: the newer attempt decides what the page shows and
            // owns the busy state.
            if (isAbortError(err)) {
                superseded = true
                return
            }

            setError(err.message)
            setSuccess('')
        } 
        finally {
            if (!superseded) {
                setLoading(false)
            }
        }
  }
       
  return (
    <div className="page auth-page">
      <h1>Login to DocuMind</h1>

      {error && <p role="alert">{error}</p>}

      {success && <p role="status">{success}</p>}

      {registered && !error && !success && (
        <p role="status">Account created. Please log in.</p>
      )}

      <form className="card" onSubmit={handleSubmit}>
        <div className="field">
          <label htmlFor="email">Email</label>

          <input
            id="email"
            type="email"
            autoComplete="email"
            required
            value={email}
            onChange={(event) => setEmail(event.target.value)}
          />
        </div>

        <div className="field">
          <label htmlFor="password">Password</label>

          <input
            id="password"
            type="password"
            autoComplete="current-password"
            required
            value={password}
            onChange={(event) => setPassword(event.target.value)}
          />
        </div>

        <button type="submit" disabled={loading}>
            {loading ? 'Logging in...' : 'Login'}
        </button>
      </form>
      <p>
        Don't have an account? <Link to="/register">Register</Link>
      </p>
    </div>
  )
}

export default Login