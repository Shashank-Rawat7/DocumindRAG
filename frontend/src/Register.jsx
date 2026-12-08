import { useRef, useState } from 'react'
import { register } from './api'
import { Link, useNavigate } from 'react-router-dom'

function Register() {
  const navigate = useNavigate()
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  // Set synchronously before the request starts. The disabled button only takes effect after
  // React has re-rendered, so a second submit event in the same tick would still get through
  // without this.
  const submittingRef = useRef(false)

  const handleSubmit = async (event) => {
    event.preventDefault()

    if (submittingRef.current) {
      return
    }
    submittingRef.current = true

    setError('')
    setLoading(true)

    try {
      await register(email, password)

      // No session is created: the new user logs in on the next page. "replace" keeps Back from
      // returning to the filled form.
      navigate('/login', { replace: true, state: { registered: true } })
    }
    catch (err) {
      setError(err.message)
    }
    finally {
      submittingRef.current = false
      setLoading(false)
    }
}

  return (
    <div className="page auth-page">
      <h1>Create your DocuMind account</h1>

      {error && <p role="alert">{error}</p>}

      <form className="card" onSubmit={handleSubmit} aria-busy={loading}>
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
            autoComplete="new-password"
            required
            minLength={8}
            aria-describedby="password-hint"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
          />
          <p id="password-hint">At least 8 characters.</p>
        </div>

        <button type="submit" disabled={loading}>
            {loading ? 'Creating account...' : 'Register'}
        </button>
      </form>
      <p>
        Already have an account? <Link to="/login">Login</Link>
      </p>
    </div>
  )
}

export default Register