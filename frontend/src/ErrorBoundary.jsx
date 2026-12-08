import { Component } from 'react'

// The last line of defence of the app. If any component below it throws while rendering, React
// would otherwise unmount the whole tree and leave an empty page. This shows a fixed message and
// a way to start over instead.
//
// What it deliberately does not do:
// - It never keeps or shows the error: the state is only "failed or not", and the fallback text is
//   fixed, so no exception message or stack trace can reach the page. (React itself still logs a
//   caught error to the browser console, where a developer can read it.)
// - It catches render-time errors only. Errors in event handlers, timers and async code are not
//   caught by an error boundary (React's rule); those pages handle their own failures.
//
// It has to be a class: React offers no hook for this. `onReload` exists so a test can observe the
// button; the app never passes it.
class ErrorBoundary extends Component {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  handleReload = () => {
    if (this.props.onReload) {
      this.props.onReload()
    } else {
      window.location.reload()
    }
  }

  render() {
    if (!this.state.failed) {
      return this.props.children
    }

    return (
      <div className="state-page state-page--standalone" role="alert">
        <h1>Something went wrong</h1>
        <p>The page could not be displayed. Reloading it may fix the problem.</p>
        <button type="button" onClick={this.handleReload}>
          Reload page
        </button>
      </div>
    )
  }
}

export default ErrorBoundary
