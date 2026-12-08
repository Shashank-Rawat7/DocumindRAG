import { useEffect, useRef, useState } from 'react'
import {
  deleteDocument,
  downloadDocument,
  getDocument,
  listDocuments,
  updateDocument,
  uploadDocument,
} from './api'
import { isAbortError } from './apiErrors'
import { describeReadiness, isIndexReady } from './documentReadiness'
import { downloadFile } from './downloadFile'
import { actionLabelFor, OUTCOME_MESSAGES, QUEUED_RECOVERY_NOTE } from './indexingRequest'
import { useIndexingRequests } from './useIndexingRequests'
import { useSearchableRefresh } from './useSearchableRefresh'

// These mirror the backend (settings.allowed_extensions and max_upload_mb) so obvious mistakes are
// caught before uploading. The backend still validates everything and has the final say.
const ALLOWED_UPLOAD_EXTENSIONS = ['.pdf', '.txt', '.md', '.docx']
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024

const BLANK_FILENAME_MESSAGE = 'Filename cannot be empty.'
const MISSING_DOCUMENT_NOTE = 'This document no longer exists and was removed from the list.'
const EMPTY_LIST_MESSAGE = 'You have no documents yet.'

function validateUploadFile(file) {
  if (!file) {
    return 'Please choose a file.'
  }

  // Like the backend, a name with no dot after its first character has no extension.
  const dotIndex = file.name.lastIndexOf('.')
  const extension = dotIndex > 0 ? file.name.slice(dotIndex).toLowerCase() : ''

  if (!ALLOWED_UPLOAD_EXTENSIONS.includes(extension)) {
    return 'Unsupported file type. Allowed: PDF, TXT, MD, DOCX.'
  }

  if (file.size > MAX_UPLOAD_BYTES) {
    return 'File is too large (maximum 10 MB).'
  }

  if (file.size === 0) {
    return 'The selected file is empty. Please choose a file with content.'
  }

  return null
}

// Extraction statuses the backend can store (documents.processing_status). A missing (null) status
// belongs to a metadata-only document that is never processed, so it shows nothing and never polls.
const STATUS_LABELS = {
  pending: 'Pending',
  processing: 'Processing',
  completed: 'Completed',
  failed: 'Failed',
}
const ACTIVE_STATUSES = ['pending', 'processing']

const POLL_INTERVAL_MS = 3000
const POLL_MAX_DURATION_MS = 5 * 60 * 1000
const POLL_MAX_CONSECUTIVE_FAILURES = 3

const POLL_CAP_NOTE = 'Status updates paused after five minutes. Refresh the page to check again.'
const POLL_FAILURE_NOTE = 'Some document statuses could not be updated. Refresh the page to check again.'

function isActiveStatus(status) {
  return ACTIVE_STATUSES.includes(status)
}

// The list is read page by page, in the server's order (ascending id), until a page comes back
// short. 100 is the largest page the backend accepts. The page cap bounds the work: because the
// order is oldest first, a longer library shows its OLDEST documents only.
const DOCUMENT_PAGE_SIZE = 100
const MAX_DOCUMENT_PAGES = 10

const LIST_CAP_NOTE =
  'This page loads at most 1,000 documents, starting with the oldest. Additional documents may ' +
  'exist but not be listed, and a newly uploaded document may disappear from this list after a ' +
  'refresh.'

// One row for each id, in ascending id order. Where both lists hold an id, `preferred` wins.
function mergeById(preferred, others) {
  const rows = new Map()

  for (const document of [...others, ...preferred]) {
    rows.set(document.id, document)
  }

  return [...rows.values()].sort((a, b) => a.id - b.id)
}

// The loaded pages together with the rows already on the page, which can only be uploads that
// finished while the pages were being read. The loaded row replaces a local one that is still being
// extracted (it was read no earlier). A local row whose extraction has finished is kept: polling
// has moved it on, and the page holding that id may have been read before that.
function mergeLoaded(loaded, local) {
  const finished = local.filter((document) => !isActiveStatus(document.processing_status))

  return mergeById(finished, mergeById(loaded, local))
}

// Reads the pages one after another. `isCurrent` turns false when the page is left or a newer load
// replaces this one: then no further page is requested and the answer is null. A failed page
// throws, so the pages read before it are dropped: a partial list is never returned.
async function loadAllDocuments(isCurrent) {
  const loaded = []

  for (let page = 0; page < MAX_DOCUMENT_PAGES; page += 1) {
    const received = await listDocuments({
      skip: page * DOCUMENT_PAGE_SIZE,
      limit: DOCUMENT_PAGE_SIZE,
    })

    if (!isCurrent()) {
      return null
    }

    loaded.push(...received)

    if (received.length < DOCUMENT_PAGE_SIZE) {
      return { documents: loaded, capped: false }
    }
  }

  // Every allowed page was full, so there may be more documents than were read.
  return { documents: loaded, capped: true }
}

// Shows the extraction status of one document and, for a failed one, why it failed.
function ProcessingStatus({ status, error }) {
  if (status === null || status === undefined) {
    return null
  }

  // Object.hasOwn keeps inherited names such as "constructor" from being read as a status.
  const label = Object.hasOwn(STATUS_LABELS, status) ? STATUS_LABELS[status] : 'Unknown'
  const showError = status === 'failed' && typeof error === 'string' && error.trim() !== ''

  return (
    <>
      <p>Status: {label}</p>
      {showError && <p>Processing failed: {error}</p>}
    </>
  )
}

// The states that can still change by themselves: nothing here is refreshed, so the page says so.
// "Refresh" only reads the stored status again; it does not start indexing.
const CHANGING_STATES = ['queued', 'indexing', 'stalled']

// Whether a COMPLETED document has been indexed (a separate fact from its extraction status above).
// `entry` is what useIndexingStatuses holds for it: nothing yet (still being checked), or an answer
// of the phase 'done', 'failed' or 'silent'. The wording says what is stored, never that an answer
// of the chatbot will find or use the document. The backend's message is only ever a text node.
function IndexingStatus({ entry }) {
  if (entry === undefined) {
    return <p>Checking index status...</p>
  }

  if (entry.phase === 'silent') {
    // The session ended and the app is moving to the login page.
    return null
  }

  if (entry.phase === 'failed') {
    return <p>Index status could not be checked. Refresh the page to check again.</p>
  }

  const readiness = describeReadiness({ processingStatus: 'completed', indexing: entry.indexing })

  return (
    <>
      <p>Index status: {readiness.label}</p>
      {readiness.detail !== null && <p>Details: {readiness.detail}</p>}
      {CHANGING_STATES.includes(readiness.state) && (
        <p>This is the status when last checked. Refresh the page to check again.</p>
      )}
    </>
  )
}

// The action offered for a COMPLETED document, and what its last request left behind. The button
// stays mounted while a request is sent (disabled, marked busy), so focus is not lost; its
// accessible name carries the filename, so the same action on several rows can be told apart.
// Every text is fixed (indexingRequest.js): nothing from the backend is shown. A request's outcome
// is only a request: 202 never says indexing has started or finished, so the status above is what
// says where the document stands.
function IndexingRequest({ filename, entry, requestState, onRequest }) {
  const sending = requestState?.phase === 'sending'
  const readiness =
    entry?.phase === 'done'
      ? describeReadiness({ processingStatus: 'completed', indexing: entry.indexing })
      : null
  const actionLabel = readiness === null ? null : actionLabelFor(readiness.state)
  const buttonText = sending ? 'Requesting...' : actionLabel

  const doneMessage =
    requestState?.phase === 'done' && Object.hasOwn(OUTCOME_MESSAGES, requestState.outcome)
      ? OUTCOME_MESSAGES[requestState.outcome]
      : null
  const failureMessage = requestState?.phase === 'failed' ? requestState.message : null

  return (
    <>
      {buttonText !== null && (
        <button
          type="button"
          onClick={onRequest}
          disabled={sending}
          aria-busy={sending}
          aria-label={`${buttonText} (${filename})`}
        >
          {buttonText}
        </button>
      )}
      {readiness?.state === 'queued' && !sending && <p>{QUEUED_RECOVERY_NOTE}</p>}
      <div role="status">{doneMessage}</div>
      {failureMessage !== null && <p role="alert">{failureMessage}</p>}
    </>
  )
}

function Documents() {
  const [documents, setDocuments] = useState([])

  // One read-only request for each completed document (useIndexingStatuses.js), plus the POST that
  // a click on "Index now" and its relatives sends (useIndexingRequests.js).
  const { statuses: indexingStatuses, requestStates, requestIndexing } = useIndexingRequests(documents)

  // Keeps each row's `searchable` fresh: when indexing reaches a terminal outcome and the row
  // disagrees with it, that one document is read again (useSearchableRefresh.js).
  useSearchableRefresh(documents, indexingStatuses, setDocuments)

  const [loading, setLoading] = useState(true)
  const [updating, setUpdating] = useState(false)
  // The id of the document being deleted, or null. Only one deletion runs at a time.
  const [deletingId, setDeletingId] = useState(null)
  // The id of the document being downloaded, or null. Only one download runs at a time. Its failure
  // is kept apart from actionError, so a download never replaces the message of a save or delete.
  const [downloadingId, setDownloadingId] = useState(null)
  const [downloadError, setDownloadError] = useState('')

  // Two separate failures. listError means there is no list to show (the page offers Reload);
  // actionError is a failed edit or delete, shown while the list stays where it is.
  const [listError, setListError] = useState('')
  const [actionError, setActionError] = useState('')
  const [success, setSuccess] = useState('')
  // Says that an action found its document already gone from the server.
  const [notice, setNotice] = useState('')

  // listLoaded: a load has succeeded (not merely stopped loading). listCapped: the page cap was
  // reached. loadAttempt: raised by Reload to run the load again.
  const [listLoaded, setListLoaded] = useState(false)
  const [listCapped, setListCapped] = useState(false)
  const [loadAttempt, setLoadAttempt] = useState(0)

  const [editingDocument, setEditingDocument] = useState(null)
  const [editFilename, setEditFilename] = useState('')
  const [editDescription, setEditDescription] = useState('')

  const [uploading, setUploading] = useState(false)
  const [file, setFile] = useState(null)
  const [uploadDescription, setUploadDescription] = useState('')
  const [uploadError, setUploadError] = useState('')
  const [fileInputKey, setFileInputKey] = useState(0)

  // Ids polling has given up on (three failures, a 404, or the time cap). They stay as they are
  // until the page is refreshed, so the polling effect does not start over for them.
  const [stoppedPollingIds, setStoppedPollingIds] = useState([])
  const [statusNote, setStatusNote] = useState('')

  // Not state: nothing renders from these. pollStartRef is when the current polling run began (it
  // survives the effect restarting, so a status change does not restart the five minutes),
  // failureCountsRef maps document id to consecutive failures, inFlightRef holds ids with a
  // request still running so the same document is never requested twice at once.
  const pollStartRef = useRef(null)
  const failureCountsRef = useRef(new Map())
  const inFlightRef = useRef(new Set())
  // The number of the newest action (upload, save or delete). Only that action may write a message.
  const latestActionRef = useRef(0)
  // Set from the click until the download has ended, so a second click before the page has rendered
  // again cannot start a second request.
  const downloadInFlightRef = useRef(false)

  // Documents that still need polling: extraction not finished and not given up on. The key is a
  // string so the effect below restarts only when this set changes, not on every render.
  const activePollingKey = documents
    .filter(
      (document) =>
        isActiveStatus(document.processing_status) &&
        !stoppedPollingIds.includes(document.id)
    )
    .map((document) => document.id)
    .join(',')

  useEffect(() => {
    // This run's own flag: the cleanup turns it off when the page is left, when Reload starts a
    // newer load, or when React replays the effect. An obsolete run changes nothing.
    let current = true

    const fetchDocuments = async () => {
      try {
        const result = await loadAllDocuments(() => current)

        if (result === null) {
          return
        }

        setDocuments((previousDocuments) => mergeLoaded(result.documents, previousDocuments))
        setListCapped(result.capped)
        setListLoaded(true)
      } catch (err) {
        // Cancelled on purpose or refused with a 401 (the session has ended and the app is moving
        // to the login page): not a failure to show.
        if (!current || isAbortError(err) || err.status === 401) {
          return
        }

        setListError(err.message)
      } finally {
        if (current) {
          setLoading(false)
        }
      }
    }

    fetchDocuments()

    return () => {
      current = false
    }
  }, [loadAttempt])

  useEffect(() => {
    if (activePollingKey === '') {
      // Nothing to poll: the next document that becomes active starts a fresh five minutes.
      pollStartRef.current = null
      return undefined
    }

    if (pollStartRef.current === null) {
      pollStartRef.current = Date.now()
    }

    const ids = activePollingKey.split(',').map(Number)
    let cancelled = false
    let timerId = null

    const stopPolling = (idsToStop) => {
      setStoppedPollingIds((previousIds) => [...new Set([...previousIds, ...idsToStop])])
    }

    const poll = async () => {
      if (Date.now() - pollStartRef.current >= POLL_MAX_DURATION_MS) {
        stopPolling(ids)
        setStatusNote(POLL_CAP_NOTE)
        return
      }

      const stoppedNow = new Set()

      // One document at a time, so at most one polling request is ever in flight per tick.
      for (const id of ids) {
        if (cancelled) {
          return
        }

        if (inFlightRef.current.has(id)) {
          continue
        }

        inFlightRef.current.add(id)

        try {
          const data = await getDocument(id)

          if (cancelled) {
            return
          }

          failureCountsRef.current.delete(id)

          // Only the status fields are copied into the existing row. Replacing the whole row
          // could overwrite an edit saved while this request was running.
          setDocuments((previousDocuments) =>
            previousDocuments.map((document) =>
              document.id === id
                ? {
                    ...document,
                    processing_status: data.processing_status,
                    processing_error: data.processing_error,
                  }
                : document
            )
          )
        } catch (err) {
          if (cancelled) {
            return
          }

          // Cancelled on purpose (the session ended): not a failure, so it is not counted towards
          // giving up. This document is skipped for this tick.
          if (isAbortError(err)) {
            continue
          }

          if (err.status === 401) {
            // The session has ended and the app is already moving to the login page.
            return
          }

          if (err.status === 404) {
            // The document is gone on the server; keep it displayed but stop asking about it.
            failureCountsRef.current.delete(id)
            stoppedNow.add(id)
          } else {
            const failures = (failureCountsRef.current.get(id) ?? 0) + 1
            failureCountsRef.current.set(id, failures)

            if (failures >= POLL_MAX_CONSECUTIVE_FAILURES) {
              failureCountsRef.current.delete(id)
              stoppedNow.add(id)
              setStatusNote(POLL_FAILURE_NOTE)
            }
          }
        } finally {
          inFlightRef.current.delete(id)
        }
      }

      if (stoppedNow.size > 0) {
        stopPolling([...stoppedNow])
      }

      // The next tick is scheduled only after this one has finished, and only if some
      // document is still being polled (stopping others restarts this effect anyway).
      if (!cancelled && stoppedNow.size < ids.length) {
        timerId = setTimeout(poll, POLL_INTERVAL_MS)
      }
    }

    timerId = setTimeout(poll, POLL_INTERVAL_MS)

    return () => {
      cancelled = true
      clearTimeout(timerId)
    }
  }, [activePollingKey])

  // Starts the list again from the first page, with nothing left over from the failed attempt.
  const handleReload = () => {
    failureCountsRef.current.clear()
    setStoppedPollingIds([])
    setStatusNote('')
    setDocuments([])
    setListLoaded(false)
    setListCapped(false)
    setListError('')
    setLoading(true)
    setLoadAttempt((previousAttempt) => previousAttempt + 1)
  }

  // Called when a new upload, save or delete starts, so that no message of an earlier action is
  // read as the answer to this one. listError and statusNote describe the list, not an action.
  // Returns isLatest(), which turns false when a newer action starts: an older answer may still
  // change rows, its editor and the form, but must not write a message.
  const startAction = () => {
    latestActionRef.current += 1
    const action = latestActionRef.current

    setSuccess('')
    setNotice('')
    setActionError('')
    setUploadError('')
    setDownloadError('')

    return () => latestActionRef.current === action
  }

  // An edit or delete answered 404: the row is stale, so it goes, with any editor open on it.
  const removeMissingDocument = (documentId, isLatest) => {
    setDocuments((previousDocuments) =>
      previousDocuments.filter((document) => document.id !== documentId)
    )
    setEditingDocument((current) => (current?.id === documentId ? null : current))

    if (isLatest()) {
      setNotice(MISSING_DOCUMENT_NOTE)
    }
  }

  const handleUploadDocument = async (event) => {
    event.preventDefault()

    const isLatest = startAction()

    const validationError = validateUploadFile(file)

    if (validationError) {
      setUploadError(validationError)
      return
    }

    setUploading(true)

    try {
      const data = await uploadDocument(file, uploadDescription)

      // The list may already hold this document (a page read after it was stored): that row
      // stays, so the document is never shown twice.
      setDocuments((previousDocuments) => mergeById(previousDocuments, [data]))

      setFile(null)
      setUploadDescription('')
      setFileInputKey((previousKey) => previousKey + 1)

      if (isLatest()) {
        setSuccess('Document uploaded successfully!')
      }
    } catch (err) {
      // Cancelled on purpose (the session ended): not a failure to show.
      if (isAbortError(err)) {
        return
      }

      if (isLatest()) {
        setUploadError(err.message)
      }
    } finally {
      setUploading(false)
    }
  }

  const handleEdit = (document) => {
    // A new object for every opening: a save closes only the editor it was sent from, even when
    // the same document has been opened again since.
    setEditingDocument({ id: document.id })
    setEditFilename(document.filename)
    setEditDescription(document.description || '')
   }

  const handleUpdateDocument = async (event) => {
        event.preventDefault()

        const isLatest = startAction()

        // The backend strips spaces and refuses an empty name, so it is refused here first.
        if (editFilename.trim() === '') {
            setActionError(BLANK_FILENAME_MESSAGE)
            return
        }

        // The editor this save belongs to; another one may be open by the time it is answered.
        const editor = editingDocument

        setUpdating(true)
        try {
            const data = await updateDocument(
                editor.id,
                editFilename,
                editDescription
            )

            setDocuments((previousDocuments) =>
                previousDocuments.map((document) =>
                document.id === data.id ? data : document
                )
            )

            setEditingDocument((current) => (current === editor ? null : current))

            if (isLatest()) {
                setSuccess('Document updated successfully!')
            }
        } catch (err) {
            // Cancelled on purpose (the session ended): not a failure to show.
            if (isAbortError(err)) {
                return
            }

            if (err.status === 404) {
                removeMissingDocument(editor.id, isLatest)
                return
            }

            if (isLatest()) {
                setActionError(err.message)
            }
        } finally {
            setUpdating(false)
        }
  }

  const handleDeleteDocument = async ({ id: documentId, filename }) => {
  if (deletingId !== null) {
    return
  }

  const confirmed = window.confirm(
    `Are you sure you want to delete "${filename}"?`
  )

  if (!confirmed) {
    return
  }

  const isLatest = startAction()
  setDeletingId(documentId)

  try {
    await deleteDocument(documentId)

    setDocuments((previousDocuments) =>
      previousDocuments.filter(
        (document) => document.id !== documentId
      )
    )
  } catch (err) {
    // Cancelled on purpose (the session ended): not a failure to show.
    if (isAbortError(err)) {
      return
    }

    if (err.status === 404) {
      removeMissingDocument(documentId, isLatest)
      return
    }

    if (isLatest()) {
      setActionError(err.message)
    }
  } finally {
    setDeletingId(null)
  }
}

  // A download changes nothing on the server, so it does not go through startAction(): it must not
  // clear, or take over, the message of an upload, save or delete. A failure never removes the row,
  // because a 404 can also mean that only the stored file is missing.
  const handleDownloadDocument = async ({ id: documentId, filename }) => {
    if (downloadInFlightRef.current) {
      return
    }

    downloadInFlightRef.current = true
    setDownloadingId(documentId)
    setDownloadError('')

    try {
      const blob = await downloadDocument(documentId)

      downloadFile(blob, filename)
    } catch (err) {
      // Cancelled on purpose (the session ended): not a failure to show.
      if (isAbortError(err)) {
        return
      }

      setDownloadError(`Could not download "${filename}". ${err.message}`)
    } finally {
      downloadInFlightRef.current = false
      setDownloadingId(null)
    }
  }

  return (
  <div className="page">
    <h1>My Documents</h1>

    {statusNote && <p role="status">{statusNote}</p>}

    <div className="upload card">
    <h2>Upload Document</h2>

    <form onSubmit={handleUploadDocument}>
        <div className="field">
            <label htmlFor="upload-file">File</label>

            <input
            key={fileInputKey}
            id="upload-file"
            type="file"
            accept=".pdf,.txt,.md,.docx"
            disabled={uploading}
            onChange={(event) => {
                setFile(event.target.files[0] ?? null)
                setUploadError('')
            }}
            />
        </div>

        <div className="field">
            <label htmlFor="upload-description">Description</label>

            <input
            id="upload-description"
            type="text"
            maxLength={1000}
            value={uploadDescription}
            disabled={uploading}
            onChange={(event) => setUploadDescription(event.target.value)}
            />
        </div>

        <button type="submit" disabled={uploading}>
                {uploading ? 'Uploading...' : 'Upload Document'}
        </button>
    </form>
    </div>

    {uploadError && <p role="alert">{uploadError}</p>}

    {loading && <p>Loading documents...</p>}
    {success && <p role="status">{success}</p>}
    {notice && <p role="status">{notice}</p>}
    {listError && (
      <div className="stack">
        <p role="alert">{listError}</p>
        <button type="button" onClick={handleReload}>
          Reload
        </button>
      </div>
    )}
    {actionError && <p role="alert">{actionError}</p>}
    {downloadError && <p role="alert">{downloadError}</p>}

    {!loading && !listError && (
      <div className="stack">
        {listCapped && <p>{LIST_CAP_NOTE}</p>}
        {listLoaded && !listCapped && documents.length === 0 && (
          <p role="status">{EMPTY_LIST_MESSAGE}</p>
        )}

        {documents.map((document) => (
          <div key={document.id} className="document-card card">

            <h2>{document.filename}</h2>
            <p className="document-description">{document.description}</p>

            <ProcessingStatus
              status={document.processing_status}
              error={document.processing_error}
            />

            {/* The backend's readiness summary. Shown for true only: false is explained by the
                detailed index status below, and nothing here depends on it. */}
            {isIndexReady(document) && <p className="badge">Index ready</p>}

            {document.processing_status === 'completed' && (
              <IndexingStatus
                entry={
                  Object.hasOwn(indexingStatuses, document.id)
                    ? indexingStatuses[document.id]
                    : undefined
                }
              />
            )}

            {document.processing_status === 'completed' && (
              <IndexingRequest
                filename={document.filename}
                entry={
                  Object.hasOwn(indexingStatuses, document.id)
                    ? indexingStatuses[document.id]
                    : undefined
                }
                requestState={
                  Object.hasOwn(requestStates, document.id) ? requestStates[document.id] : undefined
                }
                onRequest={() => requestIndexing(document.id)}
              />
            )}

            <div className="actions document-actions">
            <button onClick={() => handleEdit(document)}>
                Edit
            </button>

            <button
                type="button"
                aria-label={`${downloadingId === document.id ? 'Downloading' : 'Download'} ${document.filename}`}
                onClick={() => handleDownloadDocument(document)}
                disabled={downloadingId !== null || deletingId === document.id}
                >
                {downloadingId === document.id ? 'Downloading...' : 'Download'}
            </button>

            <button
                className="button-danger"
                onClick={() => handleDeleteDocument(document)}
                disabled={deletingId !== null}
                >
                {deletingId === document.id ? 'Deleting...' : 'Delete'}
            </button>
            </div>

            {editingDocument?.id === document.id && (
                <div className="edit-document">
                    <h3>Edit Document</h3>

                    <form onSubmit={handleUpdateDocument}>
                    <div className="field">
                        <label htmlFor="edit-filename">Filename</label>

                        <input
                        id="edit-filename"
                        type="text"
                        value={editFilename}
                        onChange={(event) => setEditFilename(event.target.value)}
                        />
                    </div>

                    <div className="field">
                        <label htmlFor="edit-description">Description</label>

                        <input
                        id="edit-description"
                        type="text"
                        value={editDescription}
                        onChange={(event) => setEditDescription(event.target.value)}
                        />
                    </div>

                    {/* No save of a document being deleted: it would be the newest action and
                        could report success for a document that is going away. */}
                    <div className="actions">
                    <button type="submit" disabled={updating || deletingId === document.id}>
                        {updating ? 'Saving...' : 'Save'}
                    </button>

                    <button
                        type="button"
                        onClick={() => setEditingDocument(null)}
                    >
                        Cancel
                    </button>
                    </div>
                    </form>
                </div>
                )}

          </div>
        ))}
      </div>
    )}
  </div>
)
}

export default Documents