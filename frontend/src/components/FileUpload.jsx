/**
 * FileUpload Component — Drag-and-drop PDF upload zone.
 *
 * This is the entry point of the RAG pipeline from the user's perspective.
 * When a PDF is uploaded, the backend will:
 *   1. Extract text from the PDF
 *   2. Chunk it into 300-word overlapping segments
 *   3. Generate embeddings for each chunk
 *   4. Index them in FAISS for retrieval
 */

import { useState, useRef } from 'react';

const API_BASE = 'http://localhost:8000';

export default function FileUpload({ onUploadSuccess }) {
  const [dragOver, setDragOver] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [status, setStatus] = useState(null); // { type: 'success' | 'error', message: string }
  const fileInputRef = useRef(null);

  /**
   * Handle the actual file upload via FormData + fetch.
   * We send the raw PDF to the backend's /upload endpoint.
   */
  const handleUpload = async (file) => {
    if (!file) return;

    // Validate client-side that it's a PDF before sending.
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setStatus({ type: 'error', message: 'Please upload a PDF file.' });
      return;
    }

    setUploading(true);
    setProgress(0);
    setStatus({ type: 'loading', message: `Processing ${file.name}…` });

    // Simulate progress (real progress requires XMLHttpRequest or ReadableStream).
    const progressInterval = setInterval(() => {
      setProgress((prev) => Math.min(prev + Math.random() * 15, 90));
    }, 300);

    try {
      const formData = new FormData();
      formData.append('file', file);

      const response = await fetch(`${API_BASE}/upload`, {
        method: 'POST',
        body: formData,
      });

      clearInterval(progressInterval);
      setProgress(100);

      if (!response.ok) {
        const err = await response.json();
        throw new Error(err.detail || 'Upload failed');
      }

      const data = await response.json();
      setStatus({
        type: 'success',
        message: `✓ ${data.message}`,
      });

      // Notify parent that documents are now available for querying.
      if (onUploadSuccess) onUploadSuccess(data);
    } catch (err) {
      clearInterval(progressInterval);
      setProgress(0);
      setStatus({
        type: 'error',
        message: `✗ ${err.message}`,
      });
    } finally {
      setUploading(false);
    }
  };

  // --- Drag-and-drop handlers ---
  const handleDragOver = (e) => {
    e.preventDefault();
    setDragOver(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    setDragOver(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files[0];
    handleUpload(file);
  };

  const handleClick = () => {
    fileInputRef.current?.click();
  };

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    handleUpload(file);
    // Reset input so the same file can be re-uploaded if needed.
    e.target.value = '';
  };

  return (
    <div className="upload-section">
      <div
        id="upload-zone"
        className={`upload-zone ${dragOver ? 'drag-over' : ''}`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={handleClick}
        role="button"
        tabIndex={0}
        aria-label="Upload PDF document"
      >
        <div className="upload-icon">📄</div>
        <p className="upload-text">
          Drop your PDF here or <strong>click to browse</strong>
        </p>
        <p className="upload-hint">Supports PDF files • Max recommended: 50MB</p>

        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,application/pdf"
          onChange={handleFileChange}
          style={{ display: 'none' }}
          aria-hidden="true"
        />

        {/* Upload progress bar */}
        {uploading && (
          <div className="upload-progress">
            <div className="progress-bar-track">
              <div
                className="progress-bar-fill"
                style={{ width: `${progress}%` }}
              />
            </div>
          </div>
        )}
      </div>

      {/* Status feedback */}
      {status && (
        <div className={`upload-status ${status.type}`}>
          {status.type === 'loading' && (
            <div className="thinking-dots">
              <span /><span /><span />
            </div>
          )}
          <span>{status.message}</span>
        </div>
      )}
    </div>
  );
}
