/**
 * App.jsx — Root component of the RAG Document Q&A frontend.
 *
 * Layout
 * ------
 *   ┌─────────────┬──────────────────────────────────┐
 *   │  History     │   Header (status badge)          │
 *   │  Sidebar     ├──────────────────────────────────┤
 *   │              │   File Upload Zone               │
 *   │  (past Q&A)  ├──────────────────────────────────┤
 *   │              │   Chat Messages                  │
 *   │              │   (user bubbles + AI bubbles     │
 *   │              │    with collapsible source cards) │
 *   │              ├──────────────────────────────────┤
 *   │              │   Question Input                 │
 *   └─────────────┴──────────────────────────────────┘
 *
 * State flows:
 *   1. Upload PDF → backend indexes chunks → `isReady` becomes true.
 *   2. Ask question → chat shows user message → backend returns answer
 *      with sources → chat shows AI message with source cards.
 *   3. History sidebar refreshes after each successful Q&A.
 */

import { useState, useCallback } from 'react';
import FileUpload from './components/FileUpload';
import ChatWindow from './components/ChatWindow';
import HistorySidebar from './components/HistorySidebar';
import './index.css';

const API_BASE = 'http://localhost:8000';

export default function App() {
  // Chat messages: array of { role: 'user'|'assistant', content, sources? }
  const [messages, setMessages] = useState([]);

  // History entries fetched from GET /history
  const [history, setHistory] = useState([]);

  // True once at least one PDF has been successfully uploaded and indexed.
  const [isReady, setIsReady] = useState(false);

  // Track how many chunks are indexed (for the status badge).
  const [indexedCount, setIndexedCount] = useState(0);

  /**
   * Called after a successful PDF upload.
   * Updates the status badge and enables the question input.
   */
  const handleUploadSuccess = useCallback((data) => {
    setIsReady(true);
    setIndexedCount(data.total_indexed);
  }, []);

  /**
   * Called when the user clicks a history entry in the sidebar.
   * Loads the past Q&A pair into the chat window so the user
   * can see the full answer and source chunks again.
   */
  const handleSelectHistory = useCallback((entry) => {
    setMessages([
      { role: 'user', content: entry.question },
      {
        role: 'assistant',
        content: entry.answer,
        sources: entry.sources,
      },
    ]);
  }, []);

  /**
   * Wrapper around setMessages that also refreshes the history sidebar
   * after a new message pair is added (i.e., after a successful /ask).
   */
  const handleSetMessages = useCallback((updater) => {
    setMessages((prev) => {
      const next = typeof updater === 'function' ? updater(prev) : updater;

      // If the latest message is from the assistant (i.e., we just got
      // an answer), refresh the history sidebar.
      if (next.length > 0 && next[next.length - 1].role === 'assistant') {
        refreshHistory();
      }

      return next;
    });
  }, []);

  const refreshHistory = async () => {
    try {
      const response = await fetch(`${API_BASE}/history`);
      if (response.ok) {
        const data = await response.json();
        setHistory(data);
      }
    } catch (err) {
      console.error('Failed to refresh history:', err);
    }
  };

  return (
    <div className="app-layout">
      {/* ─── Left: History Sidebar ─── */}
      <HistorySidebar
        history={history}
        setHistory={setHistory}
        onSelectEntry={handleSelectHistory}
      />

      {/* ─── Right: Main Content ─── */}
      <main className="main-content">
        {/* Header with index status */}
        <div className="main-header">
          <h2>Document Q&A</h2>
          <div className={`status-badge ${isReady ? '' : 'inactive'}`}>
            <span className="status-dot" />
            {isReady
              ? `${indexedCount} chunks indexed`
              : 'No documents loaded'}
          </div>
        </div>

        {/* File Upload Zone */}
        <FileUpload onUploadSuccess={handleUploadSuccess} />

        {/* Chat Window + Input */}
        <ChatWindow
          messages={messages}
          setMessages={handleSetMessages}
          isReady={isReady}
        />
      </main>
    </div>
  );
}
