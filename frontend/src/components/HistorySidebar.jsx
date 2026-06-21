/**
 * HistorySidebar Component — Displays past Q&A interactions.
 *
 * In a RAG system, history serves two purposes:
 *   1. UX convenience — users can review previous answers without re-asking.
 *   2. Audit trail — especially important in enterprise deployments where
 *      you need to track what questions were asked and what answers were
 *      generated from which document sources.
 *
 * This sidebar fetches from GET /history (backed by SQLite) and renders
 * each past interaction as a clickable entry.
 */

import { useEffect } from 'react';

const API_BASE = 'http://localhost:8000';

export default function HistorySidebar({ history, setHistory, onSelectEntry }) {
  /**
   * Fetch Q&A history from the backend on mount and after each new question.
   * The backend returns entries ordered by timestamp descending (newest first).
   */
  useEffect(() => {
    fetchHistory();
  }, []);

  const fetchHistory = async () => {
    try {
      const response = await fetch(`${API_BASE}/history`);
      if (response.ok) {
        const data = await response.json();
        setHistory(data);
      }
    } catch (err) {
      console.error('Failed to fetch history:', err);
    }
  };

  /**
   * Format a timestamp into a human-readable relative time.
   * E.g., "2 minutes ago", "Yesterday", etc.
   */
  const formatTime = (timestamp) => {
    const date = new Date(timestamp);
    const now = new Date();
    const diffMs = now - date;
    const diffMins = Math.floor(diffMs / 60000);
    const diffHours = Math.floor(diffMs / 3600000);
    const diffDays = Math.floor(diffMs / 86400000);

    if (diffMins < 1) return 'Just now';
    if (diffMins < 60) return `${diffMins}m ago`;
    if (diffHours < 24) return `${diffHours}h ago`;
    if (diffDays < 7) return `${diffDays}d ago`;
    return date.toLocaleDateString();
  };

  /**
   * When the user clicks a history entry, we load that Q&A pair
   * into the main chat window so they can see the full answer
   * and source chunks.
   */
  const handleSelect = (entry) => {
    if (onSelectEntry) {
      onSelectEntry(entry);
    }
  };

  return (
    <aside className="sidebar" id="history-sidebar">
      {/* ─── Logo & Branding ─── */}
      <div className="sidebar-header">
        <div className="sidebar-logo">
          <div className="sidebar-logo-icon">📚</div>
          <div>
            <h1>DocQ&A</h1>
            <p>RAG-Powered Assistant</p>
          </div>
        </div>
      </div>

      {/* ─── History List ─── */}
      <div className="sidebar-content">
        <h3 className="history-title">Query History</h3>

        {history.length === 0 ? (
          <div className="history-empty">
            <div className="history-empty-icon">💬</div>
            <p>No questions yet.<br />Upload a PDF and start asking!</p>
          </div>
        ) : (
          history.map((entry) => (
            <div
              key={entry.id}
              className="history-item"
              onClick={() => handleSelect(entry)}
              role="button"
              tabIndex={0}
              aria-label={`View question: ${entry.question}`}
            >
              <div className="history-item-question">{entry.question}</div>
              <div className="history-item-time">
                {formatTime(entry.timestamp)}
              </div>
            </div>
          ))
        )}
      </div>
    </aside>
  );
}
