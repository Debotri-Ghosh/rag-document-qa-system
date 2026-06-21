/**
 * ChatWindow Component — Interactive Q&A chat interface.
 *
 * This is where the core RAG interaction happens:
 *   1. User types a question in the input field.
 *   2. The question is sent to POST /ask.
 *   3. The backend embeds the question, retrieves relevant chunks from FAISS,
 *      sends them + the question to the LLM, and returns an answer.
 *   4. The answer appears as a message bubble, with source chunks displayed
 *      as collapsible cards below — showing exactly which document segments
 *      informed the answer (RAG traceability).
 */

import { useState, useRef, useEffect } from 'react';

const API_BASE = 'http://localhost:8000';

export default function ChatWindow({ messages, setMessages, isReady }) {
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const chatEndRef = useRef(null);

  // Auto-scroll to the latest message whenever messages change.
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  /**
   * Send the user's question to the RAG backend.
   * The response includes:
   *   - answer: The LLM-generated response grounded in retrieved context.
   *   - sources: The top-3 chunks that were retrieved from the FAISS index.
   */
  const handleSend = async () => {
    const question = input.trim();
    if (!question || isLoading) return;

    // Add user message immediately for responsive UX.
    const userMessage = { role: 'user', content: question };
    setMessages((prev) => [...prev, userMessage]);
    setInput('');
    setIsLoading(true);

    try {
      const response = await fetch(`${API_BASE}/ask`, {
        method: 'POST',
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: question })
      });

      if (!response.ok) {
        const err = await response.json();
        throw new Error(err.detail || 'Request failed');
      }

      const data = await response.json();

      // Add the AI's response along with source chunks.
      const assistantMessage = {
        role: 'assistant',
        content: data.answer,
        sources: data.sources,
      };
      setMessages((prev) => [...prev, assistantMessage]);
    } catch (err) {
      // Show error as an assistant message so the user sees feedback.
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: `Sorry, I encountered an error: ${err.message}`,
          sources: [],
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    // Send on Enter (without Shift for multiline).
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <>
      {/* ─── Chat Messages ─── */}
      <div className="chat-area" id="chat-area">
        {messages.length === 0 ? (
          <div className="chat-welcome">
            <div className="chat-welcome-icon">🧠</div>
            <h2>Ask Your Documents</h2>
            <p>
              Upload a PDF above, then ask questions about its content.
              Answers are generated from your document using RAG —
              Retrieval-Augmented Generation.
            </p>
          </div>
        ) : (
          messages.map((msg, idx) => (
            <MessageBubble key={idx} message={msg} />
          ))
        )}

        {/* Thinking indicator while waiting for LLM response */}
        {isLoading && (
          <div className="message assistant">
            <div className="message-avatar">🤖</div>
            <div className="message-content">
              <div className="message-bubble">
                <div className="thinking-dots">
                  <span /><span /><span />
                </div>
              </div>
            </div>
          </div>
        )}

        <div ref={chatEndRef} />
      </div>

      {/* ─── Input Area ─── */}
      <div className="input-area">
        <div className="input-wrapper">
          <textarea
            id="question-input"
            className="input-field"
            placeholder={
              isReady
                ? 'Ask a question about your document…'
                : 'Upload a PDF first to start asking questions…'
            }
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={!isReady || isLoading}
            rows={1}
            aria-label="Question input"
          />
          <button
            id="send-button"
            className="send-button"
            onClick={handleSend}
            disabled={!isReady || isLoading || !input.trim()}
            aria-label="Send question"
          >
            ➤
          </button>
        </div>
      </div>
    </>
  );
}


/**
 * MessageBubble — Renders a single chat message (user or assistant).
 *
 * For assistant messages, includes collapsible source cards that show
 * the retrieved chunks — this is the "evidence" in RAG, letting users
 * verify that the answer is grounded in actual document content.
 */
function MessageBubble({ message }) {
  const [showSources, setShowSources] = useState(false);
  const isUser = message.role === 'user';
  const hasSources = message.sources && message.sources.length > 0;

  return (
    <div className={`message ${message.role}`}>
      <div className="message-avatar">
        {isUser ? '👤' : '🤖'}
      </div>
      <div className="message-content">
        <div className="message-bubble">{message.content}</div>

        {/* Source chunks — only shown for assistant messages with sources */}
        {!isUser && hasSources && (
          <div className="sources-container">
            <button
              className="sources-toggle"
              onClick={() => setShowSources(!showSources)}
              aria-expanded={showSources}
              aria-label="Toggle source chunks"
            >
              <span className={`sources-toggle-arrow ${showSources ? 'open' : ''}`}>
                ▶
              </span>
              <span>{message.sources.length} Source Chunks</span>
            </button>

            {showSources && (
              <div className="sources-list">
                {message.sources.map((source, idx) => (
                  <div key={idx} className="source-card">
                    <div className="source-card-header">
                      <span className="source-card-label">
                        Chunk {source.chunk_id + 1}
                      </span>
                      <span className="source-card-page">
                        Page {source.page}
                      </span>
                    </div>
                    <p className="source-card-text">{source.text}</p>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
