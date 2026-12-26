
import { useState } from "react";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const suggestions = [
  "What additional interest rate is offered to senior citizens on fixed deposits?",
  "How long does a UPI refund take?",
  "What documents are required for KYC?",
  "What are the eligibility criteria for a personal loan?"
];

function getCitedSources(answer, sources) {
  const citedIds = [
    ...answer.matchAll(/\bSource\s+(\d+)\b/g)
  ].map((match) => Number(match[1]));

  return sources.filter((source) =>
    citedIds.includes(Number(source.source_id))
  );
}

function App() {
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const sendMessage = async (text) => {
    const userQuestion = text.trim();

    if (!userQuestion || loading) return;

    // Add the user's question
    setMessages((previous) => [
      ...previous,
      { role: "user", content: userQuestion }
    ]);

    setQuestion("");
    setError("");
    setLoading(true);

    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          question: userQuestion
        })
      });

      // Read the backend response
      const data = await response.json();

      // Display the actual backend error
      if (!response.ok) {
        throw new Error(
          data.detail || `Request failed with status ${response.status}`
        );
      }

      // Add the assistant's answer and cited sources
      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          content: data.answer,
          sources: getCitedSources(
            data.answer,
            data.sources || []
          )
        }
      ]);

    } catch (err) {
      console.error("Chat API error:", err);

      setError(
        err.message === "Failed to fetch"
          ? "I couldn't connect to the FinBase server. Please check that the backend is running and try again."
          : err.message || "Something went wrong. Please try again."
      );

    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = (event) => {
    event.preventDefault();
    sendMessage(question);
  };

  const handleKeyDown = (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      handleSubmit(event);
    }
  };

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">F</div>
          <div>
            <h1>FinBase</h1>
            <span>Customer Support Assistant</span>
          </div>
        </div>

        <div className="status">
          <span className="status-dot"></span>
          AI Assistant
        </div>
      </header>

      <main className="chat-container">
        <section className="welcome">
          <div className="welcome-icon">✦</div>
          <p className="eyebrow">WELCOME TO FINBASE SUPPORT</p>
          <h2>How can I help you today?</h2>
          <p className="welcome-description">
            Ask me about FinBase banking products, payments,
            fixed deposits, loans, credit cards and more.
            My answers are based on FinBase's official documents.
          </p>
        </section>

        <section className="suggestions">
          <p className="section-label">SUGGESTED QUESTIONS</p>

          <div className="suggestion-grid">
            {suggestions.map((item, index) => (
              <button
                className="suggestion-card"
                key={index}
                onClick={() => sendMessage(item)}
                disabled={loading}
              >
                <span>{item}</span>
                <span className="suggestion-arrow">↗</span>
              </button>
            ))}
          </div>
        </section>

        <section className="messages">
          {messages.map((message, index) => (
            <div
              className={`message-row ${message.role}`}
              key={index}
            >
              {message.role === "assistant" && (
                <div className="avatar assistant-avatar">F</div>
              )}

              <div className="message-content">
                <div className="message-label">
                  {message.role === "user" ? "You" : "FinBase Assistant"}
                </div>

                <div className="message-bubble">
                  {message.content
                    .replace(/\\\*/g, "*")
                    .split(/(\*\*.*?\*\*)/g)
                    .map((part, i) =>
                      part.startsWith("**") && part.endsWith("**") ? (
                        <strong key={i}>{part.slice(2, -2)}</strong>
                      ) : (
                        part
                      )
                    )}
                </div>

                {message.role === "assistant" &&
                  message.sources?.length > 0 && (
                    <div className="sources">
                      <p className="source-heading">
                        <span>▤</span> Sources from FinBase documents
                      </p>

                      {message.sources.map((source) => (
                        <a
                          className="source-item"
                          key={`${source.source_id}-${source.document}-${source.page}`}
                          href={`${API_URL}/documents/${encodeURIComponent(source.document)}#page=${source.page}`}
                          target="_blank"
                          rel="noopener noreferrer"
                        >
                          <span className="source-file">PDF</span>
                          <span>{source.document}</span>
                          <span className="source-page">
                            Page {source.page}
                          </span>
                          <span>↗</span>
                        </a>
                      ))}
                    </div>
                  )}
              </div>
            </div>
          ))}

          {loading && (
            <div className="message-row assistant">
              <div className="avatar assistant-avatar">F</div>
              <div className="message-content">
                <div className="message-label">FinBase Assistant</div>
                <div className="message-bubble typing">
                  <span></span>
                  <span></span>
                  <span></span>
                  <small>Finding information in FinBase documents...</small>
                </div>
              </div>
            </div>
          )}

          {error && <div className="error-message">{error}</div>}
        </section>
      </main>

      <footer className="composer-area">
        <form className="composer" onSubmit={handleSubmit}>
          <textarea
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask anything about FinBase..."
            rows="1"
            disabled={loading}
          />

          <button
            className="send-button"
            type="submit"
            disabled={!question.trim() || loading}
            aria-label="Send message"
          >
            ➤
          </button>
        </form>

        <p className="disclaimer">
          FinBase AI Assistant · Answers are grounded in available
          FinBase documents. Always verify important financial decisions.
        </p>
      </footer>
    </div>
  );
}

export default App;
