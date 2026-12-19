"use client";

import { useState } from "react";
import { Send, Sparkles } from "lucide-react";

const CHIPS = [
  "Where should we focus Q1 retargeting budget?",
  "How do we reduce drop-off from high-return shoppers?",
  "Explain the 0.414 vs 0.50 threshold trade-off for marketing spend",
];

export default function AiStrategist() {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function ask(q: string) {
    if (!q.trim() || loading) return;
    setLoading(true);
    setError("");
    setAnswer("");
    try {
      const res = await fetch("/api/ai-insights", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q }),
      });
      const data = await res.json();
      if (!res.ok) {
        setError(data.message ?? data.error ?? "The analyst is unavailable right now.");
      } else {
        setAnswer(data.answer);
      }
    } catch {
      setError("Could not reach the AI analyst. Check your connection and try again.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
      <p className="text-sm text-slate-600">
        Ask the AI marketing analyst anything about this study. Every answer is grounded strictly in the verified numbers from the Python pipeline.
      </p>
      <div className="mt-3 flex flex-wrap gap-2">
        {CHIPS.map((c) => (
          <button
            key={c}
            onClick={() => ask(c)}
            disabled={loading}
            className="rounded-full bg-brand-50 px-3 py-1.5 text-xs font-medium text-brand-700 ring-1 ring-brand-500/30 hover:bg-brand-100 disabled:opacity-50"
          >
            {c}
          </button>
        ))}
      </div>
      <form
        className="mt-3 flex gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          ask(question);
        }}
      >
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Type your own question…"
          className="flex-1 rounded-md border border-slate-300 px-3 py-2 text-sm focus:border-brand-500 focus:outline-none"
        />
        <button
          type="submit"
          disabled={loading || !question.trim()}
          className="inline-flex items-center gap-1.5 rounded-md bg-brand-500 px-4 py-2 text-sm font-medium text-white hover:bg-brand-600 disabled:opacity-50"
        >
          <Send size={14} /> {loading ? "Thinking…" : "Ask"}
        </button>
      </form>
      {loading && (
        <div className="mt-3 flex items-center gap-2 text-sm text-slate-600">
          <Sparkles size={14} className="animate-pulse text-brand-500" /> Analyzing the verified study data…
        </div>
      )}
      {error && (
        <div className="mt-3 rounded-lg bg-amber-50 p-3 text-sm text-amber-900 ring-1 ring-amber-200">{error}</div>
      )}
      {answer && !loading && (
        <div className="mt-3 space-y-2 rounded-lg bg-slate-100 p-4 text-sm leading-relaxed text-slate-800">
          {answer.split("\n").filter((line) => line.trim()).map((line, i) => {
            const text = line.replace(/^[\s]*[-•*]\s+/, "• ").replace(/^#{1,3}\s*/, "");
            const parts = text.split(/(\*\*[^*]+\*\*)/g);
            const isBullet = text.startsWith("•");
            return (
              <p key={i} className={isBullet ? "pl-3 -indent-3" : ""}>
                {parts.map((part, j) =>
                  part.startsWith("**") && part.endsWith("**") ? (
                    <strong key={j} className="font-semibold text-slate-900">{part.slice(2, -2)}</strong>
                  ) : (
                    <span key={j}>{part}</span>
                  )
                )}
              </p>
            );
          })}
        </div>
      )}
    </div>
  );
}
