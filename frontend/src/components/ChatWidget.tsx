import { useCallback, useEffect, useRef, useState } from "react";

type Role = "user" | "assistant";

type ChatMessage = {
  id: string;
  role: Role;
  content: string;
};

const SESSION_KEY = "indian_finance_session_id";

function apiBase(): string {
  return import.meta.env.VITE_API_BASE?.replace(/\/$/, "") ?? "";
}

export function ChatWidget() {
  const [open, setOpen] = useState(false);
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sessionId, setSessionId] = useState<string>(() => {
    const existing = localStorage.getItem(SESSION_KEY);
    if (existing) return existing;
    const id = crypto.randomUUID();
    localStorage.setItem(SESSION_KEY, id);
    return id;
  });
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading, open]);

  const send = useCallback(async () => {
    const text = input.trim();
    if (!text || loading) return;
    setInput("");
    setError(null);
    const userMsg: ChatMessage = { id: crypto.randomUUID(), role: "user", content: text };
    setMessages((m) => [...m, userMsg]);
    setLoading(true);
    try {
      const res = await fetch(`${apiBase()}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, session_id: sessionId }),
      });
      if (!res.ok) {
        const body = await res.text();
        throw new Error(body || res.statusText);
      }
      const data = (await res.json()) as { response: string; metadata?: { thread_id?: string } };
      if (data.metadata?.thread_id) {
        setSessionId(data.metadata.thread_id as string);
        localStorage.setItem(SESSION_KEY, data.metadata.thread_id as string);
      }
      setMessages((m) => [
        ...m,
        { id: crypto.randomUUID(), role: "assistant", content: data.response },
      ]);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Request failed");
    } finally {
      setLoading(false);
    }
  }, [input, loading, sessionId]);

  const sendFeedback = async (vote: "up" | "down") => {
    try {
      await fetch(`${apiBase()}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, vote }),
      });
    } catch {
      /* non-blocking */
    }
  };

  return (
    <>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="fixed bottom-6 right-6 z-40 flex h-14 w-14 items-center justify-center rounded-full bg-emerald-700 text-2xl text-white shadow-lg transition hover:bg-emerald-800 focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:ring-offset-2"
        aria-label={open ? "Close chat" : "Open chat"}
      >
        {open ? "✕" : "💬"}
      </button>

      {open && (
        <div className="fixed bottom-24 right-6 z-40 flex h-[min(560px,calc(100vh-7rem))] w-[min(400px,calc(100vw-3rem))] flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xl">
          <div className="flex items-center justify-between border-b border-slate-100 bg-slate-900 px-4 py-3 text-white">
            <div>
              <p className="text-sm font-semibold">Finance assistant</p>
              <p className="text-xs text-slate-300">India · banking & insurance</p>
            </div>
            <button
              type="button"
              className="rounded-md px-2 py-1 text-xs text-slate-200 hover:bg-slate-800"
              onClick={() => setMessages([])}
            >
              Clear
            </button>
          </div>

          <div className="flex-1 space-y-3 overflow-y-auto bg-slate-50 px-3 py-3">
            {messages.length === 0 && (
              <p className="text-center text-xs text-slate-500">
                Ask about UPI, NEFT/RTGS, KYC, term plans, health insurance trade-offs, or
                regulators (RBI, IRDAI, SEBI).
              </p>
            )}
            {messages.map((m) => (
              <div
                key={m.id}
                className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}
              >
                <div
                  className={`max-w-[85%] rounded-2xl px-3 py-2 text-sm leading-relaxed shadow-sm ${
                    m.role === "user"
                      ? "bg-emerald-700 text-white"
                      : "border border-slate-200 bg-white text-slate-800"
                  }`}
                >
                  {m.content}
                </div>
              </div>
            ))}
            {loading && (
              <div className="flex justify-start">
                <div className="rounded-2xl border border-slate-200 bg-white px-3 py-2 text-xs text-slate-500 shadow-sm">
                  <span className="inline-flex gap-1">
                    <span className="animate-bounce">●</span>
                    <span className="animate-bounce [animation-delay:120ms]">●</span>
                    <span className="animate-bounce [animation-delay:240ms]">●</span>
                  </span>
                  <span className="ml-2">Thinking…</span>
                </div>
              </div>
            )}
            {error && (
              <p className="rounded-lg border border-red-200 bg-red-50 px-2 py-1 text-center text-xs text-red-700">
                {error}
              </p>
            )}
            <div ref={bottomRef} />
          </div>

          {messages.some((m) => m.role === "assistant") && !loading && (
            <div className="flex items-center justify-center gap-3 border-t border-slate-100 bg-white px-3 py-2 text-xs text-slate-600">
              <span>Helpful?</span>
              <button
                type="button"
                className="rounded-full border border-slate-200 px-3 py-1 hover:bg-slate-50"
                onClick={() => sendFeedback("up")}
              >
                👍
              </button>
              <button
                type="button"
                className="rounded-full border border-slate-200 px-3 py-1 hover:bg-slate-50"
                onClick={() => sendFeedback("down")}
              >
                👎
              </button>
            </div>
          )}

          <form
            className="border-t border-slate-100 bg-white p-2"
            onSubmit={(e) => {
              e.preventDefault();
              void send();
            }}
          >
            <div className="flex gap-2">
              <input
                className="flex-1 rounded-xl border border-slate-200 px-3 py-2 text-sm outline-none ring-emerald-600 focus:ring-2"
                placeholder="Type your question…"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                disabled={loading}
              />
              <button
                type="submit"
                disabled={loading || !input.trim()}
                className="rounded-xl bg-emerald-700 px-4 py-2 text-sm font-medium text-white shadow-sm transition hover:bg-emerald-800 disabled:cursor-not-allowed disabled:bg-slate-300"
              >
                Send
              </button>
            </div>
          </form>
        </div>
      )}
    </>
  );
}
