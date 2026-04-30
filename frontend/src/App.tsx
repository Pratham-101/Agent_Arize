import { ChatWidget } from "./components/ChatWidget";

export default function App() {
  return (
    <div className="min-h-screen text-slate-800">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-3xl flex-col gap-1 px-6 py-10">
          <p className="text-xs font-medium uppercase tracking-wide text-emerald-700">
            Demo · Indian banking & insurance
          </p>
          <h1 className="text-2xl font-semibold text-slate-900">Assistant landing page</h1>
          <p className="max-w-2xl text-sm text-slate-600">
            Educational answers only — not legal, tax, or personalized product advice. Use the chat
            widget for RBI / IRDAI / payments / insurance questions.
          </p>
        </div>
      </header>
      <main className="mx-auto max-w-3xl px-6 py-12">
        <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-lg font-medium text-slate-900">Try asking</h2>
          <ul className="mt-3 list-inside list-disc space-y-1 text-sm text-slate-600">
            <li>Difference between NEFT and RTGS?</li>
            <li>How does term insurance work in India?</li>
            <li>What should I compare for health insurance?</li>
          </ul>
        </section>
      </main>
      <ChatWidget />
    </div>
  );
}
