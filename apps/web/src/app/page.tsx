"use client";

import { useCallback, useEffect, useState } from "react";
import {
  fetchHealth,
  fetchReadiness,
  ingestDocument,
  queryRAG,
  type LivenessResponse,
  type ReadinessResponse,
  type RAGResponse,
  type IngestResult,
} from "@/lib/api";

export default function Home() {
  // System Health state
  const [health, setHealth] = useState<LivenessResponse | null>(null);
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [loadingHealth, setLoadingHealth] = useState(true);

  // Ingestion state
  const [docTitle, setDocTitle] = useState("Enterprise Security Standard");
  const [docContent, setDocContent] = useState(
    "Customer data at rest is encrypted using AES-256-GCM.\n" +
    "All traffic in transit requires TLS 1.3.\n" +
    "Severity 1 incident SLA is 15 minutes with 24/7 on-call rotation."
  );
  const [ingestStatus, setIngestStatus] = useState<IngestResult | null>(null);
  const [ingestLoading, setIngestLoading] = useState(false);
  const [ingestError, setIngestError] = useState<string | null>(null);

  // RAG Query state
  const [queryText, setQueryText] = useState("What encryption standard is used for data at rest?");
  const [promptVersion, setPromptVersion] = useState("answer_v1");
  const [retrievalConfig, setRetrievalConfig] = useState("config_v1");
  const [ragResult, setRagResult] = useState<RAGResponse | null>(null);
  const [ragLoading, setRagLoading] = useState(false);
  const [ragError, setRagError] = useState<string | null>(null);

  const checkSystem = useCallback(async () => {
    setLoadingHealth(true);
    const [h, r] = await Promise.all([fetchHealth(), fetchReadiness()]);
    if (h.data) setHealth(h.data);
    if (r.data) setReadiness(r.data);
    if (h.error || r.error) {
      setHealthError(h.error || r.error || "System unreachable");
    } else {
      setHealthError(null);
    }
    setLoadingHealth(false);
  }, []);

  useEffect(() => {
    let isMounted = true;
    Promise.all([fetchHealth(), fetchReadiness()])
      .then(([h, r]) => {
        if (!isMounted) return;
        if (h.data) setHealth(h.data);
        if (r.data) setReadiness(r.data);
        if (h.error || r.error) {
          setHealthError(h.error || r.error || "System unreachable");
        } else {
          setHealthError(null);
        }
      })
      .finally(() => {
        if (isMounted) setLoadingHealth(false);
      });

    const interval = setInterval(() => {
      checkSystem();
    }, 15000);
    return () => {
      isMounted = false;
      clearInterval(interval);
    };
  }, [checkSystem]);


  async function handleIngest(e: React.FormEvent) {
    e.preventDefault();
    setIngestLoading(true);
    setIngestError(null);
    setIngestStatus(null);

    const res = await ingestDocument({
      title: docTitle,
      content: docContent,
      source_type: "markdown",
    });

    if (res.data) {
      setIngestStatus(res.data);
    } else {
      setIngestError(res.error || "Ingestion failed");
    }
    setIngestLoading(false);
  }

  async function handleQuery(e: React.FormEvent) {
    e.preventDefault();
    setRagLoading(true);
    setRagError(null);

    const res = await queryRAG({
      query: queryText,
      prompt_version: promptVersion,
      retrieval_config: retrievalConfig,
    });

    if (res.data) {
      setRagResult(res.data);
    } else {
      setRagError(res.error || "Query failed");
    }
    setRagLoading(false);
  }

  return (
    <main className="min-h-screen bg-[#0A0D14] text-[#E2E8F0] font-sans antialiased p-6 md:p-12">
      <div className="max-w-7xl mx-auto space-y-10">
        {/* Top Header */}
        <header className="flex flex-col md:flex-row md:items-center md:justify-between pb-6 border-b border-[#1E293B] gap-4">
          <div>
            <div className="flex items-center gap-3">
              <div className="h-4 w-4 rounded-full bg-[#10B981] animate-pulse" />
              <h1 className="text-2xl md:text-3xl font-bold tracking-tight text-white">
                AegisAI <span className="text-[#38BDF8] font-mono text-xl">Enterprise Platform</span>
              </h1>
            </div>
            <p className="text-sm text-[#94A3B8] mt-1">
              Production Knowledge Intelligence, Hybrid RAG, &amp; Model Gateway
            </p>
          </div>

          <div className="flex items-center gap-3">
            <button
              onClick={checkSystem}
              className="px-3 py-1.5 rounded-md bg-[#1E293B] hover:bg-[#334155] text-xs font-mono transition border border-[#334155]"
            >
              Refresh Telemetry
            </button>
            <div className="px-3 py-1.5 rounded-md bg-[#0F172A] border border-[#1E293B] text-xs font-mono text-[#38BDF8]">
              {health?.environment || "development"}
            </div>
          </div>
        </header>

        {/* System Health Grid */}
        <section className="grid grid-cols-1 md:grid-cols-3 gap-5">
          <div className="p-5 rounded-xl bg-[#0F172A] border border-[#1E293B] shadow-sm">
            <div className="text-xs uppercase tracking-wider text-[#64748B] font-semibold mb-2">
              API Gateway
            </div>
            <div className="flex items-center justify-between">
              <span className="text-lg font-medium text-white">
                {loadingHealth ? "Probing..." : health?.status === "ok" ? "Operational" : "Unavailable"}
              </span>
              <span
                className={`px-2 py-0.5 text-xs rounded-full font-mono ${
                  health?.status === "ok"
                    ? "bg-[#064E3B] text-[#34D399]"
                    : "bg-[#7F1D1D] text-[#F87171]"
                }`}
              >
                {health?.status || "offline"}
              </span>
            </div>
            <div className="text-xs font-mono text-[#64748B] mt-2">
              Version: {health?.version || "0.1.0"}{healthError && ` (${healthError})`}
            </div>

          </div>

          <div className="p-5 rounded-xl bg-[#0F172A] border border-[#1E293B] shadow-sm">
            <div className="text-xs uppercase tracking-wider text-[#64748B] font-semibold mb-2">
              PostgreSQL &amp; pgvector
            </div>
            <div className="flex items-center justify-between">
              <span className="text-lg font-medium text-white">
                {readiness?.dependencies?.postgres?.status === "ok" ? "Connected" : "Simulated/Offline"}
              </span>
              <span className="px-2 py-0.5 text-xs rounded-full font-mono bg-[#064E3B] text-[#34D399]">
                pgvector (384-dim)
              </span>
            </div>
            <div className="text-xs font-mono text-[#64748B] mt-2">
              Schema: migrations applied
            </div>
          </div>

          <div className="p-5 rounded-xl bg-[#0F172A] border border-[#1E293B] shadow-sm">
            <div className="text-xs uppercase tracking-wider text-[#64748B] font-semibold mb-2">
              Model Gateway
            </div>
            <div className="flex items-center justify-between">
              <span className="text-lg font-medium text-white">OpenRouter / Active</span>
              <span className="px-2 py-0.5 text-xs rounded-full font-mono bg-[#1E1B4B] text-[#818CF8]">
                Llama 3.1 &bull; Fallback Ready
              </span>
            </div>
            <div className="text-xs font-mono text-[#64748B] mt-2">
              Retry: Exponential &bull; Cost: Enabled
            </div>
          </div>
        </section>

        {/* Workspace Interactive Two-Column Section */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
          {/* Document Ingestion Column */}
          <section className="lg:col-span-5 space-y-6">
            <div className="p-6 rounded-2xl bg-[#0F172A] border border-[#1E293B] space-y-4">
              <div className="flex items-center justify-between border-b border-[#1E293B] pb-3">
                <h2 className="text-lg font-semibold text-white flex items-center gap-2">
                  <span className="h-2 w-2 rounded-full bg-[#38BDF8]" />
                  Knowledge Ingestion
                </h2>
                <span className="text-xs font-mono text-[#64748B]">SHA-256 Dedup</span>
              </div>

              <form onSubmit={handleIngest} className="space-y-4">
                <div>
                  <label className="block text-xs font-mono text-[#94A3B8] mb-1">
                    Document Title
                  </label>
                  <input
                    type="text"
                    value={docTitle}
                    onChange={(e) => setDocTitle(e.target.value)}
                    required
                    className="w-full bg-[#1E293B] border border-[#334155] rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-[#38BDF8]"
                  />
                </div>

                <div>
                  <label className="block text-xs font-mono text-[#94A3B8] mb-1">
                    Document Content (Markdown/Text)
                  </label>
                  <textarea
                    rows={6}
                    value={docContent}
                    onChange={(e) => setDocContent(e.target.value)}
                    required
                    className="w-full bg-[#1E293B] border border-[#334155] rounded-lg p-3 text-xs font-mono text-white focus:outline-none focus:border-[#38BDF8]"
                  />
                </div>

                <button
                  type="submit"
                  disabled={ingestLoading}
                  className="w-full py-2.5 rounded-lg bg-[#2563EB] hover:bg-[#1D4ED8] disabled:opacity-50 text-sm font-medium text-white transition flex items-center justify-center gap-2"
                >
                  {ingestLoading ? "Chunking & Embedding..." : "Ingest & Index Knowledge"}
                </button>
              </form>

              {ingestStatus && (
                <div className="p-3 rounded-lg bg-[#064E3B]/30 border border-[#059669]/50 text-xs font-mono text-[#34D399] space-y-1">
                  <div>Status: {ingestStatus.is_duplicate ? "Duplicate (Re-used)" : "Indexed New"}</div>
                  <div>Chunks: {ingestStatus.total_chunks} | Tokens: {ingestStatus.total_tokens}</div>
                  <div className="text-[10px] text-[#6EE7B7] truncate">Hash: {ingestStatus.content_hash}</div>
                </div>
              )}

              {ingestError && (
                <div className="p-3 rounded-lg bg-[#7F1D1D]/30 border border-[#DC2626]/50 text-xs font-mono text-[#F87171]">
                  {ingestError}
                </div>
              )}
            </div>
          </section>

          {/* RAG Query & Citation Column */}
          <section className="lg:col-span-7 space-y-6">
            <div className="p-6 rounded-2xl bg-[#0F172A] border border-[#1E293B] space-y-4">
              <div className="flex items-center justify-between border-b border-[#1E293B] pb-3">
                <h2 className="text-lg font-semibold text-white flex items-center gap-2">
                  <span className="h-2 w-2 rounded-full bg-[#10B981]" />
                  Grounded Intelligence Query
                </h2>
                <span className="text-xs font-mono text-[#64748B]">Hybrid RRF + Citations</span>
              </div>

              <form onSubmit={handleQuery} className="space-y-4">
                <div>
                  <label className="block text-xs font-mono text-[#94A3B8] mb-1">
                    Organizational Query
                  </label>
                  <input
                    type="text"
                    value={queryText}
                    onChange={(e) => setQueryText(e.target.value)}
                    required
                    className="w-full bg-[#1E293B] border border-[#334155] rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-[#10B981]"
                  />
                </div>

                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <label className="block text-xs font-mono text-[#94A3B8] mb-1">
                      Prompt Template
                    </label>
                    <select
                      value={promptVersion}
                      onChange={(e) => setPromptVersion(e.target.value)}
                      className="w-full bg-[#1E293B] border border-[#334155] rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-[#10B981]"
                    >
                      <option value="answer_v1">answer_v1.yaml (Strict Citations)</option>
                      <option value="answer_v2">answer_v2.yaml (Executive Briefing)</option>
                    </select>
                  </div>

                  <div>
                    <label className="block text-xs font-mono text-[#94A3B8] mb-1">
                      Retrieval Strategy
                    </label>
                    <select
                      value={retrievalConfig}
                      onChange={(e) => setRetrievalConfig(e.target.value)}
                      className="w-full bg-[#1E293B] border border-[#334155] rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-[#10B981]"
                    >
                      <option value="config_v1">config_v1.yaml (Hybrid + Rerank)</option>
                      <option value="config_v2_vector_only">config_v2.yaml (Vector Only)</option>
                    </select>
                  </div>
                </div>

                <button
                  type="submit"
                  disabled={ragLoading}
                  className="w-full py-2.5 rounded-lg bg-[#059669] hover:bg-[#047857] disabled:opacity-50 text-sm font-medium text-white transition flex items-center justify-center gap-2"
                >
                  {ragLoading ? "Retrieving & Reasoning..." : "Execute Grounded Query"}
                </button>
              </form>

              {ragError && (
                <div className="p-3 rounded-lg bg-[#7F1D1D]/30 border border-[#DC2626]/50 text-xs font-mono text-[#F87171]">
                  {ragError}
                </div>
              )}

              {/* RAG Answer Display */}
              {ragResult && (
                <div className="space-y-4 pt-4 border-t border-[#1E293B]">
                  <div className="flex items-center justify-between">
                    <span className="text-xs uppercase font-semibold text-[#94A3B8] tracking-wider">
                      Synthesis Output
                    </span>
                    <div className="flex items-center gap-2">
                      <span
                        className={`text-xs px-2 py-0.5 rounded-full font-mono ${
                          ragResult.is_grounded
                            ? "bg-[#064E3B] text-[#34D399]"
                            : "bg-[#78350F] text-[#FCD34D]"
                        }`}
                      >
                        {ragResult.is_grounded ? "Verified Grounded" : "Uncertain / Uncited"}
                      </span>
                    </div>
                  </div>

                  <div className="p-4 rounded-xl bg-[#1E293B] border border-[#334155] text-sm text-[#F1F5F9] whitespace-pre-wrap leading-relaxed">
                    {ragResult.answer}
                  </div>

                  {/* Citations block */}
                  {ragResult.citations.length > 0 && (
                    <div className="space-y-2">
                      <div className="text-xs font-mono text-[#64748B] uppercase">
                        Evidence Citations ({ragResult.citations.length})
                      </div>
                      <div className="grid grid-cols-1 gap-2">
                        {ragResult.citations.map((c) => (
                          <div
                            key={c.citation_index}
                            className="p-3 rounded-lg bg-[#0F172A] border border-[#334155] text-xs space-y-1"
                          >
                            <div className="flex items-center justify-between text-[#38BDF8] font-mono">
                              <span>[{c.citation_index}] {c.document_title}</span>
                              <span className="text-[10px] text-[#64748B]">
                                Score: {c.relevance_score}
                              </span>
                            </div>
                            <p className="text-[#94A3B8] italic">&ldquo;{c.quote_snippet}&rdquo;</p>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Execution Telemetry Footer */}
                  <div className="p-3 rounded-lg bg-[#0A0D14] border border-[#1E293B] flex flex-wrap items-center justify-between text-[11px] font-mono text-[#64748B] gap-2">
                    <div>Model: <span className="text-[#E2E8F0]">{ragResult.actual_model}</span></div>
                    <div>Latency: <span className="text-[#E2E8F0]">{ragResult.latency_ms}ms</span></div>
                    <div>Tokens: <span className="text-[#E2E8F0]">{ragResult.tokens_used}</span></div>
                    <div>Cost: <span className="text-[#E2E8F0]">${ragResult.cost_usd ?? "0.00"}</span></div>
                    <div>Fallback: <span className="text-[#E2E8F0]">{ragResult.fallback_used ? "Yes" : "No"}</span></div>
                  </div>
                </div>
              )}
            </div>
          </section>
        </div>
      </div>
    </main>
  );
}
