import { NextResponse } from "next/server";
import { readFile } from "node:fs/promises";
import path from "node:path";

// `next start` does not auto-load .env (only dev/build do) - small no-dependency loader.
let dotEnvLoaded = false;
async function ensureEnvLoaded() {
  if (dotEnvLoaded || process.env["NVIDIA_API_KEY"]) return;
  dotEnvLoaded = true;
  try {
    const raw = await readFile(path.join(process.cwd(), ".env"), "utf8");
    for (const line of raw.split("\n")) {
      const m = line.match(/^\s*([A-Za-z_]+)\s*=\s*(.*?)\s*$/);
      if (m && process.env[m[1]] === undefined) process.env[m[1]] = m[2];
    }
  } catch { /* no .env present - fine */ }
}

const NIM_URL = process.env.NVIDIA_BASE_URL ?? "https://integrate.api.nvidia.com/v1";
const NIM_MODEL = process.env.NVIDIA_MODEL ?? "nvidia/nemotron-3.5-super-vl-120b-a12b";

/** Load the Python-verified JSON summaries (single source of truth) and trim them
 *  to a compact context block for the model. */
async function loadContext(): Promise<string> {
  const dir = path.join(process.cwd(), "public", "data");
  const [eda, metrics] = await Promise.all([
    readFile(path.join(dir, "eda_summary.json"), "utf8"),
    readFile(path.join(dir, "model_metrics.json"), "utf8"),
  ]);
  const edaParsed = JSON.parse(eda);
  const metricsParsed = JSON.parse(metrics);
  // Keep the compact aggregates; drop bulky curve arrays.
  const { roc_curve, pr_curve, ...metricsTrimmed } = metricsParsed;
  const context = {
    dataset_overview: edaParsed.dataset_overview,
    conversion_by_categories: edaParsed.conversion_by_categories,
    num_means_by_class: edaParsed.num_means_by_class,
    outlier_capping: edaParsed.outlier_capping,
    model: metricsTrimmed,
  };
  return JSON.stringify(context);
}

const SYSTEM_PROMPT = `You are an executive marketing analyst for an e-commerce company. You answer questions using ONLY the verified JSON study data provided below — never invent numbers. Use clear, jargon-free business language for marketing and e-commerce leadership. Format INR amounts with the ₹ symbol. Keep answers under 350 words, prefer short bullets over dense paragraphs. If the data does not contain the answer, say so plainly.

VERIFIED STUDY DATA:
`;

export async function POST(request: Request) {
  ensureEnvLoaded();
  let question = "";
  try {
    const body = await request.json();
    question = typeof body?.question === "string" ? body.question.slice(0, 2000) : "";
  } catch {
    question = "";
  }
  if (!question.trim()) {
    return NextResponse.json({ error: "bad_request", message: "Please provide a question." }, { status: 400 });
  }

  const apiKey = process.env["NVIDIA_API_KEY"];
  if (!apiKey) {
    return NextResponse.json(
      {
        error: "not_configured",
        message:
          "AI analyst is not configured on this deployment. Set the NVIDIA_API_KEY environment variable to enable it. All verified numbers remain available in the model and behavior sections above.",
      },
      { status: 503 }
    );
  }

  try {
    const context = await loadContext();
    const res = await fetch(`${NIM_URL}/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${apiKey}`, Accept: "application/json" },
      body: JSON.stringify({
        model: NIM_MODEL,
        messages: [
          { role: "system", content: SYSTEM_PROMPT + context },
          { role: "user", content: question },
        ],
        temperature: 0.3,
        max_tokens: 4096,
      }),
      signal: AbortSignal.timeout(90_000),
    });
    if (!res.ok) {
      const detail = await res.text();
      return NextResponse.json(
        { error: "upstream", message: `The AI analyst service returned an error (${res.status}). ${detail.slice(0, 200)}` },
        { status: 502 }
      );
    }
    const data = await res.json();
    // Nemotron is a reasoning model: thinking may land in reasoning_content first,
    // and content can stay null if the budget runs out mid-reasoning.
    const msg = data?.choices?.[0]?.message ?? {};
    const answer: string | undefined = msg.content?.trim() || msg.reasoning_content?.trim() || undefined;
    if (!answer) {
      return NextResponse.json({ error: "empty", message: "The analyst returned an empty response. Try rephrasing." }, { status: 502 });
    }
    return NextResponse.json({ answer });
  } catch (err) {
    return NextResponse.json(
      { error: "unreachable", message: "Could not reach the AI analyst service. Try again in a moment." },
      { status: 502 }
    );
  }
}
