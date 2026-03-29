import type { VercelRequest, VercelResponse } from "@vercel/node";

const MAX_INPUT_CHARS = 100_000;

const OPENAI_URL = "https://api.openai.com/v1/chat/completions";
const GROQ_URL = "https://api.groq.com/openai/v1/chat/completions";

type Style = "brief" | "bullets" | "executive";
type Provider = "openai" | "groq" | "ollama";

function cors(res: VercelResponse, origin: string | undefined) {
  const allow = origin ?? "*";
  res.setHeader("Access-Control-Allow-Origin", allow);
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
  res.setHeader(
    "Access-Control-Allow-Headers",
    "Content-Type, Authorization"
  );
}

function styleInstruction(style: Style): string {
  switch (style) {
    case "bullets":
      return "Format the summary as a short bullet list (5–10 bullets).";
    case "executive":
      return "Write an executive summary: context, key points, and implications in 2–3 short paragraphs.";
    default:
      return "Keep the summary concise (roughly 5–8 sentences unless the input is very short).";
  }
}

const SYSTEM_PROMPT =
  "You are a careful summarization assistant. Preserve important names, numbers, and dates. Do not invent facts. If the input is not in a language you can read, say so briefly.";

function defaultProvider(): Provider {
  return "groq";
}

function resolveProvider(raw: unknown): Provider | null {
  if (raw === "openai" || raw === "groq" || raw === "ollama") return raw;
  return null;
}

async function chatOpenAICompatible(
  url: string,
  apiKey: string,
  model: string,
  userContent: string
): Promise<{ summary: string; rawModel: string }> {
  const openaiRes = await fetch(url, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model,
      messages: [
        { role: "system", content: SYSTEM_PROMPT },
        { role: "user", content: userContent },
      ],
      temperature: 0.3,
      max_tokens: 1024,
    }),
  });

  const data = (await openaiRes.json()) as {
    choices?: Array<{ message?: { content?: string } }>;
    error?: { message?: string };
  };

  if (!openaiRes.ok) {
    const msg =
      data.error?.message ?? `Upstream request failed (${openaiRes.status})`;
    throw new Error(msg);
  }

  const summary = data.choices?.[0]?.message?.content?.trim();
  if (!summary) throw new Error("Empty response from model");
  return { summary, rawModel: model };
}

async function chatOllama(
  baseUrl: string,
  model: string,
  userContent: string
): Promise<{ summary: string; rawModel: string }> {
  const chatUrl = `${baseUrl.replace(/\/$/, "")}/api/chat`;
  const ollamaRes = await fetch(chatUrl, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model,
      messages: [
        { role: "system", content: SYSTEM_PROMPT },
        { role: "user", content: userContent },
      ],
      stream: false,
      options: { temperature: 0.3 },
    }),
  });

  const data = (await ollamaRes.json()) as {
    message?: { content?: string };
    error?: string;
  };

  if (!ollamaRes.ok) {
    const msg = data.error ?? `Ollama request failed (${ollamaRes.status})`;
    throw new Error(msg);
  }

  const summary = data.message?.content?.trim();
  if (!summary) throw new Error("Empty response from Ollama");
  return { summary, rawModel: model };
}

export default async function handler(
  req: VercelRequest,
  res: VercelResponse
) {
  cors(res, req.headers.origin);

  if (req.method === "OPTIONS") {
    return res.status(204).end();
  }

  if (req.method !== "POST") {
    return res.status(405).json({ error: "Method not allowed" });
  }

  let body: Record<string, unknown>;
  if (Buffer.isBuffer(req.body)) {
    body = JSON.parse(req.body.toString("utf8")) as Record<string, unknown>;
  } else if (typeof req.body === "string") {
    body = JSON.parse(req.body) as Record<string, unknown>;
  } else {
    body = (req.body ?? {}) as Record<string, unknown>;
  }

  const text =
    typeof body?.text === "string" ? body.text.trim() : "";
  const style: Style =
    body?.style === "bullets" || body?.style === "executive"
      ? body.style
      : "brief";

  const providerFromBody = resolveProvider(body?.provider);
  const providerFromEnv = resolveProvider(process.env.AI_PROVIDER);
  const provider =
    providerFromBody ?? providerFromEnv ?? defaultProvider();

  if (!text) {
    return res.status(400).json({ error: "Missing or empty \"text\" field" });
  }

  if (text.length > MAX_INPUT_CHARS) {
    return res.status(400).json({
      error: `Text exceeds maximum length (${MAX_INPUT_CHARS} characters)`,
    });
  }

  const userContent = `${styleInstruction(style)}\n\n---\n\n${text}`;

  try {
    if (provider === "groq") {
      const key = process.env.GROQ_API_KEY;
      if (!key) {
        return res.status(500).json({
          error: "GROQ_API_KEY is not configured (provider: groq)",
        });
      }
      const model =
        process.env.GROQ_MODEL ?? "llama-3.1-8b-instant";
      const { summary, rawModel } = await chatOpenAICompatible(
        GROQ_URL,
        key,
        model,
        userContent
      );
      return res
        .status(200)
        .json({ summary, model: rawModel, provider: "groq" });
    }

    if (provider === "openai") {
      const key = process.env.OPENAI_API_KEY;
      if (!key) {
        return res.status(500).json({
          error: "OPENAI_API_KEY is not configured (provider: openai)",
        });
      }
      const model = process.env.OPENAI_MODEL ?? "gpt-4o-mini";
      const { summary, rawModel } = await chatOpenAICompatible(
        OPENAI_URL,
        key,
        model,
        userContent
      );
      return res
        .status(200)
        .json({ summary, model: rawModel, provider: "openai" });
    }

    // ollama
    const base =
      process.env.OLLAMA_URL ?? "http://127.0.0.1:11434";
    const model = process.env.OLLAMA_MODEL ?? "llama3.2";
    const { summary, rawModel } = await chatOllama(
      base,
      model,
      userContent
    );
    return res
      .status(200)
      .json({ summary, model: rawModel, provider: "ollama" });
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    return res.status(502).json({ error: msg });
  }
}
