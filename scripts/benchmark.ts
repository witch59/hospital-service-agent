import { createHash } from "node:crypto";
import { readFile, mkdir, writeFile, rename } from "node:fs/promises";
import { join } from "node:path";
import { config } from "../src/config.js";
import { caseSchema, type EvaluationCase, type Assessment } from "../src/agent/evaluation.js";
import { loadServiceDocuments } from "../src/knowledge/documents.js";

export const root = "data/evaluations/benchmark";
export const hash = (x: unknown) => createHash("sha256").update(JSON.stringify(x)).digest("hex");
export const settings = {
  embedding: config.embeddingModel, dimension: config.embeddingDimension, minScore: config.minScore,
  topK: config.topK, vectorWeight: config.vectorWeight, keywordWeight: config.keywordWeight,
};

export async function dataset(filename = "eval-test-cases.jsonl") {
  const text = await readFile(join(config.knowledgeDir, filename), "utf8");
  const rows = text.split(/\r?\n/).filter(line => line.trim()).map(line => caseSchema.parse(JSON.parse(line)));
  const docs = await loadServiceDocuments();
  const ids = new Set<string>();
  for (const row of rows) {
    const gold = row.expected_doc_ids;
    const service = ["process_consultation", "wayfinding"].includes(row.expected_route);
    if (ids.has(row.id) || service !== Boolean(gold.length) || new Set(gold).size !== gold.length
      || (row.expected_routing_label && row.expected_route !== "out_of_scope")
      || gold.some(id => !docs.some(d => d.metadata.id === id && d.metadata.intent === row.expected_route))) {
      throw new Error(`样例编号、路由或预期文档无效 ${row.id}`);
    }
    ids.add(row.id);
  }
  if (!rows.length) throw new Error("评测集为空");
  const meta = { filename, dataset: hash(rows), corpus: hash(docs.map(d => [d.metadata, d.pageContent])),
    documents: docs.length, ...settings };
  return { rows, meta, docs };
}

export async function save(name: string, value: unknown) {
  await mkdir(root, { recursive: true });
  const path = join(root, name + ".json");
  await writeFile(path + ".tmp", JSON.stringify(value, null, 2) + "\n");
  await rename(path + ".tmp", path);
}
export async function read<T>(name: string): Promise<T> {
  return JSON.parse(await readFile(join(root, name + ".json"), "utf8"));
}

export type Meta = Awaited<ReturnType<typeof dataset>>["meta"];
export type AgentRecord = {
  id: string; actual?: string; answer?: string; retrieved: string[]; cited: string[];
  searches: { query: string; intent?: string; ids: string[] }[];
  elapsedMs: number; judgeMs: number; assessment: Assessment;
  initialReview?: { reason: string; judgeMs: number };
  reviewAttempts?: number;
};
export type AgentRun = {
  meta: Meta & { model: string; router: string; concurrency: number; version: string };
  started: string; finished?: string; records: AgentRecord[];
};

export function expected(row: EvaluationCase) {
  return row.expected_routing_label ?? row.expected_route;
}
