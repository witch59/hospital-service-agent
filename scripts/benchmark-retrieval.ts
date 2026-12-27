import { dataset, save, settings } from "./benchmark.js";
import { type RetrievalSet, type RetrievalRun, selectWeight, serviceCases } from "./metrics.js";
import { serviceIntent } from "../src/knowledge/documents.js";
import { closeMilvus, getMilvus, target, checkStatus } from "../src/knowledge/milvus.js";
import { fusion, retrieveCandidates } from "../src/knowledge/retrieval.js";

const { topK, vectorWeight, keywordWeight } = settings;
const grid = Array.from({ length: 11 }, (_, i) => i / 10);

async function verifyCorpus({ docs, meta }: Awaited<ReturnType<typeof dataset>>) {
  const db = getMilvus();
  checkStatus(await db.loadCollectionSync(target), "加载集合");
  const result = await db.query({ ...target, expr: `model == ${JSON.stringify(meta.embedding)}`,
    output_fields: ["id", "intent", "text", "source_id"], limit: docs.length + 1 });
  checkStatus(result.status, "核对知识库");
  if (result.data.length !== docs.length || docs.some(d => !result.data.some(r =>
    r.id === d.metadata.id && r.intent === d.metadata.intent && r.source_id === d.metadata.source_id
    && r.text === d.pageContent))) throw new Error("Milvus 与 Markdown 版本不同，请核对集合并重新入库");
}

async function evaluate({ rows, meta }: Awaited<ReturnType<typeof dataset>>, selected?: number): Promise<RetrievalSet> {
  const records: RetrievalSet["records"] = [];
  const cases = serviceCases(rows);
  for (const row of cases) {
    const candidates = await retrieveCandidates(row.query, serviceIntent.parse(row.expected_route), topK);
    const rankings: Record<string, string[]> = {};
    async function rank(pool: typeof candidates, weight: number, bm25 = 1 - weight) {
      const hits = weight === 0 ? pool.keywords : bm25 === 0 ? pool.vectors
        : await fusion({ ...pool, vectorWeight: weight, keywordWeight: bm25, topK });
      return hits.slice(0, topK).map(hit => hit.id);
    }
    for (const weight of selected === undefined ? grid : new Set([0, 1, selected])) {
      rankings[String(weight)] = await rank(candidates, weight);
    }
    rankings.configured = await rank(candidates, vectorWeight, keywordWeight);
    if (selected !== undefined) {
      const unfiltered = await retrieveCandidates(row.query, undefined, topK);
      rankings.unfiltered = await rank(unfiltered, vectorWeight, keywordWeight);
    }
    records.push({ id: row.id, gold: row.expected_doc_ids, rankings });
    if (records.length % 10 === 0) console.log(`${meta.filename} ${records.length}/${cases.length}`);
  }
  return { meta, size: rows.length, records };
}

try {
  const started = new Date().toISOString();
  const devSet = await dataset("eval-cases.jsonl");
  await verifyCorpus(devSet);
  const dev = await evaluate(devSet);
  const selected = selectWeight(dev.records, grid, topK);
  const testSet = await dataset();
  if (dev.meta.corpus !== testSet.meta.corpus || devSet.rows.some(r => testSet.rows.some(t => t.query === r.query))) {
    throw new Error("知识库版本不一致或存在重复问句");
  }
  const test = await evaluate(testSet, selected);
  const result: RetrievalRun = { started, finished: new Date().toISOString(), dev, test, selected };
  await save("retrieval", result);
  console.log(`开发集选出向量权重 ${selected}，回归集检索题 ${test.records.length} 条`);
} finally {
  closeMilvus();
}
