import { ConsistencyLevelEnum } from "@zilliz/milvus2-sdk-node";
import { config, questionSchema } from "../config.js";
import type { ServiceIntent } from "./documents.js";
import { embeddings, validateVector } from "./embeddings.js";
import { checkStatus, getMilvus, target } from "./milvus.js";

export type KnowledgeHit = { id: string; text: string; source: string; sourceId: string; score: number };

export async function retrieveKnowledge(question: string, intent?: ServiceIntent): Promise<KnowledgeHit[]> {
  const query = questionSchema.parse(question).normalize("NFKC");
  const milvus = getMilvus();
  const exists = await milvus.hasCollection(target);
  checkStatus(exists.status, "检查医院知识库");
  if (!exists.value) throw new Error("医院知识库集合不存在，请先运行 pnpm rag:ingest");
  const vector = validateVector(await embeddings.embedQuery(query));
  const filters = [`model == ${JSON.stringify(config.embeddingModel)}`];
  if (intent) filters.push(`intent == ${JSON.stringify(intent)}`);
  checkStatus(await milvus.loadCollectionSync(target), "加载医院知识库");
  const result = await milvus.search({
    ...target,
    anns_field: "embedding",
    data: vector,
    limit: config.topK,
    metric_type: "COSINE",
    filter: filters.join(" and "),
    output_fields: ["id", "text", "source", "source_id"],
    consistency_level: ConsistencyLevelEnum.Strong,
  });
  checkStatus(result.status, "检索医院知识库");
  return result.results
    .filter((hit) => Number.isFinite(hit.score) && hit.score >= config.minScore)
    .map((hit) => ({
      id: String(hit.id),
      text: String(hit.text),
      source: String(hit.source),
      sourceId: String(hit.source_id),
      score: hit.score,
    }));
}
