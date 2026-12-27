import { ConsistencyLevelEnum } from "@zilliz/milvus2-sdk-node";
import { traceable } from "langsmith/traceable";
import { config, questionSchema } from "../config.js";
import type { ServiceIntent } from "./documents.js";
import { embeddings, validateVector } from "./embeddings.js";
import { searchKeywords } from "./keywords.js";
import { checkStatus, invalidateSearchCollection, loadSearchCollection, target } from "./milvus.js";

export type KnowledgeHit = { id: string; text: string; source: string; sourceId: string; score: number };

type SearchInput = { query: string; limit: number; intent?: ServiceIntent };

function documentsForTrace({ outputs }: { outputs: KnowledgeHit[] }) {
  return { documents: outputs.map(({ text, ...metadata }) => ({ page_content: text, metadata })) };
}

const searchVectors = traceable(async ({ query, limit, intent }: SearchInput): Promise<KnowledgeHit[]> => {
  const [milvus, vector] = await Promise.all([
    loadSearchCollection(), embeddings.embedQuery(query).then(validateVector),
  ]);
  const filters = [`model == ${JSON.stringify(config.embeddingModel)}`];
  if (intent) filters.push(`intent == ${JSON.stringify(intent)}`);
  let result;
  try {
    result = await milvus.search({
      ...target,
      anns_field: "embedding",
      data: vector,
      limit,
      metric_type: "COSINE",
      filter: filters.join(" and "),
      output_fields: ["id", "text", "source", "source_id"],
      consistency_level: ConsistencyLevelEnum.Strong,
    });
    checkStatus(result.status, "检索医院知识库");
  } catch (error) {
    invalidateSearchCollection(milvus);
    throw error;
  }
  return result.results
    .filter((hit) => Number.isFinite(hit.score) && hit.score >= config.minScore)
    .map((hit) => ({
      id: String(hit.id),
      text: String(hit.text),
      source: String(hit.source),
      sourceId: String(hit.source_id),
      score: hit.score,
    }));
}, { name: "milvus_vector_search", run_type: "retriever", processOutputs: documentsForTrace });

const searchBm25 = traceable(
  ({ query, limit, intent }: SearchInput) => searchKeywords(query, limit, intent),
  { name: "bm25_keyword_search", run_type: "retriever", processOutputs: documentsForTrace },
);

export const fusion = traceable(async ({ vectors, keywords, vectorWeight, keywordWeight, topK }: {
  vectors: KnowledgeHit[]; keywords: KnowledgeHit[]; vectorWeight: number; keywordWeight: number; topK: number;
}) => {
  // Weighted reciprocal rank fusion combines BM25 and cosine rankings by document ID.
  const rrfK = 60;
  const fused = new Map<string, KnowledgeHit>();
  for (const [hits, weight] of [[vectors, vectorWeight], [keywords, keywordWeight]] as const) {
    for (const [index, hit] of hits.entries()) {
      const existing = fused.get(hit.id);
      const score = (existing?.score ?? 0) + weight / (rrfK + index + 1);
      fused.set(hit.id, { ...hit, score });
    }
  }
  return [...fused.values()]
    .sort((left, right) => right.score - left.score || left.id.localeCompare(right.id))
    .slice(0, topK);
}, { name: "weighted_rrf_fusion", processOutputs: documentsForTrace });

export async function retrieveCandidates(question: string, intent: ServiceIntent | undefined, topK: number) {
  const query = questionSchema.parse(question).normalize("NFKC");
  const limit = Math.max(20, topK * 3);
  const [vectors, keywords] = await Promise.all([
    searchVectors({ query, limit, intent }),
    searchBm25({ query, limit, intent }),
  ]);
  return { vectors, keywords };
}

const hybridSearch = traceable(async ({ query, intent, topK }: {
  query: string; intent?: ServiceIntent; topK: number;
}): Promise<KnowledgeHit[]> => {
  const { vectorWeight, keywordWeight } = config;
  if (keywordWeight === 0) return searchVectors({ query, limit: topK, intent });
  if (vectorWeight === 0) return searchBm25({ query, limit: topK, intent });

  const { vectors, keywords } = await retrieveCandidates(query, intent, topK);
  return fusion({ vectors, keywords, vectorWeight, keywordWeight, topK });
}, { name: "hybrid_retrieval", run_type: "retriever", processOutputs: documentsForTrace });

export function retrieveKnowledge(
  question: string,
  intent?: ServiceIntent,
  { topK = config.topK }: { topK?: number } = {},
): Promise<KnowledgeHit[]> {
  const query = questionSchema.parse(question).normalize("NFKC");
  return hybridSearch({ query, intent, topK });
}
