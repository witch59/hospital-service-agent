import { fileURLToPath } from "node:url";
import { resolve } from "node:path";
import { z } from "zod";

const projectRoot = fileURLToPath(new URL("../", import.meta.url));
const legacyKnowledge = process.env.KNOWLEDGE_FILE?.trim();
const legacyCollection = process.env.COLLECTION_NAME?.trim();

export const config = {
  knowledgeDir: resolve(projectRoot, process.env.KNOWLEDGE_DIR?.trim()
    || (legacyKnowledge && legacyKnowledge !== "./knowledge.txt" ? legacyKnowledge : "knowledge_base")),
  milvusAddress: process.env.MILVUS_URL?.trim() || "127.0.0.1:19530",
  milvusToken: process.env.MILVUS_TOKEN?.trim() || undefined,
  database: process.env.DB_NAME?.trim() || "rag_test",
  collection: process.env.HOSPITAL_COLLECTION_NAME?.trim()
    || (legacyCollection && legacyCollection !== "docs" ? legacyCollection : "hospital_service_docs"),
  embeddingModel: process.env.EMBED_MODEL?.trim() || "qwen3-embedding:0.6b",
  embeddingDimension: z.coerce.number().int().positive().parse(process.env.EMBED_DIM || 1024),
  ollamaUrl: process.env.OLLAMA_BASE_URL?.trim() || "http://127.0.0.1:11434",
  topK: z.coerce.number().int().min(1).max(20).parse(process.env.RAG_TOP_K || 4),
  minScore: z.coerce.number().min(-1).max(1).parse(process.env.RAG_MIN_SCORE || 0.45),
};

export const questionSchema = z.string().trim().min(1, "问题不能为空").max(2000, "问题最多 2000 字");
