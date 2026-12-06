import { OllamaEmbeddings } from "@langchain/ollama";
import { config } from "../config.js";

export const embeddings = new OllamaEmbeddings({
  model: config.embeddingModel,
  baseUrl: config.ollamaUrl,
});

export function validateVector(vector: number[]) {
  if (vector.length !== config.embeddingDimension || !vector.every(Number.isFinite)) {
    throw new Error(`Ollama 向量维度或数值异常，预期 ${config.embeddingDimension} 维，实际 ${vector.length} 维`);
  }
  return vector;
}
