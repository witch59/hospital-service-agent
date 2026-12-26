import { tool } from "langchain";
import { z } from "zod";
import { questionSchema } from "../config.js";
import { serviceIntent, type ServiceIntent } from "../knowledge/documents.js";
import type { KnowledgeHit } from "../knowledge/retrieval.js";

export function formatContext(hits: KnowledgeHit[]) {
  return JSON.stringify(hits.map(({ id, text, sourceId }) => ({ id, text, sourceId })));
}

export function createKnowledgeTool(search: (query: string, intent?: ServiceIntent) => Promise<KnowledgeHit[]>) {
  return tool(async ({ query, intent }) => formatContext(await search(query, intent)), {
    name: "search_knowledge",
    description: "仅在现有资料缺少用户所问的关键信息时补充检索。可指定流程咨询或院内导引，或省略 intent 检索全部服务文档。每轮最多补充一次。",
    schema: z.object({ query: questionSchema, intent: serviceIntent.optional() }),
  });
}
