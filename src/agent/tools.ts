import { tool } from "langchain";
import { z } from "zod";
import { questionSchema } from "../config.js";
import type { KnowledgeHit } from "../knowledge/retrieval.js";

export function formatContext(hits: KnowledgeHit[]) {
  return JSON.stringify(hits.map(({ id, text, sourceId }) => ({ id, text, sourceId })));
}

export function createKnowledgeTool(search: (query: string) => Promise<KnowledgeHit[]>) {
  return tool(async ({ query }) => formatContext(await search(query)), {
    name: "search_knowledge",
    description: "检索已确定服务类型的医院知识库，可用更具体的关键词补充查找办理指引。",
    schema: z.object({ query: questionSchema }),
  });
}
