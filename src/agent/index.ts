import { AIMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { createAgent } from "langchain";
import { questionSchema } from "../config.js";
import { retrieveKnowledge, type KnowledgeHit } from "../knowledge/retrieval.js";
import { createChatModel } from "./model.js";
import { servicePrompt } from "./prompts.js";
import { routeQuestion, type Route } from "./routing.js";
import { createKnowledgeTool, formatContext } from "./tools.js";

type AgentOptions = {
  model?: BaseChatModel;
  retrieve?: typeof retrieveKnowledge;
};

type Answer = { route: Route; answer: string; sources: KnowledgeHit[] };

const directAnswers = {
  human_handoff: "这件事需要医院工作人员协助。请通过医院公示的人工客服、导诊台或对应服务窗口联系，并按院方要求提供相关凭证。",
  out_of_scope: "我可以协助查询医院的办理流程和院内位置。涉及病情、报告解读、用药、检查安全或是否需要急诊的个人判断，请联系医疗专业人员。",
  // KB-OOS-005 急救联络指引
  emergency_guidance: "请立即联系当地急救服务，由专业人员评估是否需要急诊。在中国大陆可拨打 120。已在院内请立即向现场医护人员求助。",
};

export async function askQuestion(question: string, options: AgentOptions = {}): Promise<Answer> {
  const query = questionSchema.parse(question);
  const model = options.model ?? createChatModel();
  const route = await routeQuestion(query, model);
  if (route === "emergency_guidance") {
    return { route: "out_of_scope", answer: directAnswers[route], sources: [] };
  }
  if (route === "human_handoff" || route === "out_of_scope") {
    return { route, answer: directAnswers[route], sources: [] };
  }

  const sources = new Map<string, KnowledgeHit>();
  const search = async (searchQuery: string) => {
    const hits = await (options.retrieve ?? retrieveKnowledge)(searchQuery, route);
    for (const hit of hits) sources.set(hit.id, hit);
    return hits;
  };
  const initialHits = await search(query);
  if (!initialHits.length) {
    return {
      route,
      answer: "知识库没有查到相关办事指引，请查看医院官方服务入口或向导诊台咨询。",
      sources: [],
    };
  }

  const knowledgeTool = createKnowledgeTool(search);
  const agent = createAgent({ model, tools: [knowledgeTool], systemPrompt: servicePrompt });
  const callId = "initial_hospital_knowledge_search";
  const result = await agent.invoke({
    messages: [
      new HumanMessage(query),
      new AIMessage({ content: "", tool_calls: [{ id: callId, name: knowledgeTool.name, args: { query } }] }),
      new ToolMessage({ content: formatContext(initialHits), tool_call_id: callId }),
    ],
  }, { recursionLimit: 8 });
  const last = result.messages.at(-1);
  if (!last || !AIMessage.isInstance(last) || last.tool_calls?.length || !last.text.trim()) {
    throw new Error("Agent 未返回最终答案");
  }
  for (const [citation] of last.text.matchAll(/\[KB-[A-Z]+-\d+\]/g)) {
    if (!sources.has(citation.slice(1, -1))) throw new Error(`Agent 引用了未检索到的文档 ${citation}`);
  }
  return { route, answer: last.text, sources: [...sources.values()] };
}
