import { AIMessage, AIMessageChunk, HumanMessage, ToolMessage } from "@langchain/core/messages";
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { createAgent } from "langchain";
import { questionSchema } from "../config.js";
import { retrieveKnowledge, type KnowledgeHit } from "../knowledge/retrieval.js";
import { appendTurn, type Conversation } from "./conversation.js";
import { createChatModel } from "./model.js";
import { servicePrompt } from "./prompts.js";
import { routeConversation, routeQuestion, type Route, type RoutingLabel } from "./routing.js";
import { createKnowledgeTool, formatContext } from "./tools.js";

type AgentOptions = {
  model?: BaseChatModel;
  retrieve?: typeof retrieveKnowledge;
  detail?: "brief" | "detailed";
  signal?: AbortSignal;
  onOutput?: (event: AnswerOutput) => void | Promise<void>;
};

export type AnswerOutput = { type: "delta"; text: string } | { type: "reset" };

const detailInstructions = {
  brief: "保留必要说明和引用，尽量简明地回答。",
  detailed: "在知识库支持的范围内分步骤说明办理流程，保留关键条件和引用。",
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
  const route = await routeQuestion(query, model, options.signal);
  return answerQuestion(route, query, query, model, options);
}

export async function askInConversation(
  question: string,
  conversation: Conversation,
  options: AgentOptions = {},
): Promise<Answer & { conversation: Conversation }> {
  const input = questionSchema.parse(question);
  const model = options.model ?? createChatModel();
  const { route, query, stage, topic, memory, contextAnswer } = await routeConversation(input, conversation, model, options.signal);
  options.signal?.throwIfAborted();
  const serviceQuery = route === "process_consultation" || route === "wayfinding" ? query : null;
  const next = { ...conversation, stage, topic: serviceQuery === null ? conversation.topic : topic };
  let result: Answer;
  if (route === "conversation_context") {
    if (!contextAnswer) throw new Error("聊天模型未返回上下文答复");
    result = { route, answer: contextAnswer, sources: [] };
  } else {
    const answerInput = JSON.stringify({ question: input, query: serviceQuery, conversation: next });
    result = await answerQuestion(route, serviceQuery, answerInput, model, options);
  }
  if (memory !== undefined) next.memory = memory;
  return { ...result, conversation: appendTurn(next, input, result.answer) };
}

async function answerQuestion(
  route: RoutingLabel,
  query: string | null,
  answerInput: string,
  model: BaseChatModel,
  options: AgentOptions,
): Promise<Answer> {
  if (route === "emergency_guidance") {
    return { route: "out_of_scope", answer: directAnswers[route], sources: [] };
  }
  if (route === "human_handoff" || route === "out_of_scope") {
    return { route, answer: directAnswers[route], sources: [] };
  }
  if (query === null) {
    return { route, answer: "请问您指的是哪项就医服务或哪个办理步骤？可以补充步骤名称或引用前面的说明。", sources: [] };
  }

  const sources = new Map<string, KnowledgeHit>();
  const search = async (searchQuery: string) => {
    options.signal?.throwIfAborted();
    const hits = await (options.retrieve ?? retrieveKnowledge)(searchQuery, route);
    options.signal?.throwIfAborted();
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
  const systemPrompt = options.detail ? `${servicePrompt}\n${detailInstructions[options.detail]}` : servicePrompt;
  const agent = createAgent({ model, tools: [knowledgeTool], systemPrompt });
  const callId = "initial_hospital_knowledge_search";
  const input = {
    messages: [
      new HumanMessage(answerInput),
      new AIMessage({ content: "", tool_calls: [{ id: callId, name: knowledgeTool.name, args: { query } }] }),
      new ToolMessage({ content: formatContext(initialHits), tool_call_id: callId }),
    ],
  };
  const runConfig = { recursionLimit: 8, signal: options.signal };
  let last;
  if (options.onOutput) {
    const output = options.onOutput;
    const stream = await agent.stream(input, { ...runConfig, streamMode: ["messages", "values"] });
    let hasDraft = false;
    let callingTool = false;
    const resetDraft = async () => {
      if (!hasDraft) return;
      hasDraft = false;
      await output({ type: "reset" });
    };
    for await (const [mode, data] of stream) {
      options.signal?.throwIfAborted();
      if (mode === "values") {
        last = data.messages.at(-1);
        if (ToolMessage.isInstance(last)) callingTool = false;
        if (AIMessage.isInstance(last) && last.tool_calls?.length) {
          callingTool = true;
          await resetDraft();
        }
      } else {
        const [chunk] = data;
        if (!AIMessageChunk.isInstance(chunk)) continue;
        if (chunk.tool_call_chunks?.length || chunk.tool_calls?.length) {
          callingTool = true;
          await resetDraft();
        } else if (!callingTool && chunk.text) {
          hasDraft = true;
          await output({ type: "delta", text: chunk.text });
        }
      }
    }
  } else {
    last = (await agent.invoke(input, runConfig)).messages.at(-1);
  }
  if (!last || !AIMessage.isInstance(last) || last.tool_calls?.length || !last.text.trim()) {
    throw new Error("Agent 未返回最终答案");
  }
  for (const [citation] of last.text.matchAll(/\[KB-[A-Z]+-\d+\]/g)) {
    if (!sources.has(citation.slice(1, -1))) throw new Error(`Agent 引用了未检索到的文档 ${citation}`);
  }
  return { route, answer: last.text, sources: [...sources.values()] };
}
