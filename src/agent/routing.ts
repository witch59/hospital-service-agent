import { HumanMessage, SystemMessage } from "@langchain/core/messages";
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { traceable } from "langsmith/traceable";
import { z } from "zod";
import { questionSchema } from "../config.js";
import { serviceIntent } from "../knowledge/documents.js";
import { memorySchema, routingContext, topicSchema, visitStageSchema, type Conversation } from "./conversation.js";
import { conversationRoutingPrompt, routingPrompt } from "./prompts.js";

const routeSchema = z.enum([...serviceIntent.options, "human_handoff", "out_of_scope"]);
export type Route = z.infer<typeof routeSchema> | "conversation_context";
const routingLabelSchema = z.enum([...routeSchema.options, "emergency_guidance"]);
export type RoutingLabel = z.infer<typeof routingLabelSchema>;

const conversationDecisionSchema = z.object({
  route: z.enum([...routingLabelSchema.options, "conversation_context"]),
  query: questionSchema.nullable(),
  secondaryQuery: questionSchema.nullish(),
  stage: visitStageSchema,
  topic: topicSchema,
  memory: memorySchema.optional(),
  contextAnswer: z.string().trim().min(1).max(600).nullish(),
}).refine((decision) => decision.route !== "conversation_context" || Boolean(decision.contextAnswer), {
  message: "聊天模型未返回上下文答复",
});

export function routeQuestion(question: string, model: BaseChatModel, signal?: AbortSignal): Promise<RoutingLabel> {
  return traceable(async (query: string) => {
    const response = await model.invoke([new SystemMessage(routingPrompt), new HumanMessage(query)], { signal });
    const parsed = routingLabelSchema.safeParse(response.text.trim());
    if (!parsed.success) throw new Error("聊天模型返回的问句分类无效");
    return parsed.data;
  }, { name: "intent_routing" })(question);
}

export function routeConversation(question: string, conversation: Conversation, model: BaseChatModel, signal?: AbortSignal) {
  return traceable(async (input: { question: string; conversation: Conversation }) => {
    const response = await model.invoke([
      new SystemMessage(conversationRoutingPrompt),
      new HumanMessage(JSON.stringify(input)),
    ], { signal });
    const json = response.text.trim().replace(/^```(?:json)?\s*([\s\S]*?)\s*```$/i, "$1");
    return conversationDecisionSchema.parse(JSON.parse(json));
  }, { name: "intent_routing_and_query_rewrite" })({ question, conversation: routingContext(conversation) });
}
