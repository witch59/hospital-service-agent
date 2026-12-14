import { HumanMessage, SystemMessage } from "@langchain/core/messages";
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { z } from "zod";
import { serviceIntent } from "../knowledge/documents.js";
import { routingPrompt } from "./prompts.js";

const routeSchema = z.enum([...serviceIntent.options, "human_handoff", "out_of_scope"]);
export type Route = z.infer<typeof routeSchema>;
const routingLabelSchema = z.enum([...routeSchema.options, "emergency_guidance"]);

export async function routeQuestion(question: string, model: BaseChatModel): Promise<z.infer<typeof routingLabelSchema>> {
  const response = await model.invoke([new SystemMessage(routingPrompt), new HumanMessage(question)]);
  const parsed = routingLabelSchema.safeParse(response.text.trim());
  if (!parsed.success) throw new Error("聊天模型返回的问句分类无效");
  return parsed.data;
}
