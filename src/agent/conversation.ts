import { z } from "zod";
import { questionSchema } from "../config.js";

const historyLimit = 24;
const historyCharacters = 24_000;
const answerLimit = 1600;

export const visitStageSchema = z.enum([
  "unknown", "registration", "arrival", "consultation", "payment",
  "examination", "reports", "follow_up", "admission", "discharge",
]);
export const topicSchema = z.string().trim().min(1).max(160).nullable();
export const memorySchema = z.string().trim().max(2400);

const turnSchema = z.object({ question: questionSchema, answer: z.string().min(1).max(answerLimit) });

function turnLength({ question, answer }: z.infer<typeof turnSchema>) {
  return question.length + answer.length;
}

export const conversationSchema = z.object({
  stage: visitStageSchema.default("unknown"),
  topic: topicSchema.default(null),
  memory: memorySchema.optional(),
  turns: z.array(turnSchema).max(historyLimit)
    .refine((turns) => turns.reduce((sum, turn) => sum + turnLength(turn), 0) <= historyCharacters, "会话上下文过长")
    .default([]),
});

export type Conversation = z.infer<typeof conversationSchema>;

export const emptyConversation = conversationSchema.parse({});

export function routingContext(conversation: Conversation): Conversation {
  // Saved conversations without a summary need one pass to recover older user facts.
  if (conversation.memory === undefined) return conversation;
  const turns = conversation.turns.slice(-4);
  return { ...conversation, turns: turns.map((turn, index) => ({
    ...turn,
    answer: index < turns.length - 1 && turn.answer.length > 800 ? `${turn.answer.slice(0, 799)}…` : turn.answer,
  })) };
}

export function appendTurn(
  conversation: Conversation,
  question: string,
  answer: string,
): Conversation {
  const excerpt = answer.length > answerLimit ? `${answer.slice(0, answerLimit - 1)}…` : answer;
  const turns = [...conversation.turns, { question, answer: excerpt }].slice(-historyLimit);
  let size = turns.reduce((sum, turn) => sum + turnLength(turn), 0);
  while (size > historyCharacters) {
    size -= turnLength(turns.shift()!);
  }
  return { ...conversation, turns };
}
