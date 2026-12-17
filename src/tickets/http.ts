import { createHash, timingSafeEqual } from "node:crypto";
import type { IncomingMessage, ServerResponse } from "node:http";
import { z } from "zod";
import { readJson, sendJson } from "../http.js";
import type { Ticket, TicketStore } from "./store.js";

const ticketId = z.string().trim().toUpperCase().regex(/^HD-[0-9A-F]{32}$/, "请输入完整的工单号。");
const createInput = z.object({
  idempotencyKey: z.uuid().toLowerCase(),
  description: z.string().trim().min(1, "请填写需要人工协助的问题。").max(1000, "问题说明最多 1000 字。"),
});
const lookupInput = z.object({ id: ticketId });
const actionInput = z.discriminatedUnion("action", [
  z.object({ action: z.literal("claim"), assignee: z.string().trim().min(1, "请填写接单人名称。").max(40) }),
  z.object({ action: z.literal("resolve"), resolution: z.string().trim().min(1, "请填写处理结果。").max(1000) }),
]);

const notFound = { error: "没有查到该工单，请核对工单号。" };

function publicTicket({ id, status, createdAt, updatedAt, resolution }: Ticket) {
  return { id, status, createdAt, updatedAt, resolution };
}

async function readInput<T>(request: IncomingMessage, response: ServerResponse, schema: z.ZodType<T>) {
  const json = await readJson(request, response, 8192);
  if (!json) return;
  const input = schema.safeParse(json.body);
  if (input.success) return input.data;
  sendJson(response, 400, { error: input.error.issues[0]?.message ?? "请检查提交的工单信息。" });
}

export function createTicketApi(store: TicketStore, staffToken: string) {
  const digest = (value: string) => createHash("sha256").update(value).digest();
  const staffCredential = digest(`Bearer ${staffToken}`);

  return async function ticketApi(request: IncomingMessage, response: ServerResponse, path: string) {
    if (path === "/api/tickets" && request.method === "POST") {
      const input = await readInput(request, response, createInput);
      if (!input) return;
      const { ticket, created } = store.create(input.idempotencyKey, input.description);
      if (ticket.description !== input.description) {
        sendJson(response, 409, { error: "该次提交已有工单，已显示原工单进度。", ticket: publicTicket(ticket) });
        return;
      }
      sendJson(response, created ? 201 : 200, { ticket: publicTicket(ticket) });
      return;
    }

    if (path === "/api/tickets/lookup" && request.method === "POST") {
      const input = await readInput(request, response, lookupInput);
      if (!input) return;
      const ticket = store.find(input.id);
      if (ticket) sendJson(response, 200, { ticket: publicTicket(ticket) });
      else sendJson(response, 404, notFound);
      return;
    }

    if (path === "/api/staff/tickets" || path.startsWith("/api/staff/tickets/")) {
      if (!timingSafeEqual(digest(request.headers.authorization ?? ""), staffCredential)) {
        sendJson(response, 401, { error: "请输入有效的客服访问口令。" });
        return;
      }
      if (path === "/api/staff/tickets" && request.method === "GET") {
        sendJson(response, 200, { tickets: store.list() });
        return;
      }
      const match = /^\/api\/staff\/tickets\/([^/]+)$/.exec(path);
      if (match && request.method === "PATCH") {
        const id = ticketId.safeParse(match[1]);
        if (!id.success) {
          sendJson(response, 400, { error: "工单号格式不正确。" });
          return;
        }
        const input = await readInput(request, response, actionInput);
        if (!input) return;
        const changed = input.action === "claim" ? store.claim(id.data, input.assignee) : store.resolve(id.data, input.resolution);
        const ticket = changed ?? store.find(id.data);
        if (!ticket) {
          sendJson(response, 404, notFound);
          return;
        }
        const sameAction = input.action === "claim"
          ? ticket.status === "in_progress" && ticket.assignee === input.assignee
          : ticket.status === "resolved" && ticket.resolution === input.resolution;
        if (changed || sameAction) sendJson(response, 200, { ticket });
        else sendJson(response, 409, { error: "工单状态已变化，请刷新后再试。", ticket });
        return;
      }
    }

    sendJson(response, 404, { error: "页面或接口不存在。" });
  };
}
