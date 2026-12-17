import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { createTicketApi } from "../src/tickets/http.js";
import { TicketStore } from "../src/tickets/store.js";

const staffToken = "test-staff-token";

async function serveTickets(path: string) {
  const store = new TicketStore(path);
  const ticketApi = createTicketApi(store, staffToken);
  const server = createServer((request, response) => {
    void ticketApi(request, response, request.url ?? "").catch(() => response.writeHead(500).end());
  });
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  const address = server.address();
  assert.ok(address && typeof address !== "string");
  return {
    request: async (route: string, method: string, body?: object, token?: string) => {
      const headers = new Headers();
      if (body) headers.set("Content-Type", "application/json");
      if (token) headers.set("Authorization", `Bearer ${token}`);
      const response = await fetch(`http://127.0.0.1:${address.port}${route}`, {
        method, headers, body: JSON.stringify(body),
      });
      return { status: response.status, data: await response.json() };
    },
    close: () => new Promise<void>((resolve, reject) => {
      server.close((error) => {
        store.close();
        if (error) reject(error);
        else resolve();
      });
    }),
  };
}

test("人工工单支持重复提交、并发接单和重启后查询处理结果", async (t) => {
  const directory = await mkdtemp(join(tmpdir(), "hospital-tickets-"));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const path = join(directory, "tickets.sqlite");
  const app = await serveTickets(path);
  const createInput = { idempotencyKey: randomUUID(), description: "已扣款，订单仍显示待缴费。" };
  const resolution = "请持缴费凭证到收费窗口核对订单。";
  let id: string;

  try {
    const submissions = await Promise.all([
      app.request("/api/tickets", "POST", createInput),
      app.request("/api/tickets", "POST", createInput),
    ]);
    assert.deepEqual(submissions.map(({ status }) => status).sort(), [200, 201]);
    id = submissions[0].data.ticket.id;
    assert.match(id, /^HD-[0-9A-F]{32}$/);
    assert.equal(submissions[1].data.ticket.id, id);
    assert.equal(submissions[0].data.ticket.status, "pending");
    assert.ok(!("description" in submissions[0].data.ticket));

    const conflicting = await app.request("/api/tickets", "POST", { ...createInput, description: "别的问题" });
    assert.equal(conflicting.status, 409);
    assert.equal(conflicting.data.ticket.id, id);
    const route = `/api/staff/tickets/${id}`;
    assert.equal((await app.request(route, "PATCH", { action: "resolve", resolution }, staffToken)).status, 409);

    const claims = await Promise.all([
      app.request(route, "PATCH", { action: "claim", assignee: "客服甲" }, staffToken),
      app.request(route, "PATCH", { action: "claim", assignee: "客服乙" }, staffToken),
    ]);
    assert.deepEqual(claims.map(({ status }) => status).sort(), [200, 409]);
    const winner = claims.find(({ status }) => status === 200)?.data.ticket.assignee;
    assert.equal(claims.find(({ status }) => status === 409)?.data.ticket.assignee, winner);

    const progress = await app.request("/api/tickets/lookup", "POST", { id: id.toLowerCase() });
    assert.equal(progress.data.ticket.status, "in_progress");
    assert.ok(!("assignee" in progress.data.ticket));
    const completed = await app.request(route, "PATCH", { action: "resolve", resolution }, staffToken);
    assert.equal(completed.status, 200);
    assert.equal(completed.data.ticket.status, "resolved");
    assert.equal((await app.request(route, "PATCH", { action: "resolve", resolution }, staffToken)).status, 200);
  } finally {
    await app.close();
  }

  const reopened = await serveTickets(path);
  try {
    const lookup = await reopened.request("/api/tickets/lookup", "POST", { id });
    assert.equal(lookup.data.ticket.status, "resolved");
    assert.equal(lookup.data.ticket.resolution, resolution);
    const list = await reopened.request("/api/staff/tickets", "GET", undefined, staffToken);
    assert.equal(list.data.tickets.length, 1);
    assert.equal(list.data.tickets[0].description, createInput.description);
    const retry = await reopened.request("/api/tickets", "POST", createInput);
    assert.equal(retry.status, 200);
    assert.equal(retry.data.ticket.id, id);
  } finally {
    await reopened.close();
  }
});

test("客服读写需要口令，未知工单和空说明返回明确错误", async (t) => {
  const directory = await mkdtemp(join(tmpdir(), "hospital-tickets-"));
  const app = await serveTickets(join(directory, "tickets.sqlite"));
  t.after(async () => {
    await app.close();
    await rm(directory, { recursive: true, force: true });
  });
  const id = `HD-${"0".repeat(32)}`;
  assert.equal((await app.request("/api/staff/tickets", "GET")).status, 401);
  assert.equal((await app.request(`/api/staff/tickets/${id}`, "PATCH", { action: "claim", assignee: "客服" }, "wrong")).status, 401);
  assert.equal((await app.request("/api/tickets/lookup", "POST", { id })).status, 404);
  assert.equal((await app.request("/api/tickets", "POST", { idempotencyKey: randomUUID(), description: "  " })).status, 400);
});
