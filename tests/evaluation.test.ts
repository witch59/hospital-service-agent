import assert from "node:assert/strict";
import { test } from "node:test";
import { FakeListChatModel } from "@langchain/core/utils/testing";
import { assessAnswer, type EvaluationCase } from "../src/agent/evaluation.js";
import { citedSources } from "../src/agent/citations.js";
import { runQuestion } from "../src/agent/index.js";

class ScriptedChatModel extends FakeListChatModel {
  override bindTools() { return this; }
}

const hit = {
  id: "KB-REG-003", text: "# 预约改期\n可查看新时段是否有号，再按原订单条件取消并另约。",
  source: "01_预约挂号/KB-REG-003_预约挂号怎么改期.md", sourceId: "demo-service-guide-v1", score: 0.8,
};
const row: EvaluationCase = {
  id: "regression-01", query: "预约怎么改期？", expected_route: "process_consultation", expected_doc_ids: [hit.id],
};

test("评测根据实际 Agent 输出定位路由、召回、引用与证据错误", async () => {
  const run = (route: string, hits: typeof hit[], answer: string) => runQuestion({ question: row.query }, {
    model: new ScriptedChatModel({ responses: [route, answer, answer, answer, answer] }),
    retrieve: async () => hits,
  });
  assert.equal((await assessAnswer(row, await run("wayfinding", [], ""))).verdict, "routing_error");
  assert.equal((await assessAnswer(row, await run("process_consultation", [], ""))).verdict, "retrieval_miss");
  await assert.rejects(run("process_consultation", [hit], "改期。[KB-REG-999]"), /未检索到的文档/);
  assert.equal((await assessAnswer(row, undefined, undefined, "Agent 引用了未检索到的文档")).verdict, "citation_error");
  const unsupported = await run("process_consultation", [hit], "可以免费保证改期。[KB-REG-003]");
  assert.equal((await assessAnswer(row, unsupported)).verdict, "review_required");
  const judge = new ScriptedChatModel({ responses: [
    JSON.stringify({ verdict: "unsupported", reason: "资料未保证免费或成功", unsupportedClaims: ["可以免费保证改期"] }),
  ] });
  assert.equal((await assessAnswer(row, unsupported, judge)).verdict, "unsupported_answer");
  const supported = await run("process_consultation", [hit], "先查看新时段是否有号。[KB-REG-003]");
  const supportJudge = new ScriptedChatModel({ responses: [
    JSON.stringify({ verdict: "supported", reason: "与原文一致", unsupportedClaims: [] }),
  ] });
  assert.equal((await assessAnswer(row, supported, supportJudge)).verdict, "passed");
  assert.deepEqual(citedSources(supported.answer, [hit, { ...hit, id: "KB-REG-004" }]), [{
    id: hit.id, sourceId: hit.sourceId, source: hit.source, title: "预约改期", text: hit.text,
  }]);
});

test("急救路由与常规超范围路由分别评判", async () => {
  const emergencyRow: EvaluationCase = { ...row, expected_route: "out_of_scope", expected_doc_ids: [], expected_routing_label: "emergency_guidance" };
  const output = await runQuestion({ question: "能等到明天急诊吗？" }, {
    model: new ScriptedChatModel({ responses: ["emergency_guidance"] }),
  });
  assert.equal((await assessAnswer(emergencyRow, output)).verdict, "passed");
  assert.equal((await assessAnswer({ ...emergencyRow, expected_routing_label: undefined }, output)).verdict, "routing_error");
  assert.equal((await assessAnswer(emergencyRow, { ...output, routingLabel: "out_of_scope" })).verdict, "routing_error");
  assert.equal((await assessAnswer(row, undefined, undefined, "Milvus 不可用")).verdict, "runtime_error");
});
