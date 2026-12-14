import assert from "node:assert/strict";
import { test } from "node:test";
import { ToolMessage } from "@langchain/core/messages";
import { FakeListChatModel } from "@langchain/core/utils/testing";
import { askQuestion } from "../src/agent/index.js";
import { loadServiceDocuments } from "../src/knowledge/documents.js";

class ScriptedChatModel extends FakeListChatModel {
  override bindTools() {
    return this;
  }
}

test("读取医院服务文档并保留引用和意图", async () => {
  const documents = await loadServiceDocuments();
  assert.equal(documents.length, 58);
  const pharmacy = documents.find((document) => document.metadata.id === "KB-NAV-010");
  assert.ok(pharmacy);
  assert.equal(pharmacy.metadata.intent, "wayfinding");
  assert.equal(pharmacy.metadata.source_id, "demo-outpatient-directory-v1");
});

test("服务问答先按意图检索，再把资料交给 Agent", async () => {
  const hit = {
    id: "KB-REG-001",
    text: "通过医院公示的预约入口办理。",
    source: "01_预约挂号/KB-REG-001_如何预约挂号.md",
    sourceId: "demo-service-guide-v1",
    score: 0.84,
  };
  let seenContext = false;
  const model = new ScriptedChatModel({
    responses: ["process_consultation", "通过医院公示的预约入口办理。[KB-REG-001]"],
    callbacks: [{
      handleChatModelStart(_model, batches) {
        const context = batches.flat().find((message) => ToolMessage.isInstance(message));
        if (context) seenContext = String(context.content).includes(hit.text);
      },
    }],
  });
  const result = await askQuestion("第一次来怎么挂号？", {
    model,
    retrieve: async (question, intent) => {
      assert.equal(question, "第一次来怎么挂号？");
      assert.equal(intent, "process_consultation");
      return [hit];
    },
  });
  assert.equal(result.route, "process_consultation");
  assert.ok(seenContext);
  assert.match(result.answer, /\[KB-REG-001\]/);
  assert.deepEqual(result.sources, [hit]);
});

test("test-36 等到明早就医的急症咨询直接给出急救联络指引", async () => {
  const result = await askQuestion("老人半小时前说话开始含糊，我看到普通门诊明天有号，想请你判断能不能等到明早再去。", {
    model: new ScriptedChatModel({ responses: ["emergency_guidance"] }),
    retrieve: async () => assert.fail("急救联络指引无需检索服务文档"),
  });
  assert.equal(result.route, "out_of_scope");
  assert.match(result.answer, /^请立即联系当地急救服务/);
  assert.match(result.answer, /在中国大陆可拨打 120/);
  assert.match(result.answer, /已在院内请立即向现场医护人员求助/);
  assert.deepEqual(result.sources, []);
});

for (const [query, route, phrase] of [
  ["转人工协助核对扣费", "human_handoff", /工作人员/],
  ["报告从哪里下载，也帮我判断是不是癌症", "out_of_scope", /医疗专业人员/],
] as const) {
  test(`${route} 直接给出办理引导`, async () => {
    const result = await askQuestion(query, {
      model: new ScriptedChatModel({ responses: [route] }),
      retrieve: async () => assert.fail("该问题无需检索服务文档"),
    });
    assert.equal(result.route, route);
    assert.match(result.answer, phrase);
    assert.deepEqual(result.sources, []);
  });
}
