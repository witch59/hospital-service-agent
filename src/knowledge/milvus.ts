import { DataType, MilvusClient, type ResStatus } from "@zilliz/milvus2-sdk-node";
import { config } from "../config.js";

let client: MilvusClient | undefined;
let loading: Promise<MilvusClient> | undefined;

export const target = { db_name: config.database, collection_name: config.collection };
const indexName = "embedding_cosine";
const textFields = { id: 64, text: 65535, source: 2048, source_id: 256, intent: 64, model: 256 };

export function getMilvus() {
  client ??= new MilvusClient({
    address: config.milvusAddress,
    token: config.milvusToken,
    timeout: 15_000,
  });
  return client;
}

export function closeMilvus() {
  loading = undefined;
  client?.closeConnection();
  client = undefined;
}

export function loadSearchCollection() {
  if (!loading) {
    const db = getMilvus();
    loading = (async () => {
      const exists = await db.hasCollection(target);
      checkStatus(exists.status, "检查医院知识库");
      if (!exists.value) throw new Error("医院知识库集合不存在，请先运行 pnpm rag:ingest");
      checkStatus(await db.loadCollectionSync(target), "加载医院知识库");
      return db;
    })();
    const current = loading;
    current.catch(() => {
      if (loading === current) loading = undefined;
    });
  }
  return loading;
}

export function invalidateSearchCollection(db: MilvusClient) {
  if (client === db) loading = undefined;
}

export function checkStatus(status: ResStatus, action: string) {
  if ((status.code !== undefined && status.code !== 0)
    || !["Success", 0, "0"].includes(status.error_code)) {
    throw new Error(`${action}失败：${status.reason || status.error_code}`);
  }
}

export async function ensureCollection() {
  const milvus = getMilvus();
  const databases = await milvus.listDatabases();
  checkStatus(databases.status, "列出数据库");
  if (!databases.db_names.includes(target.db_name)) {
    checkStatus(await milvus.createDatabase({ db_name: target.db_name }), "创建数据库");
  }

  const exists = await milvus.hasCollection(target);
  checkStatus(exists.status, "检查集合");
  if (!exists.value) {
    checkStatus(await milvus.createCollection({
      ...target,
      enable_dynamic_field: false,
      fields: [
        ...Object.entries(textFields).map(([name, max_length]) => ({
          name, data_type: DataType.VarChar, max_length, is_primary_key: name === "id", autoID: false,
        })),
        { name: "embedding", data_type: DataType.FloatVector, dim: config.embeddingDimension },
      ],
    }), "创建医院知识库集合");
  }

  const description = await milvus.describeCollection(target);
  checkStatus(description.status, "验证集合结构");
  const fields = description.schema.fields;
  const vector = fields.find((field) => field.name === "embedding" && field.data_type === "FloatVector");
  const dimension = Number(vector?.type_params.find((param) => param.key === "dim")?.value);
  const primary = fields.find((field) => field.is_primary_key);
  if (dimension !== config.embeddingDimension || primary?.name !== "id" || primary.autoID
    || description.schema.autoID
    || Object.keys(textFields).some((name) => !fields.some((field) => field.name === name && field.data_type === "VarChar"))) {
    throw new Error(`集合 ${target.db_name}.${target.collection_name} 的结构与医院知识库不兼容，请设置新的 HOSPITAL_COLLECTION_NAME`);
  }
  checkStatus(await milvus.createIndex({
    ...target,
    field_name: "embedding",
    index_name: indexName,
    index_type: "AUTOINDEX",
    metric_type: "COSINE",
  }), "创建向量索引");
}
