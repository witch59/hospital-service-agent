import { readdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { Document } from "@langchain/core/documents";
import { parse } from "yaml";
import { z } from "zod";
import { config } from "../config.js";

export const serviceIntent = z.enum(["process_consultation", "wayfinding"]);
export type ServiceIntent = z.infer<typeof serviceIntent>;

const frontmatter = z.object({
  id: z.string().regex(/^KB-[A-Z]+-\d+$/),
  intent: serviceIntent,
  source_id: z.string().min(1),
  category: z.string().min(1),
  aliases: z.array(z.string()),
  keywords: z.array(z.string()),
});
type Metadata = z.infer<typeof frontmatter> & { source: string };

export async function loadServiceDocuments(root = config.knowledgeDir) {
  const directories = (await readdir(root, { withFileTypes: true }))
    .filter((entry) => entry.isDirectory() && /^0[1-5]_/.test(entry.name))
    .sort((left, right) => left.name.localeCompare(right.name));
  const files = (await Promise.all(directories.map(async ({ name: directory }) => {
    const entries = await readdir(join(root, directory), { withFileTypes: true });
    return entries
      .filter((entry) => entry.isFile() && /^KB-.*\.md$/i.test(entry.name))
      .map((entry) => ({ directory, name: entry.name }));
  }))).flat();
  const ids = new Set<string>();
  const documents: Document<Metadata>[] = [];
  for (const { directory, name } of files) {
    const source = `${directory}/${name}`;
    try {
      const content = (await readFile(join(root, source), "utf8")).replace(/^\uFEFF/, "").replace(/\r\n/g, "\n");
      const match = /^---\n([\s\S]+?)\n---\n([\s\S]+)$/.exec(content);
      if (!match) throw new Error("缺少 YAML front matter 或正文");
      const metadata = frontmatter.parse(parse(match[1]));
      const intent = directory.startsWith("05_") ? "wayfinding" : "process_consultation";
      if (metadata.intent !== intent || !name.startsWith(`${metadata.id}_`) || ids.has(metadata.id)) {
        throw new Error("意图与目录不符、文档编号与文件名不符或编号重复");
      }
      const body = match[2].split(/^## 相关文档\s*$/m, 1)[0].trim();
      if (!body) throw new Error("正文为空");
      ids.add(metadata.id);
      documents.push(new Document({ pageContent: body, metadata: { ...metadata, source } }));
    } catch (error) {
      throw new Error(`读取知识库文档 ${source} 失败`, { cause: error });
    }
  }
  if (!documents.length) throw new Error(`知识库没有可导入的服务文档：${root}`);
  return documents;
}

export function embeddingText(document: Document<Metadata>) {
  const { aliases, keywords } = document.metadata;
  return [document.pageContent, `常见问法：${aliases.join("、")}`, `关键词：${keywords.join("、")}`]
    .join("\n").normalize("NFKC");
}
