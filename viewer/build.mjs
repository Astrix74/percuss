// 用 Vite 打包交互脚本，把固定样式和平均心脏数据写进同一个离线模板。
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { build } from "vite";

const output = "../src/percuss/viewer/report.html";

// 按 UTF-8 读取源码，换行与浏览器解析 HTML 后一致。
function read(file) {
  return readFileSync(file, "utf8").replaceAll("\r\n", "\n");
}

// 内容安全策略只允许本次构建的固定脚本和样式。
function digest(source) {
  return "sha256-" + createHash("sha256").update(source).digest("base64");
}

const [bundle] = await build({
  publicDir: false,
  build: {
    lib: { entry: "main.ts", formats: ["iife"], name: "Percuss" },
    write: false,
    target: "es2022",
  },
});
if (bundle.output.length !== 1) throw Error("报告不能引用额外文件。");
const script = bundle.output[0].code.replace(/<\/script/gi, "<\\/script");
const style = read("style.css");
const fields = {
  script,
  style,
  codeHash: digest(script),
  styleHash: digest(style),
  reference: read("reference.json"),
  license: read("node_modules/three/LICENSE"),
};
const html = read("index.html").replace(/@@(\w+)@@/g, (_, key) => {
  if (!Object.hasOwn(fields, key)) throw Error("模板中有未知字段。");
  return fields[key];
});
if (process.argv.includes("--check")) {
  if (readFileSync(output).compare(Buffer.from(html)) !== 0) {
    throw Error("离线模板与源码不一致，请运行 pnpm build 并提交生成的模板。");
  }
  console.log("离线模板与重新构建的结果逐字节一致。");
} else {
  writeFileSync(output, html);
}
