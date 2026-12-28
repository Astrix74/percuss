// 用 Vite 打包交互脚本，将报告模板和互动页分别生成为独立文件。
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { build } from "vite";

const reference = read("reference.json");
const comparisons = JSON.stringify(JSON.parse(read("../src/percuss/viewer/pairs.json"))).replaceAll(
  "<",
  "\\u003c",
);
const pairs = read("pairs.html").replace("@@comparisons@@", comparisons);

// 按 UTF-8 读取源码，换行与浏览器解析 HTML 后一致。
function read(file) {
  return readFileSync(file, "utf8").replaceAll("\r\n", "\n");
}

// 内容安全策略只允许本次构建的固定脚本和样式。
function digest(source) {
  return "sha256-" + createHash("sha256").update(source).digest("base64");
}

// 两个入口都内嵌三维组件。互动页只保留网格，逐拍数据从二进制表读取。
async function page(name, entry, template) {
  const output = "../src/percuss/viewer/" + name + ".html";
  const explore = name === "explore";
  const { positions, triangles, labels, valves } = JSON.parse(reference);
  const [bundle] = await build({
    publicDir: false,
    build: {
      lib: { entry, formats: ["iife"], name: "Percuss" },
      write: false,
      target: "es2022",
    },
  });
  if (bundle.output.length !== 1) throw Error("报告不能引用额外文件。");
  const script = bundle.output[0].code.replace(/<\/script/gi, "<\\/script");
  const style = read("style.css") + read("pairs.css") + (explore ? read("explore.css") : "");
  const fields = {
    pairs,
    script,
    style,
    codeHash: digest(script),
    styleHash: digest(style),
    reference: explore ? JSON.stringify({ positions, triangles, labels, valves }) : reference,
    data: explore ? readFileSync("explore.bin").toString("base64") : "",
    license: read("node_modules/three/LICENSE"),
  };
  const html = read(template).replace(/@@(\w+)@@/g, (_, key) => {
    if (!Object.hasOwn(fields, key)) throw Error("模板中有未知字段。");
    return fields[key];
  });
  if (process.argv.includes("--check")) {
    if (readFileSync(output).compare(Buffer.from(html)) !== 0) {
      throw Error(`${name}.html 与源码不一致，请运行 pnpm build 并提交生成的模板。`);
    }
    console.log(`${name}.html 与重新构建的结果逐字节一致。`);
  } else {
    writeFileSync(output, html);
  }
}

await page("report", "main.ts", "index.html");
await page("explore", "explore.ts", "explore.html");
