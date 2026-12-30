// 用 Vite 打包交互脚本，将报告模板和互动页分别生成为独立文件。
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { build } from "vite";

const reference = read("reference.json");
// 单人报告只使用真人交叉验证汇总，互动页保留 v4 的两种数据来源。
function comparisons(explore) {
  const file = explore ? "pairs.json" : "origin-pairs.json";
  const values = JSON.stringify(JSON.parse(read("../src/percuss/viewer/" + file))).replaceAll("<", "\\u003c");
  return read("pairs.html")
    .replace("@@comparisons@@", values)
    .replaceAll("@@number@@", explore ? "图 2" : "图 4")
    .replace("@@columns@@", explore ? "<th>模拟</th><th>真人检验</th>" : "<th>交叉验证</th>")
    .replace("@@modes@@", explore ? '<div role="group" aria-label="比较数据来源"><button aria-pressed="true">真人检验</button><button aria-pressed="false">模拟</button></div>' : "")
    .replace("@@source@@", explore ? "真人和模拟数据均来自有部位记录的心跳。真人统计是在真人检验后才定的。" : "统计来自同一家医院有部位记录的病人。五次交叉验证中，只比较同一次分法、同一外折留出的两人，合并所有这样的人对计算，排对得一分，并列得半分。");
}

// 按 UTF-8 读取源码，换行与浏览器解析 HTML 后一致。
function read(file) {
  return readFileSync(file, "utf8").replaceAll("\r\n", "\n");
}

// 内容安全策略只允许本次构建的固定脚本和样式。
function digest(source) {
  return "sha256-" + createHash("sha256").update(source).digest("base64");
}

// 两个入口都内嵌三维组件。两页共用网格，逐拍数据从二进制表读取。
async function page(name, entry, template) {
  const output = "../src/percuss/viewer/" + name + ".html";
  const explore = name === "explore";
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
    pairs: comparisons(explore),
    script,
    style,
    codeHash: digest(script),
    styleHash: digest(style),
    reference,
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
