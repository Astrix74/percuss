// 在单人报告和互动页分别显示各自的部位比较，名单只影响标记和默认选中项。
import { byId, names, text } from "./shared";

// 由浅至深，五个百分点一档。
const blues = [
  "#f4f8fe",
  "#e2efff",
  "#cde2fb",
  "#b1d2fc",
  "#8dbbef",
  "#6da7ec",
  "#326bb0",
  "#255e9f",
  "#164887",
  "#0d366b",
];

// 每行只保留两个部位及排序正确率，区间只用于真人。
interface Pair {
  a: string;
  b: string;
  real: number;
  simulated?: number;
  low: number;
  high: number;
}

// 部位顺序由生成脚本按人数筛选，表头和键盘导航沿用同一顺序。
interface Comparison {
  sites: string[];
  people: Record<string, number>;
  groups: { name: string; count: number; real: number | null; simulated?: number | null }[];
  pairs: Pair[];
}

// 每个部位只有十几到几十人，百分数取整，不写出更高的精度。
function rate(value: number | null) {
  if (value === null) return "—";
  return Math.round(100 * value) + "%";
}

// 只有真人区间的下端严格高于一半，才有把握说能分开。
function verdict(row: Pair) {
  return row.low > 0.5 ? "看得出能分开" : "没有看出能分开";
}

// 建立下三角表。切换数据来源时仍显示同一对的详细比较。
export function pairs(candidates?: string[]) {
  const data: Comparison = JSON.parse(byId("pair-data").textContent!);
  const source = candidates ? "交叉验证" : "真人检验";
  const chosen = new Set(candidates);
  const listed = data.pairs.filter((row) => chosen.has(row.a) && chosen.has(row.b));
  if (candidates) {
    const message = byId("pair-candidates");
    const uncertain = listed.filter((row) => row.low <= 0.5).length;
    message.hidden = false;
    message.textContent = `● 标出当前候选名单中的部位。名单内有 ${listed.length} 对做过真人比较，其中 ${uncertain} 对没有看出能分开。`;
  }
  const groupTable = byId<HTMLTableElement>("pair-groups").tBodies[0];
  for (const group of data.groups) {
    const tr = groupTable.insertRow();
    const th = text("th", group.name);
    th.scope = "row";
    tr.append(
      th,
      text("td", String(group.count)),
      ...(group.simulated === undefined ? [] : [text("td", rate(group.simulated))]),
      text("td", rate(group.real)),
    );
  }
  const table = byId<HTMLTableElement>("pair-grid");
  const buttons = new Map<Pair, HTMLButtonElement>();
  const modes = byId("pairs").querySelectorAll<HTMLButtonElement>(".pair-tools button");

  // 记号同时用于表内和人数不足的部位，不依赖颜色。
  function label(site: string) {
    return (chosen.has(site) ? "● " : "") + names[site];
  }

  // 只有互动页补充模拟结果，证据按真人区间判断。
  function select(row: Pair) {
    buttons.forEach((button, item) => button.setAttribute("aria-pressed", String(item === row)));
    const title = text("strong", `${names[row.a]}与${names[row.b]}`);
    byId("pair-detail").replaceChildren(
      title,
      text(
        "p",
        `${source}为 ${rate(row.real)}，95% 区间为 ${rate(row.low)} 至 ${rate(row.high)}，${verdict(row)}。` +
          (row.simulated === undefined ? "" : `模拟为 ${rate(row.simulated)}。`),
      ),
    );
  }

  // 方向键只移到有数据的相邻格，Tab 也可按行浏览全部点对。
  function move(event: KeyboardEvent, i: number, j: number) {
    const step: Record<string, number[]> = {
      ArrowUp: [-1, 0],
      ArrowDown: [1, 0],
      ArrowLeft: [0, -1],
      ArrowRight: [0, 1],
    };
    if (!Object.hasOwn(step, event.key)) return;
    event.preventDefault();
    const [di, dj] = step[event.key];
    table.tBodies[0].rows
      .item(i + di)
      ?.cells.item(j + dj + 1)
      ?.querySelector("button")
      ?.focus();
  }

  data.sites.forEach((site, i) => {
    const col = text("th", String(i + 1));
    col.scope = "col";
    col.title = names[site];
    const tr = table.tBodies[0].insertRow();
    const header = text("th", `${i + 1} ${label(site)}`);
    header.scope = "row";
    if (chosen.has(site)) {
      header.classList.add("listed");
      col.classList.add("listed");
    }
    table.tHead!.rows[0].append(col);
    tr.append(header);
    for (let j = 0; j < i; j++) {
      const row = data.pairs.find((r) => r.a === data.sites[j] && r.b === site)!;
      const button = text("button", "");
      button.onclick = button.onfocus = () => select(row);
      button.onkeydown = (event) => move(event, i, j);
      buttons.set(row, button);
      tr.insertCell().append(button);
    }
  });

  // 颜色帮助扫读，所有数字也写入可见文字和按钮的无障碍名称。
  function show(key: "real" | "simulated") {
    modes.forEach((button, i) =>
      button.setAttribute("aria-pressed", String((i === 0) === (key === "real"))),
    );
    buttons.forEach((button, row) => {
      const value = row[key];
      if (value === undefined) throw Error("没有这一项比较数据。");
      button.textContent = rate(value);
      const blank = key === "real" && row.low <= 0.5 && row.high >= 0.5;
      const shade = Math.min(9, Math.max(0, Math.floor((value - 0.5) * 20)));
      button.style.backgroundColor = blank ? "white" : blues[shade];
      button.style.color = !blank && shade >= 6 ? "white" : "#101010";
      button.setAttribute(
        "aria-label",
        `${names[row.a]}与${names[row.b]}，${key === "real" ? source : "模拟"} ${rate(value)}`,
      );
    });
  }
  if (modes.length) {
    modes[0].onclick = () => show("real");
    modes[1].onclick = () => show("simulated");
  }
  show("real");
  if (buttons.size) select(listed[0] ?? data.pairs[0]);
  const small = Object.entries(data.people)
    .filter(([, count]) => count < 10)
    .map(([site, count]) => `${label(site)} ${count} 人`);
  byId("pair-small").textContent = small.length
    ? `${small.join("、")}。这些部位都不足 10 人，没有统计。`
    : "";
}
