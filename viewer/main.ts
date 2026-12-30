// 把单人推断结果与离线参考数据连接到页面。用户输入只通过文本节点显示。
import { byId, names, percent, reference, text } from "./shared";
import { pairs } from "./pairs";
import { chart } from "./ecg";
import { heart } from "./heart";

// 报告只读取展示需要的字段，保留独立 JSON 中用于复算的其他信息。
interface Report {
  model: { name: string; sha256: Record<string, string> };
  record: {
    fs: number;
    duration: number;
    simulated: boolean;
    manual: boolean;
    warnings: string[];
    pvc: number;
    sinus: number | null;
    groups: { number: number; count: number; width: number; valid: boolean }[];
  };
  left: number;
  v2: { ratio: number; left: number };
  abstain: string | null;
  sites: Site[];
  outside: number;
  leads: { ms: number[]; pvc: number[][]; sinus: number[][] | null };
  matches: { site: string; correlation: number; wave: number[][] }[];
}

// 心脏和点图只展示十一类的条件概率。
interface Site {
  name: string;
  side: string;
  conditional: number | null;
  candidate: boolean;
}

const report: Report = JSON.parse(byId("report").textContent!);
const { record, leads } = report;

// 不下结论时只展示原因和概率。按真人检验采用的五成门槛比较方向。
function summary() {
  const seconds = Math.round(record.duration * 10) / 10;
  byId("metadata").textContent = `${record.fs} Hz　·　${seconds} 秒　·　十二导联`;
  byId("simulated").hidden = !record.simulated;
  for (const warning of record.warnings) {
    if (
      !warning.startsWith("候选名单假定") &&
      warning !== byId("calibration").textContent &&
      warning !== "这是模拟数据。" &&
      warning !== "仅供研究和教学，不能用于诊断。"
    ) {
      byId("warnings").append(text("p", warning));
    }
  }
  const left = report.left >= 0.5;
  const ruleLeft = report.v2.left >= 0.5;
  const disagree = left !== ruleLeft;
  const message = byId("decision");
  if (report.abstain) {
    message.className = "caution";
    message.append(text("strong", "不下结论"), text("span", report.abstain + "。"));
  } else {
    message.append(text("strong", `模型判断起点更可能在${left ? "左" : "右"}侧。`));
  }
  byId("view-only").hidden = !report.abstain;
  // 只有左右把握不足和正常判断可引用同一组真人检验统计。
  if (record.manual || record.sinus === null || (report.abstain && report.abstain !== "左右两侧的概率都低于八成")) {
    document.querySelectorAll<HTMLElement>(".accuracy").forEach((cell) => (cell.hidden = true));
  } else {
    if (disagree) message.append(text("span", "模型与 V2 规则的方向不一致。"));
    const group =
      Math.max(report.left, 1 - report.left) >= 0.8
        ? "不低于八成，真人检验中这组有 177 人，判对 173 人。"
        : "不到八成，真人检验里这样的有 57 人，判对 42 人。";
    byId("confidence").textContent =
      `这次模型对左右判断的把握${group}概率接近 0 或 100% 也不代表确定。`;
  }
  for (const [id, p] of [
    ["model", report.left],
    ["rule", report.v2.left],
  ] as const) {
    byId(id + "-left").textContent = percent(p);
  }
  byId("ratio").textContent = `V2 导联的向上峰占波形高低差的 ${percent(report.v2.ratio)}。`;
  byId("version").textContent = "模型 " + report.model.name + " 和文件校验值";
  for (const [file, hash] of Object.entries(report.model.sha256))
    byId("hashes").append(text("dt", file), text("dd", hash));
}

// 叠加展示两组心跳和全部分拍结果，改选示例不含用户文件名。
function beats() {
  // 组号从一开始，宽度沿用分拍结果。
  const width = (n: number) => record.groups[n - 1].width;
  byId("pvc-number").textContent =
    `早搏　第 ${record.pvc} 组（${record.manual ? "人工选择" : "自动选择"}）`;
  const title = byId("beat-title");
  if (record.sinus && leads.sinus) {
    title.textContent = `图 1　选中的早搏宽 ${width(record.pvc)} ms，正常心跳宽 ${width(record.sinus)} ms`;
    byId("sinus-number").textContent = `正常心跳　第 ${record.sinus} 组`;
  } else {
    title.textContent = "图 1　未找到正常心跳，模型只使用了早搏波形";
    byId("sinus-number").hidden = true;
    byId("traces").nextElementSibling!.textContent =
      "图 1　橙色粗线是本次记录中选中的早搏。横轴是时间（ms），0 是波形变化的能量中心。幅度已归一化，不能从图中读出毫伏值。";
  }
  chart(
    byId("traces"),
    leads.ms,
    leads.sinus ? [leads.pvc, leads.sinus] : [leads.pvc],
    "记录中的心跳",
  );
  for (const group of record.groups) {
    const row = document.createElement("tr");
    const purpose =
      group.number === record.pvc
        ? "室性早搏"
        : group.number === record.sinus
          ? "正常心跳"
          : group.valid
            ? "未选用"
            : "边界不可信";
    for (const value of [String(group.number), group.count + " 次", group.width + " ms", purpose])
      row.append(text("td", value));
    byId("groups").append(row);
  }
  byId("command").textContent =
    `percuss locate RECORD.csv --fs ${record.fs} --beat 编号 --out report.html`;
}

// JSON 按分块概率排列，页面按波形相似程度给副本排序。
function comparisons() {
  const container = byId("matches");
  container.append(text("h3", "模拟起点与相关系数"));
  const ranked = [...report.matches].sort((a, b) => b.correlation - a.correlation);
  byId("match-title").textContent =
    "图 3　概率前五个分块中与选中早搏最相似的模拟波形，相关系数为 " + ranked[0].correlation.toFixed(3);
  const options = ranked.map((match, i) => {
    const option = document.createElement("button");
    option.append(
      text("span", `${i + 1}. ${names[match.site]} ${match.site}`),
      text("strong", match.correlation.toFixed(3)),
    );
    option.onclick = () => {
      options.forEach((other) => other.setAttribute("aria-pressed", String(other === option)));
      chart(byId("overlay"), leads.ms, [leads.pvc, match.wave], "选中的早搏和模拟早搏叠加");
    };
    container.append(option);
    return option;
  });
  options[0]?.click();
}

// 只显示十一类条件概率，颜色和点位都取自同一份数组。
function locations() {
  const sites = report.sites
    .filter((s) => s.conditional !== null)
    .sort((a, b) => b.conditional! - a.conditional!);
  const count = sites.filter((s) => s.candidate).length;
  byId("site-title").textContent = `图 2　候选名单包含 ${count} 个部位`;
  byId("outside").textContent =
    `起点在这 11 个部位以外的概率为 ${percent(report.outside)}。这个概率未经检验。`;
  const map = heart(byId("map"), reference, "按 11 类内概率着色的参考心脏");
  const codes = Object.keys(names);
  const max = Math.ceil(sites[0].conditional! * 5) / 5;
  const values = codes.map((code) => {
    const p = sites.find((site) => site.name === code)?.conditional;
    return p == null ? -1 : p / max;
  });
  for (const id of ["prob-scale", "dot-axis"]) {
    const axis = id === "dot-axis" ? text("div", "") : byId(id);
    axis.classList.add("ticks");
    for (let j = 0; j <= 4; j++) axis.append(text("span", String(Math.round(max * 25 * j))));
    if (id === "dot-axis") {
      axis.id = id;
      byId("sites").append(axis);
    }
  }
  const buttons = sites.map((site) => {
    const button = text("button", "");
    const title = text("span", names[site.name]);
    title.append(text("small", " " + site.name));
    const track = text("span", "");
    track.className = "track";
    const dot = text("i", "");
    dot.style.left = (100 * site.conditional!) / max + "%";
    track.append(dot);
    button.append(title, track, text("span", percent(site.conditional!)));
    button.dataset.candidate = String(site.candidate);
    button.setAttribute(
      "aria-label",
      names[site.name] +
        " " +
        percent(site.conditional!) +
        (site.candidate ? "，候选" : "，未列入名单"),
    );
    button.setAttribute("aria-pressed", "false");
    button.onclick = () => {
      buttons.forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
      byId("selection").textContent =
        names[site.name] +
        "（" +
        site.side +
        "侧），11 类内概率 " +
        percent(site.conditional!) +
        "。";
      map?.select(values, codes.indexOf(site.name));
    };
    byId("sites").append(button);
    return button;
  });
  map?.select(values, -1);
}

summary();
beats();
locations();
pairs(report.sites.filter((s) => s.candidate).map((s) => s.name));
comparisons();
