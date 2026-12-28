// 把单人推断结果与离线参考数据连接到页面。用户输入只通过文本节点显示。
import { chart } from "./ecg";
import { heart, type Reference } from "./heart";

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
  leads: { names: string[]; ms: number[]; pvc: number[][]; sinus: number[][] | null };
  matches: { site: string; correlation: number; wave: number[][] }[];
}

// 整体概率用于心脏配色，条件概率只用于终考的十一类。
interface Site {
  name: string;
  side: string;
  probability: number;
  conditional: number | null;
  candidate: boolean;
}

const names: Record<string, string> = {
  LCC: "左冠窦",
  RCC: "右冠窦",
  "LCC-RCC": "左右冠窦交界",
  NCC: "无冠窦",
  AMC: "主动脉瓣与二尖瓣连接处",
  Summit: "左室顶部",
  AC: "肺动脉瓣前窦",
  LC: "肺动脉瓣左窦",
  RC: "肺动脉瓣右窦",
  AnteriorSeptal: "右室流出道前间隔",
  PosteriorSeptal: "右室流出道后间隔",
  FreeWall: "右室流出道游离壁",
  RVOTOther: "右室流出道其他",
  LV: "左室其余位置",
  RV: "右室其余位置",
};

// 模板中每个交互区域只有一个固定入口。
function byId<T extends HTMLElement = HTMLElement>(id: string): T {
  return document.getElementById(id) as T;
}

// 生成仅含文本的标签，禁止把报告字段解释为 HTML。
function text<K extends keyof HTMLElementTagNameMap>(tag: K, value: string) {
  const item = document.createElement(tag);
  item.textContent = value;
  return item;
}

// 避免把极小或极大的概率写成绝对不可能或一定发生。
function percent(p: number) {
  if (p > 0 && p < 0.001) return "<0.1%";
  if (p < 1 && p > 0.999) return ">99.9%";
  return (100 * p).toFixed(1) + "%";
}

const report: Report = JSON.parse(byId("report").textContent!);
const reference: Reference = JSON.parse(byId("reference").textContent!);
const { record, leads } = report;

// 不下结论时只展示原因和概率。按终考采用的五成门槛比较方向。
function summary() {
  const seconds = Math.round(record.duration * 10) / 10;
  byId("metadata").textContent = `${record.fs} Hz　·　${seconds} 秒　·　十二导联`;
  byId("simulated").hidden = !record.simulated;
  for (const warning of record.warnings) {
    if (warning !== "这是模拟数据。" && warning !== "仅供研究和教学，不能用于诊断。") {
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
  // 只有左右把握不足和正常判断可引用同一组终考统计。
  if (report.abstain && report.abstain !== "左右两侧的概率都低于八成") {
    byId("accuracy").hidden = true;
  } else {
    if (disagree) message.append(text("span", "模型与 V2 规则的方向不一致。"));
    const group = Math.max(report.left, 1 - report.left) >= 0.8
      ? "不低于八成，终考里这样的有 177 人，判对 173 人。"
      : "不到八成，终考里这样的有 57 人，判对 42 人。";
    byId("confidence").textContent = `这次模型对左右判断的把握${group}概率接近 0 或 100% 也不代表确定。`;
  }
  for (const [id, p] of [
    ["model", report.left],
    ["rule", report.v2.left],
  ] as const) {
    byId(id + "-left").textContent = percent(p);
    byId<HTMLMeterElement>(id + "-meter").value = p;
  }
  byId("ratio").textContent = `V2 导联的向上峰占波形高低差的 ${percent(report.v2.ratio)}。`;
  byId("version").textContent = "模型 " + report.model.name + " 和文件校验值";
  for (const [file, hash] of Object.entries(report.model.sha256))
    byId("hashes").append(text("dt", file), text("dd", hash));
}

// 并排展示两组心跳和全部分拍结果，改选示例不含用户文件名。
function beats() {
  byId("pvc-number").textContent =
    `第 ${record.pvc} 组 · ${record.manual ? "人工选择" : "自动选择"}`;
  chart(byId("pvc-chart"), leads.names, leads.ms, [leads.pvc], "室性早搏八导联");
  if (leads.sinus) {
    byId("sinus-number").textContent = `第 ${record.sinus} 组`;
    chart(byId("sinus-chart"), leads.names, leads.ms, [leads.sinus], "正常心跳八导联", true);
  } else {
    byId("sinus-chart").textContent = "未找到正常心跳，模型只使用了早搏波形。";
  }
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
  const options = ranked.map((match, i) => {
    const option = document.createElement("button");
    option.append(
      text("span", `${i + 1}. ${names[match.site]} ${match.site}`),
      text("strong", match.correlation.toFixed(3)),
    );
    option.onclick = () => {
      options.forEach((other) => other.setAttribute("aria-pressed", String(other === option)));
      chart(
        byId("overlay"),
        leads.names,
        leads.ms,
        [leads.pvc, match.wave],
        "选中的早搏和模拟早搏叠加",
      );
    };
    container.append(option);
    return option;
  });
  options[0]?.click();
}

// 当前部位同时决定名单、概率图、激动动画及其对应的模拟心电图。
function locations() {
  byId("outside").textContent =
    `起点在这 11 个部位以外的概率为 ${percent(report.outside)}。这个概率未经检验。`;
  const map = heart(byId("map"), reference, "按部位整体概率着色的参考心脏");
  const spread = heart(byId("spread"), reference, "心肌激动范围");
  const selector = byId<HTMLSelectElement>("origin");
  const slider = byId<HTMLInputElement>("time");
  const play = byId<HTMLButtonElement>("play");
  const buttons = new Map<string, HTMLButtonElement>();
  const probabilities = reference.cases.map(
    (sim) => report.sites.find((s) => s.name === sim.name)!.probability,
  );
  let current = reference.cases[0];
  let cursor: (time: number) => void;
  let frame: number | null = null;

  // 只在单击播放后逐帧前进，暂停或切换部位时取消上一帧。
  function pause() {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    play.textContent = "播放";
  }
  // 滑块、时钟、心电图和心脏在同一帧使用相同的毫秒数。
  function seek(ms: number) {
    slider.value = String(ms);
    byId("clock").textContent = ms + " ms";
    cursor(ms);
    spread?.frame(current, ms);
  }
  slider.oninput = () => {
    pause();
    seek(slider.valueAsNumber);
  };
  play.onclick = () => {
    if (frame !== null) {
      pause();
      return;
    }
    const end = Number(slider.max);
    if (slider.valueAsNumber === end) seek(0);
    const start = performance.now(),
      offset = slider.valueAsNumber;
    play.textContent = "暂停";
    // 慢放二十倍，给读者时间观察传播过程。
    function advance(now: number) {
      const time = Math.min(end, offset + Math.max(0, Math.floor((now - start) / 20)));
      seek(time);
      if (time === end) pause();
      else frame = requestAnimationFrame(advance);
    }
    frame = requestAnimationFrame(advance);
  };

  // 选中部位后从起搏时刻重新开始，保持暂停。
  function select(name: string) {
    pause();
    current = reference.cases.find((c) => c.name === name)!;
    selector.value = name;
    buttons.forEach((button, key) => button.setAttribute("aria-pressed", String(key === name)));
    const site = report.sites.find((s) => s.name === name)!;
    const within =
      site.conditional === null ? "未纳入 11 类评分" : `11 类内概率 ${percent(site.conditional)}`;
    byId("selection").replaceChildren(
      text("strong", names[name] + " " + name),
      text("span", `${site.side}侧 · ${within} · 整体概率 ${percent(site.probability)}`),
    );
    map?.select(current, probabilities);
    const times = current.wave[0].map((_, i) => i);
    cursor = chart(
      byId("timeline"),
      reference.leads,
      times,
      [current.wave],
      names[name] + "的模拟八导联",
    );
    slider.max = String(times.length - 1);
    seek(0);
  }
  selector.onchange = () => select(selector.value);
  const included = report.sites
    .filter((s) => s.conditional !== null)
    .sort((a, b) => b.conditional! - a.conditional!);
  const groups: [string, Site[]][] = [
    ["候选名单", included.filter((s) => s.candidate)],
    ["未列入名单", included.filter((s) => !s.candidate)],
    ["其余四类", report.sites.filter((s) => s.conditional === null)],
  ];
  for (const [label, sites] of groups) {
    const heading = text("h3", label);
    heading.append(text("span", label === "其余四类" ? "整体概率" : "11 类内概率"));
    byId("sites").append(heading);
    for (const site of sites) {
      const button = document.createElement("button");
      const title = text("span", names[site.name]);
      title.append(text("small", " " + site.name));
      button.append(title, text("strong", percent(site.conditional ?? site.probability)));
      button.onclick = () => select(site.name);
      buttons.set(site.name, button);
      byId("sites").append(button);
      selector.add(new Option(names[site.name] + " " + site.name, site.name));
    }
  }
  // 固定初始演示部位，避免把概率排名当作定位结论。
  select("AC");
}

summary();
beats();
locations();
comparisons();
