// 从内嵌的二进制表读取模拟记录，把选点、条件、播放和模型答案保持在同一状态。
import { chart } from "./ecg";
import { heart, type Simulation, type Surface } from "./heart";
import { byId, names, percent, player, text } from "./shared";

// 坐标使用典型姿势下的毫米数，模拟条件只改变整个心脏的姿势。
interface Origin {
  origin: number[];
  site: string;
  left: boolean;
  inner: boolean;
  scored: boolean;
}

// 名单与单人报告一致，概率方向在不下结论时仍可用于核对。
interface Answer {
  left: number;
  list: string[];
  reason: string | null;
  samples: number;
}

// 每种条件共用姿势、激动表编号和全体起点的汇总。
interface World {
  name: string;
  answers: Answer[];
  timing: number;
  pose: number[];
  summary: { correct: number; errors: number; covered: number; total: number };
}

// 对照示例记录两个起点，改变条件的示例只记录一个。
interface Guide {
  source: number;
  other: number | null;
  world: number;
  count: number;
  fallback?: boolean;
}

const descriptions: Record<string, [string, string]> = {
  base: ["典型", "心脏处于典型姿势，电极放在标准位置，心肌按典型速度传导。"],
  v25: ["胸前电极贴高", "V1 和 V2 电极上移 25 毫米，再贴回体表。心脏内的激动时间不变。"],
  low: ["心脏偏低", "心脏在躯干内下移 25 毫米，电极位置不变。"],
  upright: ["心脏更竖", "心脏在躯干内转动，长轴更接近竖直方向。电极位置不变。"],
  slow: ["心肌传导更慢", "心肌传导速度降到典型值的 70%，沿纤维与横跨纤维的速度比例不变。"],
};

// EXP1 的表头后依次是两组逐顶点毫秒数、五组逐起点的八导联。
function unpack(vertices: number) {
  const raw = Uint8Array.from(atob(byId("data").textContent!), (c) => c.charCodeAt(0));
  const header = new DataView(raw.buffer);
  const offset = 8 + header.getUint32(4, true);
  const meta: { origins: Origin[]; worlds: World[]; guides: Guide[] } = JSON.parse(
    new TextDecoder().decode(raw.subarray(8, offset)),
  );
  const group = vertices * meta.origins.length;
  const times = new Uint16Array(raw.buffer, offset, 2 * group);
  let position = offset + times.byteLength;
  const simulations = meta.worlds.map((world) =>
    world.answers.map(({ samples }, i) => {
      const start = world.timing * group + i * vertices;
      const origin = meta.origins[i];
      const wave = Array.from({ length: 8 }, () => {
        const lead = new Float32Array(raw.buffer, position, samples);
        position += lead.byteLength;
        return Array.from(lead);
      });
      return {
        name: origin.site,
        origin: origin.origin,
        times: times.subarray(start, start + vertices),
        wave,
      };
    }),
  );
  return { ...meta, simulations };
}

// 由两条独立肢体导联逐点组合其余四条，保留原始幅度。
function twelve([one, two, ...chest]: number[][]) {
  return [
    one,
    two,
    one.map((x, i) => two[i] - x),
    one.map((x, i) => -(two[i] + x) / 2),
    one.map((x, i) => x - two[i] / 2),
    one.map((x, i) => two[i] - x / 2),
    ...chest,
  ];
}

// 八导联取共同时间段，拼接后计算 Pearson 相关。
function correlation(a: Simulation, b: Simulation) {
  const n = Math.min(a.wave[0].length, b.wave[0].length);
  const [x, y] = [a, b].map((beat) => {
    const values = beat.wave.flatMap((lead) => lead.slice(0, n));
    const mean = values.reduce((sum, v) => sum + v, 0) / values.length;
    return values.map((v) => v - mean);
  });
  const dot = (u: number[], v: number[]) => u.reduce((sum, x, i) => sum + x * v[i], 0);
  return dot(x, y) / Math.sqrt(dot(x, x) * dot(y, y));
}

// 两点在同一心脏上，姿势的刚体变换不影响直线距离。
function distance(a: number[], b: number[]) {
  return Math.hypot(...a.map((v, i) => v - b[i]));
}

const mesh: Surface = JSON.parse(byId("reference").textContent!);
const { origins, worlds, guides, simulations } = unpack(mesh.positions.length);
const leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"];
const selector = byId<HTMLSelectElement>("origin");
const layers = Array.from(byId("layer").querySelectorAll("button"));
let source = origins.findIndex((o) => o.site === "FreeWall" && !o.inner);
let world = 0;
let fixed: number | null = null;
let inner = false;
let cursor: (ms: number) => void;

// 点击只在选定层内查找最近的真实起点，列表仍可选择任意层。
const model = heart(byId("heart"), mesh, "可点选起点的平均心脏", (point) => {
  let nearest = Infinity;
  origins.forEach((o, i) => {
    if (o.inner !== inner) return;
    const d = distance(point, o.origin);
    if (d < nearest) {
      source = i;
      nearest = d;
    }
  });
  update();
});
byId("layer").hidden = !model;
const reset = player((ms) => {
  model?.frame(simulations[world][source], ms);
  cursor(ms);
});

// 显示模型是否愿意下结论，并将左右方向和名单分别与已知起点核对。
function judgment() {
  const o = origins[source];
  const a = worlds[world].answers[source];
  const left = a.left >= 0.5;
  const correct = left === o.left;
  const confident = Math.max(a.left, 1 - a.left) >= 0.8;
  byId("truth").textContent = `${o.left ? "左" : "右"}侧 · ${names[o.site]} ${o.site}`;
  byId("actual").textContent =
    `第 ${source + 1} 号起点，靠近${o.inner ? "内" : "外"}膜。当前条件为“${descriptions[worlds[world].name][0]}”。`;
  const base = worlds[0].answers[source];
  const listed = (prediction: Answer) => (prediction.list.includes(o.site) ? "包含" : "未包含");
  byId("baseline").textContent = world
    ? `典型条件下，模型的左侧概率为 ${percent(base.left)}。` +
      (o.scored ? `当时的名单${listed(base)}真实部位。` : "")
    : "";
  byId("probability").textContent = "左侧概率 " + percent(a.left);
  const verdict = byId("verdict");
  verdict.className = a.reason || !correct ? "caution" : "";
  const direction = left ? "左" : "右";
  verdict.textContent = a.reason
    ? `不下结论。${a.reason}。名单只供查看。`
    : `模型判断起点在${direction}侧，${correct ? "左右判对了" : "左右判错了"}。`;
  if (!correct && confident) verdict.append("模型的把握不低于八成，却判错了左右。");
  byId("candidates").textContent =
    "候选名单为" + a.list.map((site) => names[site] + " " + site).join("、") + "。";
  byId("coverage").textContent = o.scored
    ? `名单${listed(a)}真实部位。`
    : "真实部位在 11 类以外，名单不包含这个部位，不计入覆盖率。";
}

// 同一次更新设置心脏姿势、对照、时间轴和答案，切换时不自动播放。
function update() {
  const current = simulations[world][source];
  const other = fixed !== null ? simulations[world][fixed] : world ? simulations[0][source] : null;
  selector.value = String(source);
  byId("lesson").hidden = true;
  byId("primary").textContent = `${source + 1} 号 · ${descriptions[worlds[world].name][0]}`;
  byId("secondary").hidden = !other;
  byId("secondary").textContent = fixed !== null ? `${fixed + 1} 号对照` : "典型条件";
  byId("pin").textContent = fixed === null ? "固定为对照" : "解除固定";
  byId("comparison").textContent =
    fixed === null || !other
      ? "尚未固定对照起点。"
      : fixed === source
        ? `已固定 ${source + 1} 号，请选择另一个起点。`
        : `${model ? "紫点是" : "已固定"} ${fixed + 1} 号对照。两点直线距离为 ${distance(current.origin, other.origin).toFixed(1)} 毫米，八导联相关系数为 ${correlation(current, other).toFixed(3)}。`;
  model?.pose(worlds[world].pose, fixed !== null && fixed !== source ? other?.origin : undefined);
  const waves = (other ? [current, other] : [current]).map((s) => twelve(s.wave));
  const length = Math.max(...waves.map((w) => w[0].length));
  const ms = Array.from({ length }, (_, i) => i * 2);
  cursor = chart(byId("timeline"), leads, ms, waves, "模拟早搏十二导联", { separate: true });
  reset(ms[length - 1]);
  byId("change").textContent = descriptions[worlds[world].name][1];
  choices.forEach((button, i) => {
    button.setAttribute("aria-pressed", String(i === world));
    byId("summary").children[i].setAttribute("aria-current", String(i === world));
  });
  judgment();
}

// 分组下拉列表始终保留全部起点。选点后，后续点击默认使用相同的层。
function layer(value: boolean) {
  inner = value;
  layers.forEach((button, i) => button.setAttribute("aria-pressed", String(inner === (i === 1))));
}
layers.forEach((button, i) => (button.onclick = () => layer(i === 1)));
for (const [site, name] of Object.entries(names)) {
  const group = document.createElement("optgroup");
  group.label = name + " " + site;
  origins.forEach((o, i) => {
    if (o.site === site)
      group.append(new Option(`${i + 1} 号 · ${name} · 靠${o.inner ? "内" : "外"}膜`, String(i)));
  });
  selector.append(group);
}
// 部分系统的原生下拉框不响应 Home、End。列表收起时也可以逐个切换。
function choose(index: number) {
  source = index;
  layer(origins[source].inner);
  update();
}
selector.onchange = () => choose(Number(selector.value));
selector.onkeydown = (event) => {
  if (event.altKey || event.metaKey || event.ctrlKey || event.shiftKey) return;
  const target: Record<string, number> = {
    Home: 0,
    End: origins.length - 1,
    ArrowDown: Math.min(source + 1, origins.length - 1),
    ArrowUp: Math.max(source - 1, 0),
  };
  if (!Object.hasOwn(target, event.key)) return;
  event.preventDefault();
  choose(target[event.key]);
};
byId("pin").onclick = () => {
  fixed = fixed === null ? source : null;
  update();
};

// 同一条记录生成条件按钮和汇总行，避免顺序不一致。
const choices = worlds.map(({ name, summary }, i) => {
  const label = descriptions[name][0];
  const button = text("button", label);
  button.onclick = () => {
    world = i;
    fixed = null;
    update();
  };
  byId("worlds").append(button);
  const row = document.createElement("tr");
  for (const value of [
    label,
    `${summary.correct}/${origins.length}`,
    String(summary.errors),
    `${summary.covered}/${summary.total}`,
  ])
    row.append(text("td", value));
  byId("summary").append(row);
  return button;
});
byId("denominator").textContent = String(worlds[0].summary.total);

// 示例的起点和计数来自生成脚本，页面只说明选取规则和当前例子的结果。
guides.forEach((guide, i) => {
  const card = document.createElement("article");
  const title = [
    "一左一右，波形不同",
    "部位不同，波形相似",
    guide.fallback ? "左右都对，名单漏选" : "换个条件，左右判错",
  ][i];
  const n = guide.count;
  const note = [
    `一左一右且相关系数不大于 0 的有 ${n} 对。这里选相关系数最低的一对。`,
    `同侧不同部位、相距至少 20 毫米且相关系数至少 0.95 的有 ${n} 对。这里选相关系数最高的一对。`,
    guide.fallback
      ? `${origins.length} 个起点中，从左右判对变成有八成把握却判错的有 0 个。两次左右都对、换条件后名单却漏掉真实部位的有 ${n} 个，优先展示原本在名单内的例子。`
      : `${origins.length} 个起点中，换条件后从左右判对变为至少八成把握却判错的有 ${n} 个。这里选判错时把握最高的一例。`,
  ][i];
  const button = text("button", "查看示例 " + (i + 1));
  button.onclick = () => {
    source = guide.source;
    world = guide.world;
    fixed = guide.other;
    layer(origins[source].inner);
    update();
    const explanation =
      i < 2
        ? byId("comparison").textContent
        : byId("baseline").textContent! +
          byId("verdict").textContent +
          byId("coverage").textContent;
    byId("lesson").textContent = title + "。" + explanation;
    byId("lesson").hidden = false;
    selector.focus({ preventScroll: true });
    byId("experiment").scrollIntoView();
  };
  card.append(text("h3", title), text("p", note), button);
  byId("guides").append(card);
});

layer(origins[source].inner);
update();
