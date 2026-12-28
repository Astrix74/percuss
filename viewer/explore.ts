// 从内嵌的二进制表读取模拟记录，把选点、条件、播放和模型答案保持在同一状态。
import { pairs } from "./pairs";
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
  step: number;
  rawLeft: number;
}

// 每种条件共用姿势、激动表编号和全体起点的汇总。
interface World {
  name: string;
  answers: Answer[];
  timing: number;
  pose: number[];
  summary: {
    correct: number;
    errors: number;
    covered: number;
    total: number;
    first: number;
    mean: number;
  };
}

// 对照示例记录两个起点，改变条件的示例只记录一个。
interface Guide {
  source: number;
  other: number | null;
  world: number;
  count: number;
}

// 用两个方向的错误数说明校准前后的变化。
interface Errors {
  missed: number;
  false: number;
}

const descriptions: Record<string, [string, string]> = {
  base: ["典型", "心脏处于典型姿势，电极放在标准位置，心肌按典型速度传导。"],
  v25: ["胸前电极贴高", "V1 和 V2 电极上移 25 毫米，再贴回体表。心脏内的激动时间不变。"],
  low: ["心脏偏低", "心脏在躯干内下移 25 毫米，电极位置不变。"],
  upright: ["心脏更竖", "心脏在躯干内转动，长轴更接近竖直方向。电极位置不变。"],
  slow: ["心肌传导更慢", "心肌传导速度降到典型值的 70%，沿纤维与横跨纤维的速度比例不变。"],
};

// EXP2 的表头后依次是两组逐顶点毫秒数、五组逐起点的八导联。
function unpack(vertices: number) {
  const raw = Uint8Array.from(atob(byId("data").textContent!), (c) => c.charCodeAt(0));
  const header = new DataView(raw.buffer);
  if (new TextDecoder().decode(raw.subarray(0, 4)) !== "EXP2") throw Error("互动数据版本不匹配。");
  const offset = 8 + header.getUint32(4, true);
  const meta: {
    origins: Origin[];
    worlds: World[];
    guides: Guide[];
    threshold: number;
    before: Errors;
    after: Errors;
    opposite: { correct: number; wrong: number };
    switched: number;
  } = JSON.parse(new TextDecoder().decode(raw.subarray(8, offset)));
  const group = vertices * meta.origins.length;
  const times = new Uint16Array(raw.buffer, offset, 2 * group);
  let position = offset + times.byteLength;
  const simulations = meta.worlds.map((world) =>
    world.answers.map(({ samples, step }, i) => {
      const start = world.timing * group + i * vertices;
      const origin = meta.origins[i];
      const wave = Array.from({ length: 8 }, () => {
        const lead = new Int16Array(raw.buffer, position, samples);
        position += lead.byteLength;
        return Array.from(lead, (v) => v * step);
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
const { origins, worlds, guides, simulations, threshold, before, after, opposite, switched } =
  unpack(mesh.positions.length);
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
  byId("guides")
    .querySelectorAll("button")
    .forEach((b) => b.setAttribute("aria-pressed", "false"));
  byId("primary").textContent = `${source + 1} 号 · ${descriptions[worlds[world].name][0]}`;
  byId("secondary").hidden = !other;
  byId("secondary").textContent = fixed !== null ? `${fixed + 1} 号对照` : "典型条件";
  byId("pin").textContent = fixed === null ? "固定为对照" : "解除固定";
  byId("comparison").textContent =
    fixed === null || !other
      ? other
        ? `虚线是同一起点的典型波形，八导联相关系数为 ${correlation(current, other).toFixed(3)}。固定后可与其他起点比较。`
        : "固定当前起点再选另一点，对比两次早搏。八导联相关系数越接近 1，波形越相似。"
      : fixed === source
        ? `已固定 ${source + 1} 号，请选择另一个起点。换条件会解除固定。`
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

// 计数同时显示分母和百分比，模拟名单长度多留一位便于比较。
function rate(k: number, total: number) {
  return `${k}/${total}（${Math.round((100 * k) / total)}%）`;
}

// 同一条记录生成条件按钮和汇总行，避免顺序不一致。
const choices = worlds.map(({ name, summary: s }, i) => {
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
    rate(s.correct, origins.length),
    rate(s.errors, origins.length),
    rate(s.first, s.total),
    rate(s.covered, s.total),
    s.mean.toFixed(2),
  ])
    row.append(text("td", value));
  byId("summary").append(row);
  return button;
});
// 窄屏时逐行展示，沿用表头作标签。
const headers = document.querySelectorAll("#totals th");
document
  .querySelectorAll<HTMLTableRowElement>("#totals tbody tr, #totals tfoot tr")
  .forEach((row) => {
    Array.from(row.cells).forEach((cell, i) => (cell.dataset.label = headers[i].textContent!));
  });
const typical = worlds[0].summary;
byId("denominator").textContent = String(typical.total);
byId("switched").textContent =
  `典型条件下左右判对，换条件后有八成把握却判错的有 ${switched} 个起点。`;
byId("opposite").textContent =
  `在典型条件下，给每个起点找出波形最像的另一个起点。判错的 ${origins.length - typical.correct} 个中，有 ${opposite.wrong} 个与对侧起点最相似。判对的 ${typical.correct} 个中也有 ${opposite.correct} 个如此。波形相似只能解释部分错误。`;

// 这里按五成划分方向，包括模型把握不足而不下结论的起点。
function errors({ missed, false: extra }: Errors) {
  return `判错 ${missed + extra} 个，左判右 ${missed} 个，右判左 ${extra} 个`;
}
byId("calibration").textContent =
  `校准用的 80 位病人中只有 17 位来自左侧。校准前的左侧概率要超过 ${Math.round(threshold * 100)}%，校准后才会偏向左侧。典型条件下，校准前${errors(before)}。校准后${errors(after)}。`;

// 逐一交代两次的第一名、名单和左右判断。
function ranking(w: World) {
  const a = w.answers[source];
  const covered = a.list.includes(origins[source].site);
  const decision = a.reason ? "不下结论" : a.left >= 0.5 ? "判左" : "判右";
  return `在“${descriptions[w.name][0]}”条件下，第一名是${names[a.list[0]]}，名单${covered ? "包含" : "未包含"}真实部位，左侧概率为 ${Math.round(100 * a.left)}%，模型${decision}。`;
}

// 示例的起点和计数来自生成脚本，距离和相关按正在显示的两条曲线计算。
function explanation(i: number, n: number) {
  if (i < 2) {
    const rule =
      i === 0
        ? `一左一右且相关系数不大于 0 的有 ${n} 对，选相关最低的一对。`
        : `同侧不同部位、相距至少 20 毫米且相关系数至少 0.95 的有 ${n} 对，选相关最高的一对。`;
    return rule + byId("comparison").textContent;
  }
  const current = simulations[world][source];
  const other = fixed === null ? simulations[0][source] : simulations[world][fixed];
  const r = correlation(current, other).toFixed(3);
  if (fixed !== null) {
    const a = worlds[world].answers[source];
    const misses = worlds.filter(
      (w) => origins[source].left !== w.answers[source].left >= 0.5,
    ).length;
    return (
      `典型条件下有 ${n} 个起点把握至少八成却判错左右。选把握最高的 ${source + 1} 号，与波形最像的对侧起点 ${fixed + 1} 号比较。` +
      `${source + 1} 号在主动脉瓣的${names[origins[source].site]}，属于左侧。${fixed + 1} 号在${names[origins[fixed].site]}，属于右侧。两点只相距 ${distance(current.origin, other.origin).toFixed(1)} 毫米，相关系数为 ${r}，模型分不清。` +
      `${source + 1} 号的左侧概率从校准前的 ${Math.round(a.rawLeft * 100)}% 降到校准后的 ${percent(a.left)}，模型才有八成以上把握判右。${worlds.length} 种条件中有 ${misses} 种判错。`
    );
  }
  return (
    `在 11 类中，典型条件下第一名答对、换条件后至少一次答错的有 ${n} 个起点。选前后波形最像的 ${source + 1} 号，相关系数为 ${r}，并列时按编号选。` +
    ranking(worlds[0]) +
    ranking(worlds[world])
  );
}

guides.forEach((guide, i) => {
  const title = [
    "一左一右，波形不同",
    "部位不同，波形相似",
    "有八成把握，却判错左右",
    "起点没变，部位答案变了",
  ][i];
  const button = text("button", `${i + 1}　${title}`);
  button.onclick = () => {
    source = guide.source;
    world = guide.world;
    fixed = guide.other;
    layer(origins[source].inner);
    update();
    byId("lesson").textContent = explanation(i, guide.count);
    byId("lesson").hidden = false;
    button.setAttribute("aria-pressed", "true");
    selector.focus({ preventScroll: true });
    byId("experiment").scrollIntoView();
  };
  byId("guides").append(button);
});

layer(origins[source].inner);
update();
pairs();
