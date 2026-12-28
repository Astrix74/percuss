// 用同一条毫秒轴绘制多导联心电图、叠加波形和可移动的时间线。
const namespace = "http://www.w3.org/2000/svg";

// 创建 SVG 图元。传入的文字只作为文本显示。
function svg<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number>,
  text?: string,
) {
  const element = document.createElementNS(namespace, tag);
  for (const [name, value] of Object.entries(attrs)) element.setAttribute(name, String(value));
  if (text) element.textContent = text;
  return element;
}

// 所有导联和叠加波形共用同一幅度比例，横轴直接使用传入的时间点。
export function chart(
  container: HTMLElement,
  names: string[],
  ms: number[],
  waves: number[][][],
  caption: string,
  { secondary = false, separate = false } = {},
) {
  const left = 48,
    width = 384,
    row = 41,
    amplitude = 0.85 * row,
    margin = amplitude - row / 2 + 3;
  const peak = Math.max(1e-12, ...waves.flat(2).map(Math.abs));
  // 十二导联叠放时，给相邻导联的最高峰和最低谷之间留出间隙，不单独缩放某一行。
  const centers = [margin + row / 2];
  for (let i = 1; i < names.length; i++) {
    let spacing = row;
    if (separate) {
      const upper = Math.min(...waves.flatMap((w) => w[i - 1]));
      const lower = Math.max(...waves.flatMap((w) => w[i]));
      spacing = Math.max(row, ((lower - upper) * amplitude) / peak + 6);
    }
    centers.push(centers[i - 1] + spacing);
  }
  const height = centers[centers.length - 1] + margin + row / 2;
  const x = (t: number) => left + (width * (t - ms[0])) / (ms[ms.length - 1] - ms[0]);
  const graph = svg("svg", {
    viewBox: `0 0 450 ${height + 34}`,
    role: "img",
    "aria-label": caption,
  });
  for (let t = Math.ceil(ms[0] / 10) * 10; t <= ms[ms.length - 1]; t += 10) {
    graph.append(
      svg("line", { x1: x(t), x2: x(t), y1: 0, y2: height, class: t % 50 ? "minor" : "major" }),
    );
    if (t % 50 === 0)
      graph.append(svg("text", { x: x(t), y: height + 20, "text-anchor": "middle" }, String(t)));
  }
  graph.append(svg("text", { x: 0, y: height + 20 }, "ms"));
  names.forEach((name, i) => {
    const mid = centers[i];
    graph.append(svg("text", { x: 2, y: mid + 5 }, name));
    graph.append(svg("line", { x1: left, x2: left + width, y1: mid, y2: mid, class: "major" }));
    waves.forEach((wave, k) => {
      const points = wave[i].map(
        (v, j) => `${x(ms[j]).toFixed(2)},${(mid - (v * amplitude) / peak).toFixed(2)}`,
      );
      graph.append(
        svg("polyline", {
          points: points.join(" "),
          class: secondary || k ? "trace sinus" : "trace pvc",
        }),
      );
    });
  });
  container.replaceChildren(graph);
  const cursor = svg("line", { y1: 0, y2: height, class: "cursor" });
  // 游标始终由播放控件传入的同一时刻驱动。
  return (time: number) => {
    if (!cursor.parentNode) graph.append(cursor);
    cursor.setAttribute("x1", String(x(time)));
    cursor.setAttribute("x2", String(x(time)));
  };
}
