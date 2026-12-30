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

// 从 I、II 还原另外四个肢体导联，两页共用相同的导联顺序。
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

// 每格保留同样的横纵比例，宽屏按列排三行，窄屏按列排六行。
export function chart(
  container: HTMLElement,
  ms: number[],
  signals: number[][][],
  caption: string,
) {
  const waves = signals.map(twelve);
  const gain = 41 / Math.max(1e-12, ...waves.flat(2).map(Math.abs));
  const x = (t: number) => 8 + (184 * (t - ms[0])) / (ms.at(-1)! - ms[0]);
  container.replaceChildren();
  container.classList.add("ecg");
  const cursors = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"].map(
    (name, i) => {
      const graph = svg("svg", {
        viewBox: "0 0 200 130",
        role: "img",
        "aria-label": caption + " · " + name,
      });
      graph.append(
        svg("text", { x: 8, y: 15 }, name),
        svg("line", { x1: 8, x2: 192, y1: 61, y2: 61, class: "zero" }),
      );
      waves.forEach((wave, k) => {
        const points = wave[i].map(
          (v, j) => x(ms[j]).toFixed(3) + "," + (61 - v * gain).toFixed(3),
        );
        graph.append(
          svg("polyline", { points: points.join(" "), class: k ? "trace sinus" : "trace pvc" }),
        );
      });
      const axis = svg("g", { class: "axis" });
      axis.append(svg("path", { d: "M8 108H192" }));
      const step = ms[0] < 0 ? 50 : 100;
      for (let t = Math.ceil(ms[0] / step) * step; t <= ms.at(-1)!; t += step) {
        axis.append(
          svg("path", { d: "M" + x(t) + " 108v4" }),
          svg("text", { x: x(t), y: 126, "text-anchor": "middle" }, String(t)),
        );
      }
      graph.append(axis);
      container.append(graph);
      const cursor = svg("line", { y1: 19, y2: 106, class: "cursor" });
      return { graph, cursor };
    },
  );
  // 每个导联的竖线使用与心脏相同的时间，即使对照波形更长。
  return (time: number) => {
    for (const { graph, cursor } of cursors) {
      if (!cursor.parentNode) graph.append(cursor);
      cursor.setAttribute("x1", String(x(time)));
      cursor.setAttribute("x2", String(x(time)));
    }
  };
}
