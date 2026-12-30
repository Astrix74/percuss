// 两页从同一份参考网格读取中文部位名和标签顺序。
export const reference = JSON.parse(byId("reference").textContent!);
export const names: Record<string, string> = reference.names;

// 模板中每个交互区域只有一个固定入口。
export function byId<T extends HTMLElement = HTMLElement>(id: string): T {
  return document.getElementById(id) as T;
}

// 生成仅含文本的标签，禁止把报告字段解释为 HTML。
export function text<K extends keyof HTMLElementTagNameMap>(tag: K, value: string) {
  const item = document.createElement(tag);
  item.textContent = value;
  return item;
}

// 避免把极小或极大的概率写成绝对不可能或一定发生。
export function percent(p: number) {
  if (p > 0 && p < 0.001) return "<0.1%";
  if (p < 1 && p > 0.999) return ">99.9%";
  return (100 * p).toFixed(1) + "%";
}

// 一次绑定播放器，更换波形时设置新的结束时刻并回到起点。
export function player(draw: (ms: number) => void) {
  const slider = byId<HTMLInputElement>("time");
  const play = byId<HTMLButtonElement>("play");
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
    draw(ms);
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

  return (end: number) => {
    pause();
    slider.max = String(end);
    seek(0);
  };
}
