// 两页共用相机、心室表面与瓣膜标注。激动时间在三角形内插值后才分档。
import {
  Box3,
  GreaterDepth,
  BufferAttribute,
  BufferGeometry,
  DoubleSide,
  Group,
  LineLoop,
  LineBasicMaterial,
  Mesh,
  OrthographicCamera,
  Raycaster,
  Scene,
  ShaderMaterial,
  Vector2,
  Vector3,
  WebGLRenderer,
} from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// 每个起点的时间表和模拟心电图从同一时刻开始。
export interface Simulation {
  name: string;
  origin: number[];
  times: ArrayLike<number>;
  wave: number[][];
}

// 网格顶点、部位标签和激动时间共用同一套下标。
export interface Surface {
  positions: number[][];
  triangles: number[];
  labels: number[];
  valves: { ring: number[][]; normal: number[] }[];
}

// 每条边只创建一个中点，位置和激动时间都取两端的平均值。
function subdivide(mesh: Surface, timing: boolean) {
  const points = mesh.positions.flat();
  const edges = new Map<number, number>();
  const parents: [number, number][] = [];
  const indices: number[] = [];
  const n = mesh.positions.length;
  // 无向边的键与三角形绕向无关。
  function middle(a: number, b: number) {
    const key = Math.min(a, b) * n + Math.max(a, b);
    const known = edges.get(key);
    if (known !== undefined) return known;
    const index = points.length / 3;
    edges.set(key, index);
    parents.push([a, b]);
    for (let j = 0; j < 3; j++) points.push((points[3 * a + j] + points[3 * b + j]) / 2);
    return index;
  }
  for (let i = 0; i < mesh.triangles.length; i += 3) {
    const [a, b, c] = mesh.triangles.slice(i, i + 3);
    const u = middle(a, b),
      v = middle(b, c),
      w = middle(c, a);
    indices.push(a, u, w, u, b, v, w, v, c, u, v, w);
  }
  const geo = new BufferGeometry();
  geo.setAttribute("position", new BufferAttribute(new Float32Array(points), 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  const field = new BufferAttribute(new Float32Array(points.length / 3), 1);
  geo.setAttribute("field", field);
  if (!timing) {
    // 分别插值每个部位在三角形中的权重，避免把两个部位的概率混成第三种概率。
    for (let group = 0; group < 4; group++) {
      const regions = new Float32Array((points.length / 3) * 4);
      mesh.labels.forEach((label, i) => {
        if (Math.floor(label / 4) === group) regions[4 * i + (label % 4)] = 1;
      });
      parents.forEach(([a, b], i) => {
        for (let k = 0; k < 4; k++)
          regions[4 * (n + i) + k] = (regions[4 * a + k] + regions[4 * b + k]) / 2;
      });
      geo.setAttribute("regions" + group, new BufferAttribute(regions, 4));
    }
  }
  // 时刻是连续量，中点的时间与两端线性插值一致。
  function assign(data: ArrayLike<number>) {
    field.array.set(data);
    parents.forEach(([a, b], i) => field.setX(n + i, (data[a] + data[b]) / 2));
    field.needsUpdate = true;
  }
  return { geo, assign };
}

// 按论文图的五个色标插值，等时图的每个像素只取所在时间档的颜色。
function surfaceMaterial(timing: boolean, outline = false) {
  return new ShaderMaterial({
    side: DoubleSide,
    defines: timing ? { TIMING: 1 } : {},
    uniforms: {
      clock: { value: 0 },
      probability: { value: new Float32Array(15) },
      choice: { value: -1 },
      outline: { value: outline },
    },
    vertexShader: `
      attribute float field;
      #ifndef TIMING
      attribute vec4 regions0,regions1,regions2,regions3;
      varying vec4 areas[4];
      #endif
      varying float value;
      varying vec3 norm;
      void main(){
        #ifndef TIMING
        areas[0]=regions0; areas[1]=regions1; areas[2]=regions2; areas[3]=regions3;
        #endif
        value=field; norm=normalMatrix*normal;
        gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
      }`,
    fragmentShader: `
      varying float value;
      varying vec3 norm;
      uniform float clock;
      #ifndef TIMING
      varying vec4 areas[4];
      uniform float probability[15];
      uniform int choice;
      uniform bool outline;
      #endif
      vec3 blue(float p){
        float x=clamp(p,0.,1.)*4.;
        vec3 a=vec3(13,54,107), b=vec3(37,106,191), c=vec3(109,167,236),
             d=vec3(205,226,251), e=vec3(244,248,254);
        return (x<1.?mix(a,b,x):x<2.?mix(b,c,x-1.):x<3.?mix(c,d,x-2.):mix(d,e,x-3.))/255.;
      }
      void main(){
        float shade=.80+.23*abs(dot(normalize(norm),normalize(vec3(-.25,.35,1.))));
        vec3 ink=vec3(26,26,25)/255.;
        vec3 orange=vec3(235,104,52)/255.;
        vec3 col;
        #ifdef TIMING
          float stepWidth=max(0.00001,fwidth(value));
          float band=clamp(floor(value/20.),0.,9.);
          col=blue(band/9.)*shade;
          float line=20.*clamp(floor(value/20.+.5),1.,9.);
          col=mix(col,ink,.48*(1.-smoothstep(0.,1.,abs(value-line)/stepWidth)));
          if(clock>0.) col=mix(col,orange,1.-smoothstep(1.6,2.6,abs(value-clock)/stepWidth));
        #else
          float best=-1., wanted=0., rest=0., p=-1.;
          for(int i=0;i<15;i++){
            float weight=areas[i/4][i%4];
            if(weight>best){best=weight;p=probability[i];}
            if(i==choice) wanted=weight;
            else rest=max(rest,weight);
          }
          float gap=wanted-rest;
          float stroke=1.-smoothstep(.9,1.9,abs(gap)/max(fwidth(gap),.00001));
          if(wanted<=0.) stroke=0.;
          if(outline){
            gl_FragColor=vec4(orange,stroke*.4);
            return;
          }
          col=mix((p<0.?vec3(.92,.92,.91):blue(1.-p))*shade,orange,stroke);
        #endif
        gl_FragColor=vec4(col,1.);
      }`,
  });
}

// 用相机投影标出两个起点和四个瓣膜，只有从上方看时显示瓣膜名称。
function landmarks(
  body: Group,
  plot: HTMLElement,
  camera: OrthographicCamera,
  valves: Surface["valves"],
) {
  const ns = "http://www.w3.org/2000/svg";
  const overlay = document.createElementNS(ns, "svg");
  plot.append(overlay);
  const labels = ["主动脉瓣", "肺动脉瓣", "二尖瓣", "三尖瓣", "A", "B"].map((name, i) => {
    const group = document.createElementNS(ns, "g");
    const line = document.createElementNS(ns, "line");
    const label = document.createElementNS(ns, "text");
    label.textContent = name;
    group.append(line, label);
    if (i >= 4) {
      const dot = document.createElementNS(ns, "circle");
      dot.setAttribute("r", "5");
      dot.setAttribute("fill", i === 4 ? "#eb6834" : "#1a1a19");
      group.append(dot);
    }
    overlay.append(group);
    return { group, line, label };
  });
  const rings = valves.map(({ ring }) => {
    const points = ring.map((p) => new Vector3().fromArray(p));
    const loop = new LineLoop(
      new BufferGeometry().setFromPoints(points),
      new LineBasicMaterial({ color: 0x1a1a19, depthTest: false }),
    );
    loop.renderOrder = 1;
    body.add(loop);
    return { points, loop };
  });
  // 标线从瓣膜边缘指向名称，起点字母分列圆点两侧。
  return (a?: number[], b?: number[]) => {
    const w = plot.clientWidth,
      h = plot.clientHeight;
    const project = (v: Vector3) =>
      v
        .clone()
        .applyMatrix4(body.matrixWorld)
        .project(camera)
        .multiply(new Vector3(w / 2, -h / 2, 1))
        .add(new Vector3(w / 2, h / 2, 0));
    const top = camera.getWorldDirection(new Vector3()).z < -0.96;
    rings.forEach(({ loop }) => (loop.material.depthTest = !top));
    labels.forEach(({ group, label, line }, i) => {
      const point = i === 4 ? a : b;
      group.style.display = (i < 4 ? top : point) ? "" : "none";
      if (i < 4 ? !top : !point) return;
      if (i === 5) group.querySelector("circle")!.setAttribute("r", a === b ? "2.5" : "5");
      let x = (i === 0 || i === 3 ? 0.14 : 0.86) * w,
        y = [0.22, 0.82, 0.14, 0.79][i] * h;
      const p =
        i < 4
          ? rings[i].points
              .map(project)
              .sort((u, v) => Math.hypot(u.x - x, u.y - y) - Math.hypot(v.x - x, v.y - y))[0]
          : project(new Vector3().fromArray(point!));
      if (i >= 4) {
        x = p.x + (i === 4 ? -23 : 23);
        y = p.y + (i === 4 ? -17 : 17);
      }
      group.setAttribute("transform", "translate(" + p.x + " " + p.y + ")");
      line.setAttribute("x2", String(x - p.x));
      line.setAttribute("y2", String(y - p.y));
      label.setAttribute("x", String(x - p.x));
      label.setAttribute("y", String(y - p.y));
    });
  };
}

// 在躯干坐标系里，正 x 朝病人左侧，正 y 朝后，正 z 朝上。
function direction(axis: Vector3) {
  const { x, y, z } = axis;
  if (Math.abs(z) >= Math.max(Math.abs(x), Math.abs(y))) return z > 0 ? "上" : "下";
  if (Math.abs(x) > Math.abs(y)) return x > 0 ? "病人左侧" : "病人右侧";
  return y > 0 ? "后" : "前";
}

// 用相机的水平和垂直轴标注画面四边。拖动时标出各边最接近的解剖方向。
function viewpoints(host: HTMLElement, canvas: HTMLCanvasElement, controls: OrbitControls) {
  const camera = controls.object;
  const plot = document.createElement("div");
  plot.className = "projection";
  plot.append(canvas);
  const edges = ["left", "right", "top", "bottom"].map((name) => {
    const label = document.createElement("span");
    label.className = name;
    plot.append(label);
    return label;
  });
  const bar = document.createElement("div");
  bar.className = "views";
  bar.setAttribute("role", "group");
  bar.setAttribute("aria-label", "心脏视角");
  host.append(plot, bar);
  const views = {
    正面: new Vector3(0, -1, 0),
    // 留一点朝前的偏角，正上方观察时仍能确定画面上缘朝后。
    上方: new Vector3(0, -0.00001, 1).normalize(),
    左侧: new Vector3(1, 0, 0),
    背面: new Vector3(0, 1, 0),
  };
  const buttons = Object.entries(views).map(([name, axis]) => {
    const button = document.createElement("button");
    button.textContent = name;
    button.onclick = () => {
      camera.position.copy(controls.target).addScaledVector(axis, 250);
      controls.update();
    };
    bar.append(button);
    return { button, axis };
  });
  // 相机在心脏周围转动，心脏和波形所用的姿势不变。
  function update() {
    const right = new Vector3(1, 0, 0).applyQuaternion(camera.quaternion);
    const up = new Vector3(0, 1, 0).applyQuaternion(camera.quaternion);
    const axes = [right.clone().negate(), right, up, up.clone().negate()];
    edges.forEach((label, i) => (label.textContent = direction(axes[i])));
    const view = camera.position.clone().sub(controls.target).normalize();
    for (const { button, axis } of buttons)
      button.setAttribute("aria-pressed", String(view.dot(axis) > 0.99999));
  }
  controls.addEventListener("change", update);
  update();
  return plot;
}

// 点击和触屏轻点都从可见心室表面选点。拖动、双指操作和移出后取消的手势不选点。
function picking(
  canvas: HTMLCanvasElement,
  camera: OrthographicCamera,
  wall: Mesh,
  pick: (point: number[]) => void,
) {
  const ray = new Raycaster();
  let start: PointerEvent | null = null;
  canvas.addEventListener("pointerdown", (e) => {
    start = e.isPrimary && e.button === 0 ? e : null;
  });
  canvas.addEventListener("pointercancel", () => (start = null));
  canvas.addEventListener("pointermove", (e) => {
    if (start && Math.hypot(start.clientX - e.clientX, start.clientY - e.clientY) > 5) start = null;
  });
  canvas.addEventListener("pointerup", (e) => {
    if (!start || e.pointerId !== start.pointerId) return;
    start = null;
    const rect = canvas.getBoundingClientRect();
    const pointer = new Vector2(
      (2 * (e.clientX - rect.left)) / rect.width - 1,
      1 - (2 * (e.clientY - rect.top)) / rect.height,
    );
    ray.setFromCamera(pointer, camera);
    const hit = ray.intersectObject(wall, false)[0];
    if (hit) pick(wall.worldToLocal(hit.point).toArray());
  });
}

// 创建可拖动的正交视图。没有 WebGL 时只替换画布，保留外部的文字和波形。
export function heart(
  host: HTMLElement,
  reference: Surface,
  title: string,
  pick?: (point: number[]) => void,
) {
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("webgl2", {
    antialias: true,
    alpha: true,
    preserveDrawingBuffer: true,
  });
  if (!context) {
    host.classList.add("unavailable");
    host.textContent = "浏览器无法使用 WebGL 2，不能显示三维心脏。仍可查看部位名单和心电图。";
    return null;
  }
  const renderer = new WebGLRenderer({ canvas, context, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", title);
  const scene = new Scene();
  const camera = new OrthographicCamera(-80, 80, 80, -80, 1, 1000);
  camera.up.set(0, 0, 1);
  const { geo, assign } = subdivide(reference, !!pick);
  const material = surfaceMaterial(!!pick);
  const wall = new Mesh(geo, material);
  const body = new Group();
  body.add(wall);
  // 被前壁挡住的部位也画轮廓，浅色线表示它位于背后。
  const hidden = pick ? null : surfaceMaterial(false, true);
  if (hidden) {
    hidden.visible = false;
    hidden.depthFunc = GreaterDepth;
    hidden.depthWrite = false;
    hidden.transparent = true;
    body.add(new Mesh(geo, hidden));
  }
  scene.add(body);
  const center = new Box3().setFromObject(body).getCenter(new Vector3());
  camera.position.set(0, -250, 0).add(center);
  const controls = new OrbitControls(camera, canvas);
  controls.target.copy(center);
  controls.enablePan = controls.enableZoom = false;
  controls.update();
  const plot = viewpoints(host, canvas, controls);
  const annotate = landmarks(body, plot, camera, reference.valves);
  let current: Simulation | undefined, other: number[] | undefined;
  if (pick) picking(canvas, camera, wall, pick);
  // 只在视角、尺寸、数据或时间改变时重绘。
  function render() {
    camera.updateMatrixWorld();
    body.updateMatrixWorld();
    annotate(current?.origin, other);
    renderer.render(scene, camera);
  }
  controls.addEventListener("change", render);
  new ResizeObserver(() => {
    const w = plot.clientWidth,
      h = plot.clientHeight;
    if (!w || !h) return;
    const scale = (pick ? 78 : 73) / Math.min(w, h);
    camera.left = -w * scale;
    camera.right = w * scale;
    camera.top = h * scale;
    camera.bottom = -h * scale;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
    render();
  }).observe(plot);
  return {
    // 复用模拟时的刚体变换。
    pose(m: number[], fixed?: number[]) {
      body.matrixAutoUpdate = false;
      body.matrix.fromArray([...m, 0, 0, 0, 1]).transpose();
      body.matrixWorldNeedsUpdate = true;
      other = fixed;
    },
    // 使用与点图相同的十一类概率，其他部位留灰。
    select(probabilities: number[], index: number) {
      material.uniforms.probability.value = probabilities;
      material.uniforms.choice.value = index;
      if (hidden) {
        hidden.visible = index >= 0;
        hidden.uniforms.choice.value = index;
      }
      render();
    },
    // 单独移动前沿线，不改变背景等时图。
    frame(sim: Simulation, ms: number) {
      if (sim !== current) assign(sim.times);
      current = sim;
      material.uniforms.clock.value = ms;
      render();
    },
  };
}
