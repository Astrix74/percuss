// 参考心脏组件只读取预先计算的表面和激动时间，支持按部位着色和逐帧播放。
import {
  AmbientLight,
  BufferAttribute,
  BufferGeometry,
  CatmullRomCurve3,
  Color,
  DirectionalLight,
  DoubleSide,
  Mesh,
  MeshBasicMaterial,
  MeshStandardMaterial,
  OrthographicCamera,
  Scene,
  SphereGeometry,
  TubeGeometry,
  Vector3,
  WebGLRenderer,
} from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// 每个起点的时间表和模拟心电图从同一时刻开始。
export interface Simulation {
  name: string;
  origin: number[];
  times: number[];
  wave: number[][];
}

// 网格顶点、部位标签和激动时间共用同一套下标。
export interface Reference {
  positions: number[][];
  triangles: number[];
  labels: number[];
  valves: { ring: number[][]; normal: number[] }[];
  leads: string[];
  cases: Simulation[];
}

// 沿拟合轮廓保留四个瓣膜环，前两个瓣膜再沿法线延伸短管。
function landmarks(scene: Scene, valves: Reference["valves"]) {
  valves.forEach(({ ring, normal }, index) => {
    const points = ring.map((p) => new Vector3().fromArray(p));
    const path = new CatmullRomCurve3(points, true);
    scene.add(
      new Mesh(
        new TubeGeometry(path, 48, 1.05, 8, true),
        new MeshStandardMaterial({ color: 0xffd99a }),
      ),
    );
    if (index >= 2) return;
    const end = new Vector3().fromArray(normal).multiplyScalar(20);
    const tube = new BufferGeometry().setFromPoints([
      ...points,
      ...points.map((p) => p.clone().add(end)),
    ]);
    const n = points.length;
    const faces = points.flatMap((_, i) => {
      const j = (i + 1) % n;
      return [i, j, i + n, j, j + n, i + n];
    });
    tube.setIndex(faces);
    tube.computeVertexNormals();
    const color = index === 0 ? 0xc46860 : 0x5385ab;
    scene.add(new Mesh(tube, new MeshStandardMaterial({ color, side: DoubleSide })));
    scene.add(
      new Mesh(
        new TubeGeometry(path, 48, 0.7, 8, true),
        new MeshStandardMaterial({ color }),
      ).translateOnAxis(end.clone().normalize(), 20),
    );
  });
}

// 创建可拖动的正交视图。没有 WebGL 时只替换画布，保留外部的文字和波形。
export function heart(host: HTMLElement, reference: Reference, title: string) {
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
  host.append(canvas);
  const scene = new Scene();
  const camera = new OrthographicCamera(-80, 80, 80, -80, 1, 1000);
  camera.up.set(0, 0, 1);
  camera.position.set(-58, -103, 225);
  const controls = new OrbitControls(camera, canvas);
  controls.target.set(0, 0, 3);
  controls.enablePan = false;
  controls.enableZoom = false;
  controls.update();
  const key = new DirectionalLight(0xfff9ef, 2.2);
  key.position.set(-60, 60, 120);
  camera.add(key);
  scene.add(camera, new AmbientLight(0xffffff, 1.35));
  const geometry = new BufferGeometry();
  geometry.setAttribute(
    "position",
    new BufferAttribute(new Float32Array(reference.positions.flat()), 3),
  );
  geometry.setIndex(reference.triangles);
  geometry.computeVertexNormals();
  const colors = new BufferAttribute(new Float32Array(reference.positions.length * 3), 3);
  geometry.setAttribute("color", colors);
  const wall = new Mesh(
    geometry,
    new MeshStandardMaterial({ vertexColors: true, side: DoubleSide, roughness: 0.8 }),
  );
  scene.add(wall);
  landmarks(scene, reference.valves);
  const pin = new Mesh(
    new SphereGeometry(3.3, 20, 12),
    new MeshBasicMaterial({ color: 0xffae36, depthTest: false }),
  );
  pin.renderOrder = 2;
  const rim = new Mesh(
    new SphereGeometry(4.4, 20, 12),
    new MeshBasicMaterial({ color: 0x263441, depthTest: false }),
  );
  rim.renderOrder = 1;
  scene.add(pin, rim);

  // 只在视角、尺寸或数据变化时重绘。
  function render() {
    renderer.render(scene, camera);
  }
  controls.addEventListener("change", render);
  new ResizeObserver(() => {
    const width = host.clientWidth,
      height = host.clientHeight;
    if (!width || !height) return;
    const scale = 78 / Math.min(width, height);
    camera.left = -width * scale;
    camera.right = width * scale;
    camera.bottom = -height * scale;
    camera.top = height * scale;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height, false);
    render();
  }).observe(host);

  const resting = new Color(0xc4d2dc),
    active = new Color(0xf18b4c);
  // 着色使用部位概率或当前毫秒数，标记始终位于同一个模拟起点。
  function paint(sim: Simulation, palette: Color[] | null, time: number) {
    pin.position.fromArray(sim.origin);
    rim.position.copy(pin.position);
    reference.labels.forEach((label, i) => {
      const color = palette ? palette[label] : sim.times[i] <= time ? active : resting;
      colors.setXYZ(i, color.r, color.g, color.b);
    });
    colors.needsUpdate = true;
    render();
  }
  return {
    // 按全部部位的概率着色，选中的部位用醒目的蓝绿色表示。
    select(sim: Simulation, probabilities: number[]) {
      const maximum = Math.max(...probabilities);
      const palette = probabilities.map((p, i) => {
        const selected = reference.cases[i] === sim;
        return new Color(selected ? 0x92efe1 : 0xd4dfe4).lerp(
          new Color(selected ? 0x008471 : 0x155d69),
          Math.sqrt(p / maximum),
        );
      });
      paint(sim, palette, 0);
    },
    // 使用预先算好的逐顶点激动时间。浏览器不求解传导。
    frame(sim: Simulation, time: number) {
      paint(sim, null, time);
    },
  };
}
