import { Application, Graphics, Sprite, Texture } from "pixi.js";
import { send, useLab, zoomBy, type Point, type Swimmer } from "./lab";

const TAU = Math.PI * 2;
const clamp = (x: number, max: number) => Math.max(0, Math.min(max, x));
const colors = { instinct: 0xff9c69, adaptive: 0x48e6e6 };

function painted(
  w: number,
  h: number,
  draw: (c: CanvasRenderingContext2D) => void,
) {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  draw(canvas.getContext("2d")!);
  return Texture.from(canvas);
}

// A separate deterministic stream keeps decorative scenery out of the experiment.
function seabed() {
  let seed = 934;
  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  return painted(1680, 1200, (c) => {
    c.scale(2, 2);
    c.fillStyle = "#071421";
    c.fillRect(0, 0, 840, 600);
    function pool(x: number, y: number, r: number, color: string) {
      const gradient = c.createRadialGradient(x, y, 0, x, y, r);
      gradient.addColorStop(0, color);
      gradient.addColorStop(1, color.slice(0, 7) + "00");
      c.fillStyle = gradient;
      c.fillRect(x - r, y - r, r * 2, r * 2);
    }
    pool(130, 80, 410, "#12636870");
    pool(720, 550, 480, "#0d555b88");
    pool(450, 230, 440, "#143c5299");
    for (let i = 0; i < 150; i++)
      pool(
        rand() * 840,
        rand() * 600,
        30 + rand() * 130,
        rand() > 0.55 ? "#17788116" : "#02061823",
      );
    // Depth contours of submerged banks.
    for (const [x, y, r] of [
      [-54, 40, 190],
      [780, 685, 215],
      [870, 120, 133],
      [95, 620, 118],
      [-110, 375, 168],
      [490, -76, 114],
    ]) {
      for (let k = 0; k < 14; k++) {
        c.beginPath();
        for (let t = 0; t <= 6.3; t += 0.024) {
          const d =
            (r - 9 * k) *
            (1 +
              0.105 * Math.sin(t * 4 + x) +
              0.047 * Math.cos(t * 9 + y) +
              0.014 * Math.cos(t * 17 - k * 0.24));
          c.lineTo(x + Math.cos(t) * d, y + Math.sin(t) * d * 0.87);
        }
        c.closePath();
        c.fillStyle = "#10374812";
        c.fill();
        c.lineWidth = 0.9;
        c.strokeStyle = "rgba(81,176,176," + (0.038 + k * 0.005) + ")";
        c.stroke();
      }
    }
    for (let i = 0; i < 5800; i++) {
      c.fillStyle = "rgba(165,236,244," + rand() * 0.21 + ")";
      const size = 0.2 + rand() * 0.95;
      c.fillRect(rand() * 840, rand() * 600, size, size);
    }
    for (let i = 0; i < 170; i++) {
      const x = rand() * 840,
        y = rand() * 600;
      c.beginPath();
      c.arc(x, y, rand() * 3 + 0.6, 0, TAU);
      c.strokeStyle = "#8dffff26";
      c.lineWidth = 0.7;
      c.stroke();
    }
    // Branching fronds layer the foreground along the edge of the pond.
    function frond(length: number, depth: number) {
      const bend = (rand() - 0.5) * 0.48;
      c.rotate(bend);
      c.beginPath();
      c.moveTo(0, 0);
      c.quadraticCurveTo(-length * 0.11, -length * 0.48, 0, -length);
      c.quadraticCurveTo(length * 0.11, -length * 0.45, 0, 0);
      c.fillStyle = depth ? "#2e858a54" : "#49b2a967";
      c.fill();
      if (!depth) return;
      for (let i = 0; i < 6; i++) {
        c.save();
        c.translate(0, -length * (0.21 + 0.145 * i));
        c.rotate((i % 2 ? 1 : -1) * (0.35 + rand() * 0.6));
        frond(length * (0.28 + rand() * 0.32), depth - 1);
        c.restore();
      }
    }
    for (const [x, y, angle] of [
      [0, 18, 1.7],
      [34, 0, 2.7],
      [822, 600, -0.7],
      [840, 580, -0.8],
      [0, 540, 1.3],
      [800, 0, 3.7],
      [192, 605, 0.2],
      [840, 102, -1.2],
    ]) {
      for (let i = 0; i < 6; i++) {
        c.save();
        c.translate(x + rand() * 30 - 15, y + rand() * 30 - 15);
        c.rotate(angle + rand() * 1.7 - 0.85);
        c.globalAlpha = 0.22 + rand() * 0.65;
        frond(24 + rand() * 48, 2);
        c.restore();
      }
    }
  });
}

function glow() {
  return painted(128, 128, (c) => {
    const gradient = c.createRadialGradient(64, 64, 0, 64, 64, 64);
    gradient.addColorStop(0, "#ffffffff");
    gradient.addColorStop(0.24, "#ffffff68");
    gradient.addColorStop(1, "#ffffff00");
    c.fillStyle = gradient;
    c.fillRect(0, 0, 128, 128);
  });
}

function drawSwimmer(
  g: Graphics,
  s: Swimmer,
  x: number,
  y: number,
  angle: number,
  scale: number,
  time: number,
) {
  const color = colors[s.kind];
  const dx = Math.cos(angle) * scale,
    dy = Math.sin(angle) * scale;
  const p = (a: number, b: number): Point => [
    x + a * dx - b * dy,
    y + a * dy + b * dx,
  ];
  const wave = Math.sin(time * 0.014 + s.id) * 3.4;
  // Tapered flagellum, paired translucent fins and a bright membrane.
  for (const sign of [-1, 1]) {
    g.moveTo(...p(-5, 0))
      .bezierCurveTo(...p(-15, sign * 4), ...p(-18, wave * 2), ...p(-27, wave))
      .quadraticCurveTo(...p(-17, wave * 2.4), ...p(-5, sign * 2))
      .fill({ color, alpha: 0.85 });
    g.moveTo(...p(4, sign * 4))
      .quadraticCurveTo(
        ...p(-1, sign * (13 + wave * 0.55)),
        ...p(-8, sign * 10),
      )
      .lineTo(...p(-5, sign * 2))
      .fill({ color, alpha: 0.68 });
  }
  g.moveTo(...p(-11, 0))
    .bezierCurveTo(...p(-5, -9), ...p(11, -10), ...p(11, 0))
    .bezierCurveTo(...p(11, 10), ...p(-5, 9), ...p(-11, 0))
    .fill({ color, alpha: 0.9 })
    .stroke({ color: 0xe5fffa, width: 0.8 * scale, alpha: 0.85 });
  g.circle(...p(-2, 0), 3.2 * scale).fill({ color: 0x092734, alpha: 0.52 });
  g.circle(...p(-2, 0), 1.55 * scale).fill({ color: 0xffffff, alpha: 0.76 });
  for (const sign of [-1, 1]) {
    g.circle(...p(6, sign * 3), 2.45 * scale).fill(0xecffff);
    g.circle(...p(6.8, sign * 3), 1.48 * scale).fill(0x0d1c30);
  }
}

export async function mountPond(host: HTMLDivElement) {
  const app = new Application();
  await app.init({
    antialias: true,
    autoDensity: true,
    resolution: Math.min(devicePixelRatio, 2),
    resizeTo: host,
    background: "#091a25",
    preference: ["webgl", "canvas"],
  });
  const canvas = app.canvas;
  host.prepend(canvas);
  const bed = new Sprite(seabed());
  const halo = glow();
  app.stage.addChild(bed);
  const drawings = new Graphics();
  const glows: Sprite[] = [];
  let used = 0;
  function light(
    x: number,
    y: number,
    size: number,
    tint: number,
    alpha: number,
  ) {
    if (!glows[used]) {
      const sp = new Sprite(halo);
      sp.anchor.set(0.5);
      glows.push(sp);
      app.stage.addChild(sp);
    }
    const sp = glows[used++];
    sp.visible = true;
    sp.position.set(x, y);
    sp.width = sp.height = size;
    sp.tint = tint;
    sp.alpha = alpha;
  }
  const tracks = new Map<
    number,
    { points: Point[]; angle: number; pos: Point }
  >();
  let offsetX = 0,
    offsetY = 0,
    sx = 1,
    sy = 1,
    revision = -1,
    tick = -1,
    lastTime = 0,
    elapsed = 0;
  let drag: Point | null = null,
    moved = false;
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    drag = [e.clientX, e.clientY];
    moved = false;
  };
  canvas.onpointermove = (e) => {
    if (!drag || useLab.getState().zoom === 1 || useLab.getState().follow)
      return;
    if (!moved && Math.hypot(e.clientX - drag[0], e.clientY - drag[1]) < 4)
      return;
    moved = true;
    offsetX += drag[0] - e.clientX;
    offsetY += drag[1] - e.clientY;
    drag = [e.clientX, e.clientY];
  };
  canvas.onpointercancel = () => {
    drag = null;
  };
  canvas.onpointerup = (e) => {
    drag = null;
    const { frame, placing, zoom } = useLab.getState();
    if (moved || !frame) return;
    const x = e.offsetX + offsetX,
      y = e.offsetY + offsetY;
    if (placing) {
      send("place", {
        point: [clamp(x / sx, frame.width), clamp(y / sy, frame.height)],
      });
      return;
    }
    let best = 22 * Math.sqrt(zoom),
      id = null;
    for (const [key, t] of tracks) {
      const d = Math.hypot(t.pos[0] * sx - x, t.pos[1] * sy - y);
      if (d < best) {
        best = d;
        id = key;
      }
    }
    if (id) send("select", { id });
  };
  canvas.onwheel = (e) => {
    e.preventDefault();
    zoomBy(e.deltaY > 0 ? -0.25 : 0.25);
  };
  let previous: ReturnType<typeof useLab.getState> | undefined;
  app.ticker.maxFPS = 60;
  app.ticker.add(({ deltaMS }) => {
    const state = useLab.getState();
    const { frame, zoom, trails, senses, follow } = state;
    if (!frame) return;
    const { width: w, height: h } = app.screen;
    if (
      frame.paused &&
      state === previous &&
      !drag &&
      sx === (w * zoom) / frame.width &&
      sy === (h * zoom) / frame.height &&
      bed.x === -offsetX &&
      bed.y === -offsetY
    )
      return;
    previous = state;
    if (!frame.paused) elapsed += deltaMS;
    if (revision !== frame.revision) {
      tracks.clear();
      revision = frame.revision;
      tick = -1;
    }
    const selected = frame.swimmers.find((s) => s.id === frame.selected);
    const oldX = sx,
      oldY = sy;
    sx = (w * zoom) / frame.width;
    sy = (h * zoom) / frame.height;
    if (oldX !== sx) offsetX = ((offsetX + w / 2) * sx) / oldX - w / 2;
    if (oldY !== sy) offsetY = ((offsetY + h / 2) * sy) / oldY - h / 2;
    if (follow && selected) {
      offsetX = selected.pos[0] * sx - w / 2;
      offsetY = selected.pos[1] * sy - h / 2;
    }
    offsetX = clamp(offsetX, w * (zoom - 1));
    offsetY = clamp(offsetY, h * (zoom - 1));
    const scale =
      Math.max(0.82, Math.min(1.3, Math.sqrt(sx * sy) / zoom)) *
      Math.sqrt(zoom);
    bed.width = w * zoom;
    bed.height = h * zoom;
    bed.position.set(-offsetX, -offsetY);
    const g = drawings.clear();
    used = 0;
    for (const [a, b] of frame.food) {
      const x = a * sx - offsetX,
        y = b * sy - offsetY;
      const r = scale * (3.15 + 0.45 * Math.sin(a + b + elapsed * 0.002));
      light(x, y, r * 10, 0x94f55c, 0.47);
      g.circle(x, y, r).fill(0xadf478);
      g.circle(x - 0.7, y - 0.8, r * 0.56).fill(0xe7ffb9);
    }
    if (tick !== frame.tick || tracks.size !== frame.swimmers.length) {
      tick = frame.tick;
      lastTime = performance.now();
      for (const id of tracks.keys())
        if (!frame.swimmers.some((s) => s.id === id)) tracks.delete(id);
      for (const s of frame.swimmers) {
        const t = tracks.get(s.id) || {
          points: [],
          pos: s.pos,
          angle: s.heading,
        };
        t.points.push(s.pos);
        if (t.points.length > 34) t.points.shift();
        tracks.set(s.id, t);
      }
    }
    const blend = frame.paused
      ? 1
      : clamp((performance.now() - lastTime) / 50, 1);
    for (const s of frame.swimmers) {
      const t = tracks.get(s.id);
      if (!t) continue;
      const a = t.points.at(-2) || s.pos;
      t.pos = [
        a[0] + (s.pos[0] - a[0]) * blend,
        a[1] + (s.pos[1] - a[1]) * blend,
      ];
      const diff = s.heading - t.angle;
      t.angle +=
        Math.atan2(Math.sin(diff), Math.cos(diff)) * (frame.paused ? 1 : 0.45);
      const x = t.pos[0] * sx - offsetX,
        y = t.pos[1] * sy - offsetY;
      const color = colors[s.kind];
      const angle = Math.atan2(Math.sin(t.angle) * sy, Math.cos(t.angle) * sx);
      light(x, y, 65 * scale, color, 0.46);
      if (trails) {
        for (let i = 1; i < t.points.length; i++) {
          const prev = t.points[i - 1],
            cur = t.points[i];
          g.moveTo(prev[0] * sx - offsetX, prev[1] * sy - offsetY)
            .lineTo(cur[0] * sx - offsetX, cur[1] * sy - offsetY)
            .stroke({
              color,
              width: scale * (i * 0.075 + 0.5),
              alpha: (0.4 * i) / t.points.length,
            });
        }
      }
      if (s.id === selected?.id) {
        if (senses) {
          for (const beta of [-Math.PI / 3, 0, Math.PI / 3]) {
            const bearing = t.angle + beta;
            // The boundary is a cosine lobe, matching directional sensitivity.
            g.moveTo(x, y);
            for (let i = -16; i <= 16; i++) {
              const u = (i * Math.PI) / 32,
                r = frame.sight * Math.cos(u);
              g.lineTo(
                x + sx * r * Math.cos(bearing + u),
                y + sy * r * Math.sin(bearing + u),
              );
            }
            g.fill({ color, alpha: 0.055 }).stroke({
              color,
              width: 1,
              alpha: 0.28,
            });
          }
        }
        g.circle(x, y, 22 * scale).stroke({
          width: 1.5,
          color: 0xffffff,
          alpha: 0.95,
        });
        for (let a = 0; a < 4; a++) {
          const start = (a * Math.PI) / 2 - 0.24;
          const r = 26 * scale;
          g.moveTo(x + r * Math.cos(start), y + r * Math.sin(start))
            .arc(x, y, r, start, start + 0.48)
            .stroke({ color, width: 2 });
        }
      }
      const since = frame.tick - s.last_meal;
      if (since < 12)
        g.circle(x, y, (14 + since * 2) * scale).stroke({
          color: 0xbcff83,
          alpha: 0.8 - since * 0.06,
          width: 2,
        });
      drawSwimmer(g, s, x, y, angle, scale, elapsed);
    }
    for (let i = used; i < glows.length; i++) glows[i].visible = false;
    if (!drawings.parent) app.stage.addChild(drawings);
    else app.stage.setChildIndex(drawings, app.stage.children.length - 1);
  });
  return () => {
    bed.texture.destroy(true);
    halo.destroy(true);
    app.destroy(true, { children: true });
  };
}
