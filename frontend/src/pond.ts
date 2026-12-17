import { drawSeabed } from "./seabed";
import { Application, Graphics, Sprite, Texture } from "pixi.js";
import {
  kindColor,
  send,
  useLab,
  zoomBy,
  type Point,
  type Predator,
  type Rock,
  type Swimmer,
} from "./lab";

const TAU = Math.PI * 2;
const clamp = (x: number, max: number) => Math.max(0, Math.min(max, x));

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

async function foodTexture(src: string) {
  const img = new Image();
  img.src = src;
  await img.decode();
  return Texture.from(img);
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

function drawPredator(
  g: Graphics,
  p: Predator,
  x: number,
  y: number,
  sx: number,
  sy: number,
  scale: number,
  time: number,
  rocks: Rock[],
  night: boolean,
) {
  const angle = Math.atan2(Math.sin(p.heading) * sy, Math.cos(p.heading) * sx);
  const sight = 165 * (night ? 0.55 : 1);
  const halfCone = 1.31;
  const coneColor = p.chasing ? 0xff4d6d : 0x94a3b8;
  const coneAlpha = p.chasing ? 0.17 : 0.075;

  // Rock-occluded line-of-sight vision cone so hiding behind islands is visually clear.
  g.moveTo(x, y);
  for (let i = -14; i <= 14; i++) {
    const theta = p.heading + (i / 14) * halfCone;
    let r = sight;
    for (const [cx, cy, radius] of rocks) {
      const dx = cx - p.pos[0],
        dy = cy - p.pos[1];
      const along = dx * Math.cos(theta) + dy * Math.sin(theta);
      const disc = radius ** 2 - dx ** 2 - dy ** 2 + along ** 2;
      if (along > 0 && disc >= 0) r = Math.min(r, along - Math.sqrt(disc));
    }
    g.lineTo(x + sx * r * Math.cos(theta), y + sy * r * Math.sin(theta));
  }
  g.closePath()
    .fill({ color: coneColor, alpha: coneAlpha })
    .stroke({ color: coneColor, width: 1, alpha: p.chasing ? 0.6 : 0.24 });

  // Sleek shark/barracuda predator silhouette.
  const bodyColor = p.cooldown > 0 ? 0x9a6b73 : p.chasing ? 0xff4567 : 0xd95b6c;
  const dx = Math.cos(angle) * scale,
    dy = Math.sin(angle) * scale;
  const pt = (a: number, b: number): Point => [
    x + a * dx - b * dy,
    y + a * dy + b * dx,
  ];
  const wag = Math.sin(time * (p.chasing ? 0.022 : 0.012) + p.id * 2.1) * 2.6;

  // Swept tail fin
  g.moveTo(...pt(-10, -2.2))
    .lineTo(...pt(-18, -7.2 + wag))
    .lineTo(...pt(-14, wag * 0.5))
    .lineTo(...pt(-18, 7.2 + wag))
    .lineTo(...pt(-10, 2.2))
    .closePath()
    .fill({ color: bodyColor, alpha: 0.5 })
    .stroke({ color: bodyColor, width: 1.2 * scale, alpha: 0.95 });

  // Angular predator torso + pectoral fins
  g.moveTo(...pt(15, 0))
    .lineTo(...pt(4, -5.2))
    .lineTo(...pt(-1, -12.2))
    .lineTo(...pt(-4.5, -5.2))
    .lineTo(...pt(-11, -2.2))
    .lineTo(...pt(-11, 2.2))
    .lineTo(...pt(-4.5, 5.2))
    .lineTo(...pt(-1, 12.2))
    .lineTo(...pt(4, 5.2))
    .closePath()
    .fill({ color: bodyColor, alpha: 0.42 })
    .stroke({ color: bodyColor, width: 1.5 * scale, alpha: 0.98 });

  // Glowing eyes
  const eyeColor = p.chasing ? 0xfff3a1 : 0xffc7cf;
  g.circle(...pt(9.5, -2.2), 1.4 * scale).fill({ color: eyeColor, alpha: 0.95 });
  g.circle(...pt(9.5, 2.2), 1.4 * scale).fill({ color: eyeColor, alpha: 0.95 });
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
  const color = kindColor(s.kind).pond;
  const dx = Math.cos(angle) * scale,
    dy = Math.sin(angle) * scale;
  const p = (a: number, b: number): Point => [
    x + a * dx - b * dy,
    y + a * dy + b * dx,
  ];
  // Sculpted bioluminescent manta-ray silhouette: broad undulating pectoral wings,
  // short forked caudal fin, twin front eyespots, and a kind-specific dorsal core.
  const phase = time * 0.011 + s.id * 1.7;
  const flap = Math.sin(phase) * 1.15;
  const sway = Math.cos(phase) * 1.0;

  // Short forked tail fin
  g.moveTo(...p(-8.2, -1.7))
    .quadraticCurveTo(...p(-11.5, -3.4 + sway * 0.5), ...p(-15.2, -5.0 + sway))
    .quadraticCurveTo(...p(-12.6, sway * 0.4), ...p(-11.4, sway * 0.3))
    .quadraticCurveTo(...p(-12.6, sway * 0.4), ...p(-15.2, 5.0 + sway))
    .quadraticCurveTo(...p(-11.5, 3.4 + sway * 0.5), ...p(-8.2, 1.7))
    .closePath()
    .fill({ color, alpha: 0.42 })
    .stroke({ color, width: 1.0 * scale, alpha: 0.9 });

  // Broad winged manta body
  g.moveTo(...p(11.2, 0))
    .bezierCurveTo(
      ...p(8.5, -4.4),
      ...p(3.5, -10.8 - flap),
      ...p(-1.4, -10.4 - flap),
    )
    .bezierCurveTo(
      ...p(-4.6, -9.8 - flap * 0.6),
      ...p(-5.4, -3.8),
      ...p(-8.6, -1.7),
    )
    .lineTo(...p(-8.6, 1.7))
    .bezierCurveTo(
      ...p(-5.4, 3.8),
      ...p(-4.6, 9.8 + flap * 0.6),
      ...p(-1.4, 10.4 + flap),
    )
    .bezierCurveTo(...p(3.5, 10.8 + flap), ...p(8.5, 4.4), ...p(11.2, 0))
    .closePath()
    .fill({ color, alpha: 0.32 })
    .stroke({ color, width: 1.3 * scale, alpha: 0.95 });

  // Wing vein highlights
  for (const sign of [-1, 1]) {
    g.moveTo(...p(4.2, sign * 2.2))
      .quadraticCurveTo(
        ...p(1.5, sign * (6.2 + flap * 0.6)),
        ...p(-1.6, sign * (8.4 + flap * 0.85)),
      )
      .stroke({ color: 0xffffff, alpha: 0.42, width: 0.85 * scale });
  }

  // Central translucent carapace ridge
  g.moveTo(...p(8.6, 0))
    .quadraticCurveTo(...p(2.0, -3.4), ...p(-6.2, 0))
    .quadraticCurveTo(...p(2.0, 3.4), ...p(8.6, 0))
    .closePath()
    .fill({ color: 0x102537, alpha: 0.72 })
    .stroke({ color, width: 0.9 * scale, alpha: 0.75 });

  // Subtle dorsal neural motif by type
  if (s.kind === "hybrid") {
    for (const sign of [-1, 1]) {
      g.circle(...p(0.6, sign * 1.65), 1.45 * scale).fill({
        color: sign < 0 ? 0xffb47c : color,
        alpha: 0.95,
      });
    }
  } else if (s.kind === "predictive") {
    g.circle(...p(0.8, 0), 2.5 * scale).stroke({
      color: 0xffffff,
      width: 0.9 * scale,
      alpha: 0.85,
    });
    g.circle(...p(0.8, 0), 1.15 * scale).fill({ color: 0xf4f0ff, alpha: 0.95 });
  } else if (s.kind === "adaptive") {
    g.circle(...p(2.4, 0), 1.2 * scale).fill({ color: 0xe6ffff, alpha: 0.92 });
    g.circle(...p(-1.4, 0), 1.0 * scale).fill({ color, alpha: 0.9 });
  } else {
    g.circle(...p(1.0, 0), 1.45 * scale).fill({ color: 0xfff0dc, alpha: 0.92 });
  }

  // Twin forward eyespots
  for (const sign of [-1, 1]) {
    g.circle(...p(6.4, sign * 2.35), 1.45 * scale).fill({
      color: 0x0d1f30,
      alpha: 0.95,
    });
    g.circle(...p(6.8, sign * 2.2), 0.72 * scale).fill({
      color: 0xf4feff,
      alpha: 0.95,
    });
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
  const [algae, spores, poison] = await Promise.all([
    foodTexture("/algae.svg"),
    foodTexture("/spores.svg"),
    foodTexture("/poison.svg"),
  ]);
  const bed = new Sprite();
  let bedKey = "";
  const seabeds = new Map<boolean, Texture>();
  const meals: Sprite[] = [];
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
        food_kind: placing,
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
    const env = frame.settings.environment;
    const autumn = (env === "seasonal" || env === "arena") && frame.season % 2 === 0;
    const key = env + ":" + frame.rocks.length;
    if (key !== bedKey) {
      for (const texture of seabeds.values()) texture.destroy(true);
      seabeds.clear();
      bedKey = key;
    }
    // Keep both seasonal textures for rapid swaps at high playback speeds.
    let texture = seabeds.get(autumn);
    if (!texture) {
      texture = painted(1260, 900, (c) =>
        drawSeabed(c.canvas, env, frame.rocks, autumn),
      );
      seabeds.set(autumn, texture);
    }
    bed.texture = texture;
    bed.tint = frame.night ? 0x5568ae : 0xffffff;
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
    if (env === "tidal" && frame.settings.current_speed > 0) {
      for (let j = 0; j < 90; j++) {
        const a = (j * 137.5) % frame.width,
          b = (j * 43.7) % frame.height;
        const drift =
          frame.settings.current_speed *
          Math.sin((Math.PI * b) / frame.height) ** 2;
        const x = ((a + drift * frame.tick) % frame.width) * sx - offsetX,
          y = b * sy - offsetY;
        const length = (5 + drift * 24) * sx;
        g.moveTo(x - length, y)
          .quadraticCurveTo(x - length * 0.4, y + Math.sin(j) * scale * 3, x, y)
          .stroke({ color: 0xa6dafe, width: 0.9, alpha: 0.32 });
        g.circle(x, y, 1.1 * scale).fill({ color: 0x9bdbfc, alpha: 0.45 });
      }
    }
    for (const [i, [a, b]] of frame.food.entries()) {
      const x = a * sx - offsetX,
        y = b * sy - offsetY;
      const pod = frame.food_types[i] === "spores";
      const toxic = frame.food_types[i] === "poison";
      const size = scale * (toxic ? 14 : pod ? 9 : 12);
      const tint = toxic ? 0xff7899 : pod ? 0xf0c675 : 0xa9db89;
      light(x, y, size * 2, tint, frame.night ? 0.38 : 0.22);
      if (frame.settings.food_speed) {
        const dir = frame.food_headings[i];
        const length = 7 + 6 * frame.settings.food_speed;
        g.moveTo(x, y)
          .lineTo(
            x - Math.cos(dir) * length * sx,
            y - Math.sin(dir) * length * sy,
          )
          .stroke({ color: tint, width: 1, alpha: 0.45 });
      }
      if (
        frame.paused &&
        frame.intervention === "place" &&
        i === frame.food.length - 1
      ) {
        g.circle(x, y, size * 0.85).stroke({ color: 0xffffff, width: 1.6 });
      }
      if (!meals[i]) {
        const item = new Sprite();
        item.anchor.set(0.5);
        meals.push(item);
        app.stage.addChild(item);
      }
      const item = meals[i];
      item.texture = toxic ? poison : pod ? spores : algae;
      item.visible = true;
      item.position.set(x, y);
      item.rotation =
        frame.food_headings[i] ??
        1.65 * Math.sin(b * 12) + 0.14 * Math.sin(b + elapsed * 0.002);
      item.width = item.height = size;
    }
    for (let i = frame.food.length; i < meals.length; i++)
      meals[i].visible = false;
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
        if (Math.abs(t.pos[0] - s.pos[0]) > frame.width / 2)
          t.points.length = 0;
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
      if (state.visit?.id === s.id) {
        host.style.setProperty("--gift-x", clamp(x, w) + "px");
        host.style.setProperty("--gift-y", clamp(y, h) + "px");
      }
      const color = kindColor(s.kind).pond;
      const angle = Math.atan2(Math.sin(t.angle) * sy, Math.cos(t.angle) * sx);
      light(x, y, 42 * scale, color, 0.17);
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
          const spread = (s.spread * Math.PI) / 180;
          for (const beta of [-spread, 0, spread]) {
            const bearing = t.angle + beta;
            // The boundary is a cosine lobe, matching directional sensitivity.
            g.moveTo(x, y);
            for (let i = -16; i <= 16; i++) {
              const u = (i * Math.PI) / 32,
                theta = bearing + u;
              let r = frame.sight * Math.cos(u);
              for (const [cx, cy, radius] of frame.rocks) {
                const dx = cx - t.pos[0],
                  dy = cy - t.pos[1];
                const along = dx * Math.cos(theta) + dy * Math.sin(theta);
                const disc = radius ** 2 - dx ** 2 - dy ** 2 + along ** 2;
                if (along > 0 && disc >= 0)
                  r = Math.min(r, along - Math.sqrt(disc));
              }
              g.lineTo(
                x + sx * r * Math.cos(bearing + u),
                y + sy * r * Math.sin(bearing + u),
              );
            }
            g.fill({ color, alpha: frame.paused ? 0.115 : 0.055 }).stroke({
              color,
              width: 1,
              alpha: frame.paused ? 0.75 : 0.35,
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
          color: s.last_poison === s.last_meal ? 0xff7296 : 0xbcff83,
          alpha: 0.8 - since * 0.06,
          width: 2,
        });
      drawSwimmer(g, s, x, y, angle, scale, elapsed);
      // Show stashed food items orbiting tightly behind the swimmer's dorsal ridge.
      if (s.pouch && s.pouch.length > 0) {
        const dx = Math.cos(angle) * scale,
          dy = Math.sin(angle) * scale;
        s.pouch.forEach(([fkind], idx) => {
          const spread = (idx - (s.pouch!.length - 1) / 2) * 4.2;
          const px = x - 5 * dx - spread * dy;
          const py = y - 5 * dy + spread * dx;
          const dotColor =
            fkind === "poison"
              ? 0xff6b8b
              : fkind === "spores"
                ? 0xf0c675
                : 0xa9db89;
          g.circle(px, py, 2.2 * scale)
            .fill({ color: dotColor, alpha: 0.95 })
            .stroke({ color: 0x0b1724, width: 0.8 * scale });
        });
      }
    }
    for (const p of frame.predators || []) {
      const px = p.pos[0] * sx - offsetX,
        py = p.pos[1] * sy - offsetY;
      light(px, py, 56 * scale, p.chasing ? 0xff4567 : 0xd95b6c, p.chasing ? 0.28 : 0.14);
      drawPredator(g, p, px, py, sx, sy, scale, elapsed, frame.rocks, frame.night);
    }
    for (let i = used; i < glows.length; i++) glows[i].visible = false;
    if (!drawings.parent) app.stage.addChild(drawings);
    else app.stage.setChildIndex(drawings, app.stage.children.length - 1);
  });
  return () => {
    for (const texture of seabeds.values()) texture.destroy(true);
    algae.destroy(true);
    spores.destroy(true);
    poison.destroy(true);
    halo.destroy(true);
    app.destroy(true, { children: true });
  };
}
