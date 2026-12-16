import type { Environment, Rock } from "./lab";

// The water column and submerged terrain are purely visual. All collision
// boundaries come from the frame, in the same coordinates as the swimmers.
type RGB = [number, number, number];
type Palette = [RGB, RGB, RGB];
const palettes: Record<Environment | "autumn", Palette> = {
  pond: [
    [7, 22, 35],
    [16, 52, 65],
    [41, 92, 94],
  ],
  archipelago: [
    [5, 24, 42],
    [13, 64, 85],
    [55, 144, 147],
  ],
  seasonal: [
    [9, 29, 40],
    [22, 66, 66],
    [94, 113, 76],
  ],
  autumn: [
    [19, 26, 43],
    [62, 56, 67],
    [153, 100, 62],
  ],
  veil: [
    [9, 17, 32],
    [30, 46, 71],
    [81, 92, 127],
  ],
  tidal: [
    [5, 20, 41],
    [20, 49, 85],
    [62, 112, 142],
  ],
  arena: [
    [7, 19, 36],
    [18, 56, 74],
    [48, 128, 122],
  ],
};

// Repeatable, smooth value noise. It never consumes the engine's random stream.
const grid = new Float32Array(256 * 256);
let seed = 21907;
for (let i = 0; i < grid.length; i++) {
  seed = (seed * 16807) % 2147483647;
  grid[i] = seed / 1073741824 - 1;
}
const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const unit = (x: number) => Math.min(1, Math.max(0, x));
const smooth = (x: number) => x * x * (3 - 2 * x);

function noise(x: number, y: number) {
  const a = Math.floor(x),
    b = Math.floor(y);
  const u = smooth(x - a),
    v = smooth(y - b);
  const i = a & 255,
    j = (a + 1) & 255;
  const top = (b & 255) << 8,
    bottom = ((b + 1) & 255) << 8;
  return mix(
    mix(grid[top + i], grid[top + j], u),
    mix(grid[bottom + i], grid[bottom + j], u),
    v,
  );
}

// Distance to the nearest bank, normalized by radius. Evaluate only inside
// each rock's bounding box so adding islands doesn't multiply the frame cost.
function banks(w: number, h: number, rocks: Rock[]) {
  const field = new Float32Array(w * h).fill(2);
  for (const [cx, cy, r] of rocks) {
    const left = Math.max(0, Math.floor(((cx - 2 * r) * w) / 840));
    const right = Math.min(w, Math.ceil(((cx + 2 * r) * w) / 840));
    const top = Math.max(0, Math.floor(((cy - 2 * r) * h) / 600));
    const bottom = Math.min(h, Math.ceil(((cy + 2 * r) * h) / 600));
    for (let j = top; j < bottom; j++) {
      const dy = ((j * 600) / h - cy) / r;
      for (let i = left; i < right; i++) {
        const dx = ((i * 840) / w - cx) / r;
        field[j * w + i] = Math.min(
          field[j * w + i],
          Math.sqrt(dx * dx + dy * dy),
        );
      }
    }
  }
  return field;
}

export function drawSeabed(
  canvas: HTMLCanvasElement,
  env: Environment,
  rocks: Rock[],
  autumn = false,
) {
  const { width: w, height: h } = canvas;
  const c = canvas.getContext("2d")!;
  const image = c.createImageData(w, h);
  const rgb = image.data;
  const [deep, mid, shelf] = palettes[autumn ? "autumn" : env];
  const radius = banks(w, h, rocks);
  const relief = new Float32Array(w * h);
  const arch = env === "archipelago" || env === "arena",
    tide = env === "tidal",
    lagoon = env === "seasonal";
  for (let j = 0; j < h; j++) {
    const y = (j * 600) / h;
    for (let i = 0; i < w; i++) {
      const index = j * w + i,
        x = (i * 840) / w;
      const u = x / 117,
        v = y / 117;
      const a = noise(u, v),
        b = noise(u + 67, v + 35);
      const p = u + 0.44 * b,
        q = v + 0.44 * a;
      const coarse = noise(2 * p, 2 * q);
      const crags =
        noise(5 * p, 5 * q) +
        0.54 * noise(11 * q, 11 * p) +
        0.28 * noise(23 * p, 23 * q);
      const detail =
        noise(0.53 * x, 0.53 * y) + 0.5 * noise(x * 1.36, y * 1.36);
      const grain = grid[(i * 73 + j * 719) & 65535];
      const edge = Math.max(Math.abs(x - 420) / 420, Math.abs(y - 300) / 300);
      const bank = radius[index];
      let z = 0.3 + 0.14 * a + 0.085 * coarse + 0.047 * crags;
      if (arch) {
        // Broken ridgelines rise inside the physical edge. A thin intertidal
        // shelf and a dark drop-off make the collision radius easy to read.
        const coast = bank + 0.055 * crags + 0.018 * detail;
        z += 0.58 * unit((1.85 - coast) / 0.85) ** 2;
        if (bank < 1) {
          const ridge = Math.abs(
            noise(0.064 * x + 0.7 * b, 0.054 * y + 0.4 * a),
          );
          z =
            1.1 +
            0.24 * (1 - bank) +
            0.17 * crags +
            0.13 * coarse -
            0.24 * ridge +
            0.075 * detail;
          z = Math.max(1.02, z);
        } else {
          z = Math.min(0.94, z);
        }
      } else if (tide) {
        // Longitudinal sand waves and branching channels along the banks.
        const row = y + 24 * noise(0.55 * u, v) + 10 * coarse + 4 * crags;
        const current = noise(x / 230, row / 23);
        z =
          0.24 +
          0.43 * ((y - 300) / 300) ** 2 +
          0.14 * current +
          0.09 * noise(x / 97, row / 10) +
          0.04 * Math.sin(row * 0.65 + current * 4) +
          0.04 * b;
      } else if (lagoon) {
        const estuary = Math.abs(
          noise(p * 0.95 + 41, q * 0.95) + 0.14 * coarse + 0.04 * crags,
        );
        z =
          0.13 +
          0.48 * estuary +
          0.18 * unit(edge - 0.28) +
          0.1 * crags +
          0.12 * coarse;
      } else {
        z += 0.32 * edge ** 4 + 0.09 * b;
      }
      relief[index] = z + 0.013 * detail + 0.009 * grain;
    }
  }
  for (let j = 0; j < h; j++) {
    for (let i = 0; i < w; i++) {
      const k = j * w + i,
        z = relief[k];
      const slope =
        relief[i ? k - 1 : k] +
        relief[j ? k - w : k] -
        relief[i + 1 < w ? k + 1 : k] -
        relief[j + 1 < h ? k + w : k];
      const grain = grid[(k * 1171) & 65535];
      const rock = radius[k] < 1;
      const t = rock ? unit((z - 0.97) * 1.85) : unit(z) * 2;
      const low = rock ? [49, 68, 75] : t < 1 ? deep : mid;
      const high = rock ? [165, 169, 154] : t < 1 ? mid : shelf;
      const shade = rock
        ? Math.tanh(slope * 5) * 49 + grain * 9
        : Math.tanh(slope * 4) * 7 + grain * 2;
      // Fine isobaths are strongest along the shallower shelves.
      const contour =
        !rock && Math.abs(z * 7 - Math.round(z * 7)) < 0.04 ? z * 14 : 0;
      const light = shade + contour;
      for (let channel = 0; channel < 3; channel++)
        rgb[4 * k + channel] =
          mix(low[channel], high[channel], t > 1 ? t - 1 : t) + light;
      rgb[4 * k + 3] = 255;
    }
  }
  c.putImageData(image, 0, 0);
  c.save();
  c.scale(w / 840, h / 600);
  for (const [x, y, r] of rocks) {
    c.beginPath();
    c.arc(x, y, r, 0, Math.PI * 2);
    c.lineWidth = 1;
    c.strokeStyle = "rgba(199,241,231,.52)";
    c.stroke();
  }
  // A faint layer of suspended sediment gives depth even in open water.
  for (let i = 0; i < 1350; i++) {
    const x = (grid[i] + 1) * 420,
      y = (grid[i + 2000] + 1) * 300;
    c.fillStyle = "rgba(209,235,237,.24)";
    const size = 0.25 + 0.46 * (grid[i + 4000] + 1);
    c.fillRect(x, y, size, size);
  }
  c.restore();
}
