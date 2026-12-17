import { create } from "zustand";
import standard from "../../configs/signals.json";
import type { Trial } from "./Signals";
import type { Report } from "./Learning";

export type Point = [number, number];
export type BuiltinKind = "hybrid" | "predictive" | "adaptive" | "instinct";
export type HybridLearner = "adaptive" | "predictive";
export type Kind = string;
export type Environment =
  "pond" | "archipelago" | "seasonal" | "tidal" | "veil" | "arena";
export type FoodKind = "algae" | "spores" | "poison";
export type Abundance = "lean" | "balanced" | "bountiful";
export type Activation = "tanh" | "relu";
export type Plasticity = "output" | "all";
export type PresetMode = "easy" | "medium" | "hard";

export type Preset = {
  id: string;
  name: string;
  mode: PresetMode;
  summary: string;
  environment: Environment;
  settings: Record<string, unknown>;
  source: "builtin" | "file" | "session";
};

export const MAX_LAYERS = 4;
export const MAX_UNITS = 128;

export const BUILTIN_KINDS: BuiltinKind[] = [
  "hybrid",
  "predictive",
  "adaptive",
  "instinct",
];

export const KIND_COLORS: Record<
  string,
  { ui: string; chart: string; pond: number }
> = {
  apex: { ui: "#0d7c58", chart: "#10b981", pond: 0x34f5a8 },
  hybrid: { ui: "#b8236b", chart: "#d63384", pond: 0xff70b8 },
  predictive: { ui: "#6243c2", chart: "#7c5ce6", pond: 0xb197ff },
  adaptive: { ui: "#046577", chart: "#058e88", pond: 0x61dfeb },
  instinct: { ui: "#a0481d", chart: "#df7036", pond: 0xffb47c },
};

const CUSTOM_PALETTE = [
  { ui: "#13734a", chart: "#189962", pond: 0x4ef0a8 },
  { ui: "#8a5a00", chart: "#c4841d", pond: 0xffd166 },
  { ui: "#2d5a88", chart: "#3b82c4", pond: 0x7bc2ff },
];

export function kindColor(kind: string) {
  if (kind in KIND_COLORS) return KIND_COLORS[kind];
  let hash = 0;
  for (let i = 0; i < kind.length; i++)
    hash = (hash * 31 + kind.charCodeAt(i)) | 0;
  return CUSTOM_PALETTE[Math.abs(hash) % CUSTOM_PALETTE.length];
}

export function kindClass(kind: string) {
  return kind in KIND_COLORS ? kind : "custom-kind";
}

export type InstinctConfig = {
  count: number;
  hidden: number[];
  activation: Activation;
};

export type AdaptiveConfig = InstinctConfig & {
  plastic: Plasticity;
  rate: number;
  trace_decay: number;
};

export type PredictiveConfig = InstinctConfig & {
  plastic: Plasticity;
  actor_rate: number;
  critic_rate: number;
  discount: number;
  trace_decay: number;
};

export type HybridConfig = {
  count: number;
  learner: HybridLearner;
  instinct_hidden: number[];
  instinct_activation: Activation;
  learner_hidden: number[];
  learner_activation: Activation;
  plastic: Plasticity;
  beta: number;
  rate: number;
  actor_rate: number;
  critic_rate: number;
  discount: number;
  trace_decay: number;
};

export type CustomConfig = {
  count: number;
  brain: string;
  params: Record<string, unknown>;
};

export type ApexRewardConfig = {
  energy: number;
  death_penalty: number;
  survival_bonus: number;
  forage_shaping: number;
  novelty_bonus: number;
  collision_penalty: number;
  effort_penalty: number;
};

export type ApexArch = string;

export type ApexConfig = {
  count: number;
  arch: ApexArch;
  d_model: number;
  n_heads: number;
  n_layers: number;
  hidden: number[];
  frame_stack: number;
  buffer_size: number;
  lr: number;
  gamma: number;
  tau: number;
  alpha: number;
  auto_alpha: boolean;
  batch_size: number;
  train_every: number;
  updates_per_step: number;
  learning_starts: number;
  respawn_mutation: number;
  rewards: ApexRewardConfig;
};

export type ApexEpisode = {
  episode: number;
  start_tick: number;
  end_tick: number;
  steps: number;
  meals: number;
  spores: number;
  poisons: number;
  stored: number;
  stored_poisons: number;
  ate_stored: number;
  collisions: number;
  predator_chases: number;
  predator_hits: number;
  predator_escapes: number;
  total_return: number;
  mean_q: number;
  alpha: number;
  critic_loss: number | null;
  updates: number;
};

export type ApexTelemetry = {
  device: string;
  arch: ApexArch;
  d_model: number;
  n_heads: number;
  n_layers: number;
  attention: Record<string, number>;
  episode: number;
  episode_steps: number;
  episode_return: number;
  episode_meals: number;
  episode_poisons: number;
  episode_stored: number;
  episode_stored_poisons: number;
  episode_ate_stored: number;
  episode_collisions: number;
  episode_predator_chases: number;
  episode_predator_hits: number;
  episode_predator_escapes: number;
  buffer_size: number;
  buffer_capacity: number;
  updates: number;
  alpha: number;
  q_value: number | null;
  actor_loss: number | null;
  critic_loss: number | null;
  entropy: number | null;
  rnd_loss: number | null;
  reward_breakdown: Record<string, number>;
  recent_mean_steps: number;
  recent_mean_return: number;
  best_steps: number;
  episodes: ApexEpisode[];
};

export type Conditions = {
  poison_rate: number;
  food_speed: number;
  phase_steps: number;
  memory: boolean;
  evolve_sensors: boolean;
};

export type Rock = [number, number, number];

export type Predator = {
  id: number;
  pos: Point;
  heading: number;
  speed: number;
  chasing: boolean;
  target_id: number | null;
  lose_timer: number;
  cooldown: number;
};

export type Swimmer = {
  memory: [number, number, number];
  pouch?: [FoodKind, number][];
  sent?: number;
  heard?: number;
  id: number;
  kind: Kind;
  pos: Point;
  heading: number;
  speed: number;
  energy: number;
  generation: number;
  age: number;
  meals: number;
  spore_meals: number;
  poison_meals: number;
  last_poison: number;
  sight: number;
  spread: number;
  offspring: number;
  last_meal: number;
};

export type ConnectionLayer = {
  total: number;
  shown: number;
  edges: [number, number, number, number][];
};

export type Brain = {
  inputs: number[];
  layers: number[][];
  outputs: number[];
  muted: boolean[][];
  activation: string;
  connections: ConnectionLayer[];
  value: number | null;
  params: number;
  plastic: number;
  hybrid?: {
    beta: number;
    learner: HybridLearner;
    instinct: Brain;
    learner_net: Brain;
  };
};

export type EquationTerm = {
  name: string;
  meaning: string;
  value: string;
};

export type Equations = {
  summary: {
    id: number;
    kind: string;
    architecture: string;
    params: number;
    plastic: number;
    value: number | null;
    reward: number | null;
    td_error: number | null;
    beta?: number | null;
    learner?: HybridLearner;
  };
  sections: { title: string; lines: string[] }[];
  terms: Record<string, EquationTerm>;
};

export type Metric = Record<string, number>;

export type Settings = Conditions & {
  signs: number;
  frozen: boolean;
  abundance: Abundance;
  predators: number;
  storage_cap: number;
  environment: Environment;
  instinct: InstinctConfig;
  adaptive: AdaptiveConfig;
  predictive: PredictiveConfig;
  hybrid: HybridConfig;
  apex: ApexConfig;
  custom: Record<string, CustomConfig>;
} & Record<
    | "seed"
    | "rock_count"
    | "season_steps"
    | "current_speed"
    | "nutrition"
    | "spore_energy"
    | "food"
    | "regen"
    | "living"
    | "movement"
    | "thinking"
    | "learning"
    | "mutation",
    number
  >;

export type Frame = {
  tick: number;
  speed: number;
  paused: boolean;
  revision: number;
  settings: Settings;
  presets: Preset[];
  registered_brains: string[];
  registered_apex_encoders?: string[];
  width: number;
  height: number;
  sight: number;
  night: boolean;
  rescue?: {
    angel: "Solal" | "Malyavan";
    id: number;
    gain: number;
    newcomer: boolean;
  };
  intervention?: "mute" | "place" | "step";
  food_headings: number[];
  capacity: number;
  swimmers: Swimmer[];
  predators: Predator[];
  food: Point[];
  food_types: FoodKind[];
  food_values: Record<FoodKind, number>;
  rocks: Rock[];
  season: number;
  remaining: number;
  selected: number | null;
  brain: Brain | null;
  equations: Equations | null;
  apex: ApexTelemetry | null;
  metrics: Metric;
};

type Store = {
  frame?: Frame;
  visit?: NonNullable<Frame["rescue"]> & { start: number };
  report?: Report;
  trial?: Trial | "pending";
  comparison?: { outputs: number[]; label: string };
  history: Metric[];
  error: string;
  offline: boolean;
  trails: boolean;
  senses: boolean;
  placing: FoodKind | false;
  zoom: number;
  follow: boolean;
};

export const useLab = create<Store>(() => ({
  history: [],
  error: "",
  offline: false,
  trails: true,
  senses: true,
  placing: false,
  zoom: 1,
  follow: false,
}));

export const update = useLab.setState;
let socket: WebSocket;

function muteLabel(before: boolean[][], after: boolean[][]): string {
  for (let l = 0; l < after.length; l++) {
    for (let i = 0; i < after[l].length; i++) {
      if (after[l][i] !== before[l]?.[i]) {
        const prefix =
          after.length > 1 ? `L${l + 1} · Neuron ${i + 1}` : `Neuron ${i + 1}`;
        return `${prefix} ${after[l][i] ? "muted" : "enabled"}`;
      }
    }
  }
  return "Neuron updated";
}

export function connect() {
  socket = new WebSocket(
    (location.protocol === "https:" ? "wss://" : "ws://") +
      location.host +
      "/ws",
  );
  socket.onopen = () => {
    update({ offline: false, history: [], frame: undefined, error: "" });
    send("reset", { fresh: true, changes: standard });
  };
  socket.onclose = () => update({ offline: true });
  socket.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.error) return update({ error: data.error, trial: undefined });
    if (data.comparison_signals)
      return update({ trial: data.comparison_signals });
    if (data.report) return update({ report: data.report });
    if (data.snapshot) {
      const link = document.createElement("a");
      link.download =
        "evolab-" +
        data.snapshot.settings.seed +
        "-" +
        data.snapshot.tick +
        ".json";
      link.href = URL.createObjectURL(
        new Blob([JSON.stringify(data.snapshot)], { type: "application/json" }),
      );
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
      return;
    }
    const frame: Frame = data;
    if (frame.settings?.hybrid === undefined) {
      socket.close();
      update({
        error:
          "This server uses an older engine. Restart EvoLab or open the updated server.",
      });
      return;
    }
    const prev = useLab.getState();
    let history = prev.history;
    if (prev.frame?.revision !== frame.revision) {
      history = [];
      update({ zoom: 1, follow: false, placing: false, report: undefined });
    }
    if (!history.length || frame.tick - history.at(-1)!.tick >= 5) {
      history = history.slice(-239).concat(frame.metrics);
    } else if (frame.tick === history.at(-1)!.tick) {
      history = history.slice(0, -1).concat(frame.metrics);
    }
    const old = prev.frame;
    let comparison;
    if (
      frame.paused &&
      old?.paused &&
      old.brain &&
      old.selected === frame.selected &&
      frame.intervention
    ) {
      const label =
        frame.intervention === "place"
          ? old.food.length === old.settings.food
            ? "Oldest food replaced"
            : "Food placed"
          : frame.intervention === "mute" && frame.brain
            ? muteLabel(old.brain.muted, frame.brain.muted)
            : "One step later";
      comparison = { outputs: old.brain.outputs, label };
    }
    const visit = frame.rescue
      ? { ...frame.rescue, start: performance.now() }
      : old?.revision === frame.revision
        ? prev.visit
        : undefined;
    update({ frame, history, comparison, visit });
  };
}

export function send(op: string, values: Record<string, unknown> = {}) {
  if (socket.readyState === WebSocket.OPEN)
    socket.send(JSON.stringify({ op, ...values }));
}

export function zoomBy(delta: number) {
  const zoom = Math.min(3, Math.max(1, useLab.getState().zoom + delta));
  update(zoom === 1 ? { zoom, follow: false } : { zoom });
}
