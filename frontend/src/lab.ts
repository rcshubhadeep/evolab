import { create } from "zustand";

export type Point = [number, number];
export type Kind = "instinct" | "adaptive";
export type Environment = "pond" | "archipelago" | "seasonal" | "tidal";
export type FoodKind = "algae" | "spores" | "poison";
export type Conditions = {
  poison_rate: number;
  food_speed: number;
  phase_steps: number;
  memory: boolean;
  evolve_sensors: boolean;
};
export type Rock = [number, number, number];
export type Swimmer = {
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
export type Brain = {
  hidden: number[];
  inputs: number[];
  outputs: number[];
  muted: boolean[];
  sensory: number[][];
  motor: number[][];
};
export type Metric = Record<
  | "tick"
  | "energy"
  | "instinct"
  | "adaptive"
  | "meals"
  | "spore_meals"
  | "poison_meals"
  | "mean_sight"
  | "mean_spread"
  | "births"
  | "deaths"
  | "food",
  number
>;
export type Frame = {
  tick: number;
  speed: number;
  paused: boolean;
  revision: number;
  settings: Conditions & { environment: Environment } & Record<
      | "initial_adaptive"
      | "initial_instinct"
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
  width: number;
  height: number;
  sight: number;
  night: boolean;
  intervention?: "mute" | "place" | "step";
  food_headings: number[];
  capacity: number;
  swimmers: Swimmer[];
  food: Point[];
  food_types: FoodKind[];
  food_values: Record<FoodKind, number>;
  rocks: Rock[];
  season: number;
  remaining: number;
  selected: number | null;
  brain: Brain | null;
  metrics: Metric;
};
type Store = {
  frame?: Frame;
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

export function connect() {
  socket = new WebSocket(
    (location.protocol === "https:" ? "wss://" : "ws://") +
      location.host +
      "/ws",
  );
  socket.onopen = () =>
    update({ offline: false, history: [], frame: undefined, error: "" });
  socket.onclose = () => update({ offline: true });
  socket.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.error) return update({ error: data.error });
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
    if (frame.night === undefined) {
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
      update({ zoom: 1, follow: false, placing: false });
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
      const index =
        frame.brain?.muted.findIndex((m, i) => m !== old.brain!.muted[i]) ?? -1;
      const label =
        frame.intervention === "place"
          ? old.food.length === old.settings.food
            ? "Oldest food replaced"
            : "Food placed"
          : frame.intervention === "mute"
            ? `Neuron ${index + 1} ${frame.brain?.muted[index] ? "muted" : "enabled"}`
            : "One step later";
      comparison = { outputs: old.brain.outputs, label };
    }
    update({ frame, history, comparison });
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
