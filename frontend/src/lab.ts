import { create } from "zustand";

export type Point = [number, number];
export type Kind = "instinct" | "adaptive";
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
  settings: Record<string, number>;
  width: number;
  height: number;
  sight: number;
  capacity: number;
  swimmers: Swimmer[];
  food: Point[];
  selected: number | null;
  brain: Brain | null;
  metrics: Metric;
};
type Store = {
  frame?: Frame;
  history: Metric[];
  error: string;
  offline: boolean;
  trails: boolean;
  senses: boolean;
  placing: boolean;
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
    update({ frame, history });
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
