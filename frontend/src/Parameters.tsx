import { useEffect, useRef, useState, type CSSProperties } from "react";
import { BookOpen, X } from "lucide-react";
import parameters from "../../src/evolab/parameters.json";
import { send, type Frame } from "./lab";

export type Key = keyof typeof parameters;
const ranges: Record<Key, [number, number, number]> = {
  food: [0, 300, 5],
  regen: [0, 20, 0.5],
  nutrition: [1, 60, 1],
  spore_energy: [1, 60, 1],
  current_speed: [0, 3, 0.1],
  living: [0, 0.5, 0.01],
  movement: [0, 0.1, 0.005],
  thinking: [0, 0.04, 0.001],
  learning: [0, 5, 0.05],
  mutation: [0, 0.3, 0.01],
};

// The food sliders follow the species. The config keys follow the season-one values.
function control(name: Key, frame: Frame) {
  const env = frame.settings.environment;
  const swapped =
    (env === "seasonal" || env === "arena") && frame.season % 2 === 0;
  const key =
    swapped && name === "nutrition"
      ? "spore_energy"
      : swapped && name === "spore_energy"
        ? "nutrition"
        : name;
  const label =
    name === "nutrition" && env !== "pond" && env !== "veil"
      ? "Algae energy"
      : parameters[name].label;
  return { key, label, value: frame.settings[key] };
}

export function inputCount(settings: Frame["settings"]) {
  const base =
    settings.environment === "pond" || settings.environment === "veil"
      ? 6
      : settings.environment === "archipelago" ||
          settings.environment === "arena"
        ? 12
        : 9;
  return (
    base +
    3 *
      (Number(settings.environment !== "veil" && settings.poison_rate > 0) +
        Number(settings.memory) +
        Number(settings.predators > 0)) +
    Number(settings.storage_cap > 0)
  );
}

export function weightCounts(
  inputs: number,
  hidden: number[],
  hasValue: boolean,
  plastic: "none" | "output" | "all",
  outputs = 3,
) {
  const dims = [inputs, ...hidden, outputs];
  let total = 0;
  for (let i = 0; i < dims.length - 1; i++) {
    total += (dims[i] + 1) * dims[i + 1];
  }
  const lastIn = hidden.length ? hidden.at(-1)! : inputs;
  const outWeights = (lastIn + 1) * outputs;
  const valWeights = hasValue ? lastIn + 1 : 0;
  total += valWeights;
  const plasticWeights =
    plastic === "none"
      ? 0
      : plastic === "output"
        ? outWeights + valWeights
        : total;
  const hiddenUnits = hidden.reduce((sum, n) => sum + n, 0);
  return { total, plastic: plasticWeights, hiddenUnits };
}

export function hybridWeightCounts(
  inputs: number,
  cfg: Frame["settings"]["hybrid"],
  outputs = 3,
) {
  const inst = weightCounts(
    inputs,
    cfg.instinct_hidden,
    false,
    "none",
    outputs,
  );
  const lrn = weightCounts(
    inputs,
    cfg.learner_hidden,
    cfg.learner === "predictive",
    cfg.plastic,
    outputs,
  );
  return {
    total: inst.total + lrn.total,
    plastic: lrn.plastic,
    hiddenUnits: inst.hiddenUnits + lrn.hiddenUnits,
    instinct: inst,
    learner: lrn,
  };
}

function example(name: Key, f: Frame) {
  const { value } = control(name, f);
  const { living, movement, thinking, learning } = f.settings;
  const round = (n: number) => Number(n.toFixed(4));
  const inputs = inputCount(f.settings);
  const base = (n: number) => (f.settings.signs === 30 ? Math.ceil(n / 10) : n);
  const adap = weightCounts(
    inputs,
    f.settings.adaptive.hidden.map(base),
    false,
    f.settings.adaptive.plastic,
  );
  const pred = weightCounts(
    inputs,
    f.settings.predictive.hidden.map(base),
    true,
    f.settings.predictive.plastic,
  );
  switch (name) {
    case "food":
      return `There are ${f.metrics.food} items in the water, with room for ${value - f.metrics.food} more.`;
    case "regen":
      return `While there is room, each step has a ${round(value * 5)}% chance of adding one item.`;
    case "nutrition":
    case "spore_energy": {
      const food = name === "spore_energy" ? "spore" : "algae";
      return `One ${food} meal adds ${value} energy before the 200 cap, reinforces Adaptive by ${round((f.settings.adaptive.rate * value) / 25)} × trace, and adds +${value} to Predictive's step reward.`;
    }
    case "learning": {
      const aCost = round((learning * adap.plastic) / 1000);
      const pCost = round((learning * pred.plastic) / 1000);
      return `Each step, Adaptive pays ${aCost} energy (${adap.plastic} plastic weights) and Predictive pays ${pCost} energy (${pred.plastic} plastic weights). Instinct pays 0.`;
    }
    case "current_speed":
      return `In 20 steps a food item on the center line drifts ${round(value * 20)} units east.`;
    case "mutation":
      return value === 0
        ? "Newborns get exact copies of their parent's birth weights. Random exploration can still produce different behavior."
        : `About 68% of weight changes fall between −${value} and +${value}. Every inherited weight gets its own draw.`;
    default: {
      const units = pred.hiddenUnits;
      return `At speed 2 with ${units} enabled hidden units, one step costs ${living} living + ${round(4 * movement)} swimming + ${round(units * thinking)} thinking = ${round(living + 4 * movement + units * thinking)} energy before plasticity upkeep and meals.${f.settings.evolve_sensors ? " Sensor upkeep adds 0.01 at sight range 125, scaling with range squared." : ""}`;
    }
  }
}

export function ParameterGuide({
  frame,
  initial,
  close,
}: {
  frame: Frame;
  initial: Key;
  close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [name, choose] = useState(initial);
  useEffect(() => {
    dialog.current?.showModal();
  }, []);
  const { key, value } = control(name, frame);
  const env = frame.settings.environment;
  return (
    <dialog
      className="parameter-guide"
      ref={dialog}
      onClose={close}
      aria-labelledby="guide-title"
    >
      <button
        className="close"
        title="Close"
        onClick={() => dialog.current?.close()}
      >
        <X />
      </button>
      <h2 id="guide-title">Parameter guide</h2>
      <div className="reference">
        <nav aria-label="Live parameters">
          {(Object.keys(parameters) as Key[])
            .filter(
              (k) =>
                (k !== "spore_energy" || (env !== "pond" && env !== "veil")) &&
                (k !== "current_speed" || env === "tidal"),
            )
            .map((k) => (
              <button
                key={k}
                aria-pressed={k === name}
                onClick={() => choose(k)}
              >
                {control(k, frame).label}
              </button>
            ))}
        </nav>
        <section aria-live="polite">
          <code>
            {key} = {value}
          </code>
          <p>{parameters[key].effect}</p>
          <b>With these settings</b>
          <p>{example(name, frame)}</p>
          <b>Over generations</b>
          <p>{parameters[key].selection}</p>
        </section>
      </div>
      <small>
        At 180 energy a swimmer can split its energy with a child if there’s
        space. Which traits spread depends on who survives and reproduces.
      </small>
    </dialog>
  );
}

export function GuideButton({ open }: { open: (key: Key) => void }) {
  return (
    <button
      className="guide-link"
      title="Parameter guide"
      onClick={() => open("regen")}
    >
      <BookOpen />
      Guide
    </button>
  );
}

export function Slider({
  name,
  frame,
  open,
}: {
  name: Key;
  frame: Frame;
  open: (key: Key) => void;
}) {
  const { label, key, value } = control(name, frame);
  const [min, max, step] = ranges[key];
  return (
    <div className="slider">
      <button
        className="parameter-name"
        aria-label={`Explain ${label}`}
        title={parameters[key].effect}
        onClick={() => open(name)}
      >
        <span>{label}</span>
      </button>
      <output>
        {value}
        {name === "regen" ? " /s" : ""}
      </output>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-label={label}
        aria-description={parameters[key].effect}
        style={
          {
            "--percent": (100 * (value - min)) / (max - min) + "%",
          } as CSSProperties
        }
        onChange={(e) =>
          send("config", { changes: { [key]: Number(e.target.value) } })
        }
      />
    </div>
  );
}
