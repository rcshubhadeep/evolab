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
  learning: [0, 20, 0.5],
  mutation: [0, 0.3, 0.01],
};

// The food sliders follow the species. The config keys follow the season-one values.
function control(name: Key, frame: Frame) {
  const env = frame.settings.environment;
  const swapped = env === "seasonal" && frame.season % 2 === 0;
  const key =
    swapped && name === "nutrition"
      ? "spore_energy"
      : swapped && name === "spore_energy"
        ? "nutrition"
        : name;
  const label =
    name === "nutrition" && env !== "pond"
      ? "Algae energy"
      : parameters[name].label;
  return { key, label, value: frame.settings[key] };
}

function example(name: Key, f: Frame) {
  const { value } = control(name, f);
  const { living, movement, thinking, learning } = f.settings;
  const round = (n: number) => Number(n.toFixed(5));
  switch (name) {
    case "food":
      return `There are ${f.metrics.food} items in the water, with room for ${value - f.metrics.food} more.`;
    case "regen":
      return `While there is room, each step has a ${round(value * 5)}% chance of adding one item.`;
    case "nutrition":
    case "spore_energy":
    case "learning": {
      const gain = name === "learning" ? f.food_values.algae : value;
      const food = name === "spore_energy" ? "spore" : "algae";
      return `For one ${food} meal with room below the cap, Instinct gains ${gain} energy. Adaptive gets ${gain} − ${learning} = ${round(gain - learning)} energy after the update.`;
    }
    case "current_speed":
      return `In 20 steps a food item on the center line drifts ${round(value * 20)} units east.`;
    case "mutation":
      return value === 0
        ? "Newborns get exact copies of the original weights. Random exploration can still produce different behavior."
        : `About 68% of weight changes fall between −${value} and +${value}. Every inherited weight gets its own draw.`;
    default:
      return `At speed 2 with eight neurons enabled, one step costs ${living} for living + ${round(4 * movement)} for swimming + ${round(8 * thinking)} for thinking = ${round(living + 4 * movement + 8 * thinking)} energy before meals.${f.settings.evolve_sensors ? " Sensor upkeep adds 0.01 at sight range 125, scaling with range squared." : ""}`;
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
                (k !== "spore_energy" || env !== "pond") &&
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
