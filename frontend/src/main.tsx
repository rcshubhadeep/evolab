import { useEffect, useRef, useState, type CSSProperties } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ChartNoAxesCombined,
  CircleHelp,
  Download,
  Eye,
  EyeOff,
  Leaf,
  Maximize2,
  Minimize2,
  Minus,
  Pause,
  Play,
  Plus,
  RotateCcw,
  SlidersHorizontal,
  Sprout,
  StepForward,
  Upload,
  Waves,
  X,
  Zap,
} from "lucide-react";
import {
  connect,
  send,
  update,
  useLab,
  zoomBy,
  type Frame,
  type Kind,
  type Metric,
} from "./lab";
import { Inspector, Cell } from "./Inspector";
import "@fontsource-variable/inter/index.css";
import "./style.css";

const sliders: Record<string, [string, number, number, number, string]> = {
  food: ["Food capacity", 0, 300, 5, "Maximum food in the pond"],
  regen: ["Regrowth rate", 0, 20, 0.5, "Expected food per 20 steps"],
  nutrition: ["Food energy", 1, 60, 1, "Energy gained per meal"],
  living: ["Living", 0, 0.5, 0.01, "Energy per step"],
  movement: ["Movement", 0, 0.1, 0.005, "Energy per unit of speed squared"],
  thinking: [
    "Thinking",
    0,
    0.04,
    0.001,
    "Energy per enabled hidden neuron per step",
  ],
  learning: ["Learning", 0, 20, 0.5, "Energy per adaptive update"],
  mutation: [
    "Mutation",
    0,
    0.3,
    0.01,
    "Standard deviation of inherited weight changes",
  ],
};
function Slider({ name, frame }: { name: string; frame: Frame }) {
  const [label, min, max, step, hint] = sliders[name],
    value = frame.settings[name];
  return (
    <label className="slider" title={hint}>
      <span>{label}</span>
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
        style={
          {
            "--percent": (100 * (value - min)) / (max - min) + "%",
          } as CSSProperties
        }
        onChange={(e) =>
          send("config", { changes: { [name]: Number(e.target.value) } })
        }
      />
    </label>
  );
}
function Controls({
  frame: f,
  onSetup,
}: {
  frame: Frame;
  onSetup: () => void;
}) {
  return (
    <aside className="panel controls">
      <div className="sectionTitle">
        <SlidersHorizontal />
        Parameters
      </div>
      <h3>Environment</h3>
      {["food", "regen", "nutrition"].map((name) => (
        <Slider key={name} name={name} frame={f} />
      ))}
      <h3>Energy costs</h3>
      {["living", "movement", "thinking", "learning"].map((name) => (
        <Slider key={name} name={name} frame={f} />
      ))}
      <h3>Population</h3>
      <Slider name="mutation" frame={f} />
      {(["adaptive", "instinct"] as Kind[]).map((kind) => (
        <div className="population row" key={kind}>
          <Cell kind={kind} />
          <span className="capitalize">{kind}</span>
          <b>{f.metrics[kind]}</b>
          <button
            disabled={f.swimmers.length >= f.capacity}
            title={"Add " + kind + " creature"}
            onClick={() => send("add", { kind })}
          >
            <Plus />
          </button>
        </div>
      ))}
      <button
        className="start-counts"
        onClick={onSetup}
        title="Set starting population and seed"
      >
        Starting population
        <b>
          <span className="adaptive">{f.settings.initial_adaptive}</span>
          {" + "}
          <span className="instinct">{f.settings.initial_instinct}</span>
        </b>
      </button>
      <div className="seed">
        Random seed <output>{f.settings.seed}</output>
      </div>
    </aside>
  );
}

function Pond({ frame: f }: { frame: Frame }) {
  const host = useRef<HTMLDivElement>(null);
  const [large, setLarge] = useState(false);
  const { placing, trails, senses, zoom } = useLab();
  useEffect(() => {
    const view = host.current!;
    const task = import("./pond").then(({ mountPond }) => mountPond(view));
    task.catch(() =>
      update({
        error:
          "Could not initialize the pond renderer. Try a browser with WebGL enabled.",
      }),
    );
    const escape = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setLarge(false);
        update({ placing: false });
      }
    };
    window.addEventListener("keydown", escape);
    return () => {
      window.removeEventListener("keydown", escape);
      task.then((stop) => stop());
    };
  }, []);
  return (
    <main
      className={
        "pond " +
        (large ? "large " : "") +
        (placing ? "placing" : zoom > 1 ? "zoomed" : "")
      }
      ref={host}
    >
      <div className="hud name">
        <Waves /> Open Pond
      </div>
      <div className="hud tools">
        <button
          title="Place food"
          aria-pressed={placing}
          onClick={() => update({ placing: !placing })}
        >
          <Sprout />
        </button>
        <button
          title="Show trails"
          aria-pressed={trails}
          onClick={() => update({ trails: !trails })}
        >
          <Activity />
        </button>
        <button
          title="Show senses"
          aria-pressed={senses}
          onClick={() => update({ senses: !senses })}
        >
          {senses ? <Eye /> : <EyeOff />}
        </button>
        <button
          title={large ? "Exit expanded view" : "Expand pond"}
          onClick={() => setLarge(!large)}
        >
          {large ? <Minimize2 /> : <Maximize2 />}
        </button>
      </div>
      {placing && (
        <button
          className="hud prompt"
          onClick={() => update({ placing: false })}
        >
          Click the pond to place food <X />
        </button>
      )}
      {!f.swimmers.length && !placing && (
        <button className="hud prompt" onClick={() => send("add")}>
          Add an adaptive swimmer <Plus />
        </button>
      )}
      <div className="hud legend pondKey">
        <span>
          <i className="adaptive" />
          Adaptive
        </span>
        <span>
          <i className="instinct" />
          Instinct
        </span>
        <span>
          <i className="food" />
          Food
        </span>
      </div>
      <div className="hud zoom">
        <button
          disabled={zoom <= 1}
          title="Zoom out"
          onClick={() => zoomBy(-0.25)}
        >
          <Minus />
        </button>
        <button
          title="Reset zoom"
          onClick={() => update({ zoom: 1, follow: false })}
        >
          {Math.round(zoom * 100)}%
        </button>
        <button
          disabled={zoom >= 3}
          title="Zoom in"
          onClick={() => zoomBy(0.25)}
        >
          <Plus />
        </button>
      </div>
    </main>
  );
}

function Chart({ keys, colors }: { keys: (keyof Metric)[]; colors: string[] }) {
  const history = useLab((s) => s.history);
  const [pointer, setPointer] = useState<number | null>(null);
  const first = history[0].tick;
  const range = Math.max(1, history.at(-1)!.tick - first);
  const x = (m: Metric) => (300 * (m.tick - first)) / range;
  const hovered =
    pointer === null
      ? null
      : history.reduce((a, b) =>
          Math.abs(x(a) - pointer) < Math.abs(x(b) - pointer) ? a : b,
        );
  const values = keys.flatMap((key) => history.map((m) => m[key]));
  const low = Math.max(0, Math.floor(Math.min(...values) * 0.85)),
    high = Math.ceil(Math.max(...values) * 1.1) + 1;
  return (
    <div
      className="plot"
      onPointerLeave={() => setPointer(null)}
      onPointerMove={(e) => {
        const rect = e.currentTarget.getBoundingClientRect();
        setPointer((300 * (e.clientX - rect.left)) / rect.width);
      }}
    >
      <svg
        width="100%"
        height="100%"
        viewBox="0 0 300 56"
        preserveAspectRatio="none"
        aria-label={"Recent " + keys.join(" and ")}
      >
        {[8, 28, 48].map((y) => (
          <line
            key={y}
            x2="300"
            y1={y}
            y2={y}
            stroke="#313541"
            strokeDasharray="3 5"
          />
        ))}
        {keys.map((key, i) => {
          if (history.length === 1)
            return (
              <circle
                key={key}
                cx="2"
                cy={54 - ((history[0][key] - low) / (high - low)) * 52}
                r="2"
                fill={colors[i]}
              />
            );
          const points = history
            .map((m) =>
              [x(m), 54 - ((m[key] - low) / (high - low)) * 52].join(","),
            )
            .join(" ");
          return (
            <g key={key}>
              <defs>
                <linearGradient id={key} x2="0" y2="1">
                  <stop stopColor={colors[i]} stopOpacity=".22" />
                  <stop offset="1" stopColor={colors[i]} stopOpacity=".01" />
                </linearGradient>
              </defs>
              <polygon
                points={"0,56 " + points + " 300,56"}
                fill={"url(#" + key + ")"}
              />
              <polyline
                points={points}
                stroke={colors[i]}
                fill="none"
                strokeWidth="1.8"
                vectorEffect="non-scaling-stroke"
              />
            </g>
          );
        })}
        {hovered && <path d={"M" + x(hovered) + " 0v56"} stroke="#48605d" />}
      </svg>
      {hovered && (
        <div className="reading">
          Step {hovered.tick}{" "}
          {keys.map((key, i) => (
            <span key={key}>
              <i style={{ color: colors[i] }} />
              {key} {hovered[key]}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

function Analytics({ frame: f }: { frame: Frame }) {
  const m = f.metrics;
  return (
    <footer>
      <div>
        <div className="row">
          <ChartNoAxesCombined /> Population <b>{f.swimmers.length}</b>
        </div>
        <Chart
          keys={["adaptive", "instinct"]}
          colors={["#058e88", "#df7036"]}
        />
      </div>
      <div>
        <div className="row">
          <Zap /> Avg. energy <b>{m.energy.toFixed(1)}</b>
        </div>
        <Chart keys={["energy"]} colors={["#4365a5"]} />
      </div>
      <div>
        <div className="row">
          <Leaf /> Food available <b>{m.food}</b>
        </div>
        <Chart keys={["food"]} colors={["#628a39"]} />
      </div>
      <div className="totals">
        <span>
          Births<b>{m.births}</b>
        </span>
        <span>
          Deaths<b>{m.deaths}</b>
        </span>
        <span>
          Meals<b>{m.meals}</b>
        </span>
      </div>
    </footer>
  );
}

function ResetForm({ frame, close }: { frame: Frame; close: () => void }) {
  const [adaptive, setAdaptive] = useState(
    String(frame.settings.initial_adaptive),
  );
  const [instinct, setInstinct] = useState(
    String(frame.settings.initial_instinct),
  );
  const total = Number(adaptive) + Number(instinct);
  const overLimit = total > frame.capacity;
  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        if (overLimit) return;
        const data = new FormData(event.currentTarget);
        send("reset", {
          changes: {
            initial_adaptive: Number(adaptive),
            initial_instinct: Number(instinct),
            seed: Number(data.get("seed")),
          },
        });
        close();
      }}
    >
      <h2>Reset experiment</h2>
      <p>
        Replace the pond and its history. Keep the current environment, costs
        and playback settings.
      </p>
      <div className="start-total">
        Starting population
        <output aria-live="polite" className={overLimit ? "over-limit" : ""}>
          {total} / {frame.capacity}
        </output>
      </div>
      <div className="start-fields">
        <label className="adaptive">
          Adaptive
          <input
            type="number"
            min="0"
            max={frame.capacity}
            required
            value={adaptive}
            onChange={(e) => setAdaptive(e.target.value)}
          />
        </label>
        <label className="instinct">
          Instinct
          <input
            type="number"
            min="0"
            max={frame.capacity}
            required
            value={instinct}
            onChange={(e) => setInstinct(e.target.value)}
          />
        </label>
      </div>
      {overLimit && (
        <p role="alert" className="over-limit">
          Reduce the total to {frame.capacity} or fewer swimmers.
        </p>
      )}
      <div className="presets">
        {(
          [
            ["9 + 9", 9, 9],
            ["One adaptive", 1, 0],
            ["One instinct", 0, 1],
            ["Empty", 0, 0],
          ] as const
        ).map(([label, a, i]) => (
          <button
            type="button"
            key={label}
            onClick={() => {
              setAdaptive(String(a));
              setInstinct(String(i));
            }}
          >
            {label}
          </button>
        ))}
      </div>
      <label>
        Random seed
        <input
          name="seed"
          type="number"
          min="0"
          max="4294967295"
          required
          defaultValue={frame.settings.seed}
        />
      </label>
      <div className="form-actions">
        <button type="button" onClick={close}>
          Cancel
        </button>
        <button className="primary" disabled={overLimit}>
          Reset pond
        </button>
      </div>
    </form>
  );
}

type Modal = "reset" | "help" | null;
function Header({
  frame: f,
  modal,
  setModal,
}: {
  frame: Frame;
  modal: Modal;
  setModal: (m: Modal) => void;
}) {
  const file = useRef<HTMLInputElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    if (modal) dialog.current?.showModal();
  }, [modal]);
  return (
    <header>
      <div className="brand">
        <img src="/evolab.svg" alt="" width="34" height="34" />
        EvoLab
      </div>
      <div className="transport">
        <button title="Reset experiment" onClick={() => setModal("reset")}>
          <RotateCcw />
        </button>
        <button
          className="primary"
          title={f.paused ? "Play" : "Pause"}
          onClick={() => send(f.paused ? "play" : "pause")}
        >
          {f.paused ? <Play /> : <Pause />}
        </button>
        <button title="Advance one step" onClick={() => send("step")}>
          <StepForward />
        </button>
        <div className="speeds">
          {[1, 2, 5, 10].map((speed) => (
            <button
              key={speed}
              aria-pressed={speed === f.speed}
              onClick={() => send("speed", { speed })}
            >
              {speed}×
            </button>
          ))}
        </div>
      </div>
      <div className="clock">
        <span className={f.paused ? "held" : "live"}>
          <i />
          {f.paused ? "Paused" : "Live"}
        </span>
        Step <b>{f.tick.toLocaleString()}</b>
      </div>
      <div className="files">
        <button
          title="Download snapshot"
          className="save"
          onClick={() => send("save")}
        >
          <Download />
          <span>Snapshot</span>
        </button>
        <button title="Load snapshot" onClick={() => file.current?.click()}>
          <Upload />
        </button>
        <button title="Lab guide" onClick={() => setModal("help")}>
          <CircleHelp />
        </button>
        <input
          hidden
          ref={file}
          type="file"
          accept=".json"
          onChange={async (e) => {
            const chosen = e.target.files?.[0];
            if (!chosen) return;
            e.target.value = "";
            try {
              if (chosen.size > 2_000_000) throw Error();
              send("load", { snapshot: JSON.parse(await chosen.text()) });
            } catch {
              update({ error: "Choose an EvoLab JSON snapshot under 2 MB." });
            }
          }}
        />
      </div>
      <dialog ref={dialog} onClose={() => setModal(null)}>
        <button
          className="close"
          title="Close"
          onClick={() => dialog.current?.close()}
        >
          <X />
        </button>
        {modal === "reset" ? (
          <ResetForm frame={f} close={() => dialog.current?.close()} />
        ) : (
          <>
            <h2>Open Pond</h2>
            <p>
              Each swimmer uses a tiny neural network to turn, swim and eat.
              Both types pass mutated weights to offspring. Adaptive swimmers
              also update their motor weights after a meal and pay the learning
              cost.
            </p>
            <p>
              Click a swimmer to inspect it. Pause, mute a neuron or place food
              with the sprout tool. The diagram previews the next decision
              before exploration noise. Brighter nodes show stronger activity.
            </p>
            <p>
              One second at 1× is 20 steps. Energy pays for living, squared
              speed and each enabled hidden neuron. Swimmers split at 180 energy
              and die at zero energy or age 3,600.
            </p>
            <p>
              Use Starting population to set each group's size. Save a snapshot
              to replay a moment with different costs. Each tab has its own
              pond, and refreshing starts over.
            </p>
            <p>
              Seed {f.settings.seed} · Limit of {f.capacity} swimmers
            </p>
          </>
        )}
      </dialog>
    </header>
  );
}

function App() {
  const [modal, setModal] = useState<Modal>(null);
  const { frame, offline, error } = useLab();
  if (offline)
    return (
      <div className="message">
        Connection lost.{" "}
        <button className="primary" onClick={connect}>
          Start a new pond
        </button>
      </div>
    );
  if (!frame) return <div className="message">Connecting to EvoLab…</div>;
  return (
    <>
      <Header frame={frame} modal={modal} setModal={setModal} />
      <div className="workspace">
        <Controls frame={frame} onSetup={() => setModal("reset")} />
        <Pond frame={frame} />
        <Inspector frame={frame} />
        <Analytics frame={frame} />
      </div>
      {error && (
        <button className="toast" onClick={() => update({ error: "" })}>
          {error}
          <X />
        </button>
      )}
    </>
  );
}

connect();
createRoot(document.getElementById("root")!).render(<App />);
