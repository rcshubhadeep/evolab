import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ChartNoAxesCombined,
  ChevronDown,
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
  type Conditions,
  type Kind,
  type Metric,
} from "./lab";
import { Inspector, Cell } from "./Inspector";
import {
  HabitatPicker,
  habitats,
  ConditionsForm,
  conditionCount,
} from "./Habitat";
import { GuideButton, ParameterGuide, Slider, type Key } from "./Parameters";
import "@fontsource-variable/inter/index.css";
import "./style.css";

function Controls({
  frame: f,
  onSetup,
}: {
  frame: Frame;
  onSetup: () => void;
}) {
  const [help, open] = useState<Key | null>(null);
  return (
    <aside className="panel controls" data-environment={f.settings.environment}>
      <div className="sectionTitle">
        <SlidersHorizontal />
        Parameters
        <GuideButton open={open} />
      </div>
      {help && (
        <ParameterGuide initial={help} frame={f} close={() => open(null)} />
      )}
      <h3>Environment</h3>
      {(["food", "regen"] as const).map((name) => (
        <Slider key={name} name={name} frame={f} open={open} />
      ))}
      <div className="meal-values">
        <Slider name="nutrition" frame={f} open={open} />
        {f.settings.environment !== "pond" && (
          <Slider name="spore_energy" frame={f} open={open} />
        )}
      </div>
      {f.settings.environment === "tidal" && (
        <Slider name="current_speed" frame={f} open={open} />
      )}
      <h3>Energy costs</h3>
      {(["living", "movement", "thinking", "learning"] as const).map((name) => (
        <Slider key={name} name={name} frame={f} open={open} />
      ))}
      <h3>Population</h3>
      <Slider name="mutation" frame={f} open={open} />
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

function Pond({
  frame: f,
  onSetup,
  onConditions,
}: {
  frame: Frame;
  onSetup: () => void;
  onConditions: () => void;
}) {
  const host = useRef<HTMLDivElement>(null);
  const [large, setLarge] = useState(false);
  const { placing, trails, senses, zoom } = useLab();
  const env = f.settings.environment;
  const count = conditionCount(f.settings);
  const phase = f.settings.phase_steps;
  const remaining = phase ? phase - (f.tick % phase) : 0;
  const chosen = f.swimmers.find((s) => s.id === f.selected);
  function placeAhead() {
    if (!chosen || !placing) return;
    for (const distance of [Math.min(24, f.sight * 0.6), 12, 5, 2]) {
      const x = chosen.pos[0] + Math.cos(chosen.heading) * distance;
      const y = chosen.pos[1] + Math.sin(chosen.heading) * distance;
      if (
        x < 0 ||
        x > f.width ||
        y < 0 ||
        y > f.height ||
        f.rocks.some(([a, b, r]) => Math.hypot(x - a, y - b) < r + 6)
      )
        continue;
      send("place", { point: [x, y], food_kind: placing });
      return;
    }
    update({ error: "No room ahead. Click open water to place food." });
  }
  useEffect(() => {
    document.title = "EvoLab · " + habitats[env][0];
  }, [env]);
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
      if (document.querySelector("dialog[open]")) return;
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
      <div className="world-tools">
        <button
          className="hud name"
          onClick={onSetup}
          title="Change environment"
        >
          <Waves /> {habitats[env][0]} <ChevronDown />
        </button>
        <button
          className="hud conditions-link"
          onClick={onConditions}
          title="Set experiment conditions"
        >
          Conditions{count > 0 && " · " + count}
        </button>
      </div>
      {(env === "seasonal" || phase > 0) && !placing && (
        <div className="hud season">
          {phase > 0 && (
            <span>
              {f.night ? "Night" : "Day"} · {remaining}{" "}
              {remaining === 1 ? "step" : "steps"} left
            </span>
          )}
          {env === "seasonal" && (
            <>
              Season {f.season} · {f.remaining}{" "}
              {f.remaining === 1 ? "step" : "steps"} left
              <button
                onClick={() => send("season")}
                title="Start the next season now"
              >
                Swap values
              </button>
            </>
          )}
        </div>
      )}
      <div className="hud tools">
        <button
          title="Place food"
          aria-pressed={!!placing}
          onClick={() =>
            update({ placing: placing ? false : "algae", senses: true })
          }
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
        <div className="hud prompt">
          Click water
          <button
            aria-pressed={placing === "algae"}
            onClick={() => update({ placing: "algae" })}
          >
            <img src="/algae.svg" alt="" />
            Algae
          </button>
          {env !== "pond" && (
            <button
              aria-pressed={placing === "spores"}
              onClick={() => update({ placing: "spores" })}
            >
              <img src="/spores.svg" alt="" />
              Spores
            </button>
          )}
          {f.settings.poison_rate > 0 && (
            <button
              aria-pressed={placing === "poison"}
              onClick={() => update({ placing: "poison" })}
            >
              <img src="/poison.svg" alt="" />
              Poison
            </button>
          )}
          {chosen && (
            <button
              onClick={placeAhead}
              title="Place food in front of the selected swimmer"
            >
              In front of #{chosen.id}
            </button>
          )}
          <button
            title="Finish placing food"
            onClick={() => update({ placing: false })}
          >
            <X />
          </button>
        </div>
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
          <img src="/algae.svg" alt="" /> Algae +{f.food_values.algae}
        </span>
        {env !== "pond" && (
          <span>
            <img src="/spores.svg" alt="" />
            Spores +{f.food_values.spores}
          </span>
        )}
        {f.settings.poison_rate > 0 && (
          <span>
            <img src="/poison.svg" alt="" />
            Poison {f.food_values.poison}
          </span>
        )}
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
          {f.settings.poison_rate > 0 ? (
            <>
              Meals / toxic
              <b>
                {m.meals} / {m.poison_meals}
              </b>
            </>
          ) : f.settings.environment === "pond" ? (
            <>
              Meals<b>{m.meals}</b>
            </>
          ) : (
            <>
              Algae / spores eaten
              <b>
                {m.meals - m.spore_meals} / {m.spore_meals}
              </b>
            </>
          )}
        </span>
      </div>
    </footer>
  );
}

function ResetForm({
  frame,
  close,
  showConditions,
}: {
  frame: Frame;
  close: () => void;
  showConditions: boolean;
}) {
  const [options, setOptions] = useState(showConditions);
  const { poison_rate, food_speed, phase_steps, memory, evolve_sensors } =
    frame.settings;
  const [conditions, change] = useState<Conditions>({
    poison_rate,
    food_speed,
    phase_steps,
    memory,
    evolve_sensors,
  });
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
            ...conditions,
            environment: data.get("environment"),
            rock_count: Number(
              data.get("rock_count") ?? frame.settings.rock_count,
            ),
            season_steps: Number(
              data.get("season_steps") ?? frame.settings.season_steps,
            ),
            initial_adaptive: Number(adaptive),
            initial_instinct: Number(instinct),
            seed: Number(data.get("seed")),
          },
        });
        close();
      }}
    >
      <h2>Reset experiment</h2>
      <div className="setup-tabs">
        <button
          type="button"
          aria-pressed={!options}
          onClick={() => setOptions(false)}
        >
          Habitat and population
        </button>
        <button
          type="button"
          aria-pressed={options}
          onClick={() => setOptions(true)}
        >
          Conditions · {conditionCount(conditions)}
        </button>
      </div>
      <div hidden={!options} onInvalidCapture={() => setOptions(true)}>
        <ConditionsForm settings={conditions} change={change} />
      </div>
      <div hidden={options} onInvalidCapture={() => setOptions(false)}>
        <HabitatPicker frame={frame} />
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
      </div>
      <div className="form-actions">
        <small>Replaces the current pond and history.</small>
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

type Modal = "reset" | "conditions" | "help" | null;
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
      <dialog
        className={modal === "reset" || modal === "conditions" ? "setup" : ""}
        ref={dialog}
        onClose={() => setModal(null)}
      >
        <button
          className="close"
          title="Close"
          onClick={() => dialog.current?.close()}
        >
          <X />
        </button>
        {modal === "reset" || modal === "conditions" ? (
          <ResetForm
            frame={f}
            showConditions={modal === "conditions"}
            close={() => dialog.current?.close()}
          />
        ) : (
          <>
            <h2>{habitats[f.settings.environment][0]}</h2>
            <p>
              {habitats[f.settings.environment][1]} Click the habitat name to
              change worlds.
            </p>
            <p>
              A neural network chooses turns, thrust and eating attempts.
              Swimmers start with a bias toward eating and explore with random
              noise. The world handles collisions. No rule steers them toward
              food.
            </p>
            <p>
              The brain receives directional signals for food and, in
              Archipelago, rocks. L, F and R mean left, front and right. The
              energy values shown in the legend are hidden from the brain.
            </p>
            <p>
              Adaptive swimmers reinforce recent actions after a meal in
              proportion to its food value and pay the learning cost. Instinct
              weights stay fixed. Both pass mutated starting weights to
              offspring.
            </p>
            <p>
              Pause, select a swimmer and click the sprout. Choose a food and
              click In front of # or click the water. The Inspector compares
              outputs before and after each change. Click a middle neuron to
              mute it, then advance one step. Motion, regrowth and exploration
              can change the action taken.
            </p>
            <p>
              Conditions can add moving food, night, memory and evolving sight.
              Tox shows a distinct food signal. Eating poison costs 18 energy
              and reverses the direction of an Adaptive update. Mem shows recent
              food intensity across all food types.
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
        {error || "Connection lost."}{" "}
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
        <Pond
          frame={frame}
          onSetup={() => setModal("reset")}
          onConditions={() => setModal("conditions")}
        />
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
