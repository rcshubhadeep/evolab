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
  BUILTIN_KINDS,
  connect,
  kindColor,
  send,
  update,
  useLab,
  zoomBy,
  type Conditions,
  type Environment,
  type Frame,
  type Metric,
} from "./lab";
import { Inspector, Cell } from "./Inspector";
import {
  HabitatPicker,
  habitats,
  ConditionsForm,
  conditionCount,
} from "./Habitat";
import {
  GuideButton,
  ParameterGuide,
  Slider,
  inputCount,
  type Key,
} from "./Parameters";
import { BrainDesigner, type BrainDraft } from "./Brains";
import "@fontsource-variable/inter/index.css";
import "./style.css";

function Controls({
  frame: f,
  onBrains,
}: {
  frame: Frame;
  onBrains: () => void;
}) {
  const [help, open] = useState<Key | null>(null);
  const customKeys = Object.keys(f.settings.custom);
  const allKinds = [...BUILTIN_KINDS, ...customKeys];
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
      {allKinds.map((kind) => (
        <div className="population row" key={kind}>
          <Cell kind={kind} />
          <span className="capitalize">{kind}</span>
          <b>{f.metrics[kind] ?? 0}</b>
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
        onClick={onBrains}
        title="Configure starting counts and brain designs"
      >
        Brains &amp; starting counts
        <b>
          <span className="predictive">{f.settings.predictive.count}</span>
          {" + "}
          <span className="adaptive">{f.settings.adaptive.count}</span>
          {" + "}
          <span className="instinct">{f.settings.instinct.count}</span>
          {customKeys.length > 0 &&
            " + " +
              customKeys.reduce((s, k) => s + f.settings.custom[k].count, 0)}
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
  const customKeys = Object.keys(f.settings.custom);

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
        <button
          className="hud prompt"
          onClick={() => send("add", { kind: "predictive" })}
        >
          Add a predictive swimmer <Plus />
        </button>
      )}
      <div className="hud legend pondKey">
        <span>
          <i className="predictive" />
          Predictive
        </span>
        <span>
          <i className="adaptive" />
          Adaptive
        </span>
        <span>
          <i className="instinct" />
          Instinct
        </span>
        {customKeys.map((k) => (
          <span key={k}>
            <i style={{ color: "#" + kindColor(k).pond.toString(16).padStart(6, "0") }} />
            {k}
          </span>
        ))}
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

function Chart({ keys, colors }: { keys: string[]; colors: string[] }) {
  const history = useLab((s) => s.history);
  const [pointer, setPointer] = useState<number | null>(null);
  if (!history.length) return <div className="plot" />;
  const first = history[0].tick;
  const range = Math.max(1, history.at(-1)!.tick - first);
  const x = (m: Metric) => (300 * (m.tick - first)) / range;
  const hovered =
    pointer === null
      ? null
      : history.reduce((a, b) =>
          Math.abs(x(a) - pointer) < Math.abs(x(b) - pointer) ? a : b,
        );
  const values = keys.flatMap((key) => history.map((m) => m[key] ?? 0));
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
                cy={54 - (((history[0][key] ?? 0) - low) / (high - low)) * 52}
                r="2"
                fill={colors[i]}
              />
            );
          const points = history
            .map((m) =>
              [x(m), 54 - (((m[key] ?? 0) - low) / (high - low)) * 52].join(","),
            )
            .join(" ");
          return (
            <g key={key}>
              <defs>
                <linearGradient id={"grad-" + key} x2="0" y2="1">
                  <stop stopColor={colors[i]} stopOpacity=".22" />
                  <stop offset="1" stopColor={colors[i]} stopOpacity=".01" />
                </linearGradient>
              </defs>
              <polygon
                points={"0,56 " + points + " 300,56"}
                fill={"url(#grad-" + key + ")"}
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
              {key} {hovered[key] ?? 0}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

function Analytics({ frame: f }: { frame: Frame }) {
  const m = f.metrics;
  const customKeys = Object.keys(f.settings.custom);
  const popKeys = [...BUILTIN_KINDS, ...customKeys];
  const popColors = popKeys.map((k) => kindColor(k).chart);
  return (
    <footer>
      <div>
        <div className="row">
          <ChartNoAxesCombined /> Population <b>{f.swimmers.length}</b>
        </div>
        <Chart keys={popKeys} colors={popColors} />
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

type SetupTab = "habitat" | "brains" | "conditions";

function ResetForm({
  frame,
  close,
  initialTab,
}: {
  frame: Frame;
  close: () => void;
  initialTab: SetupTab;
}) {
  const [tab, setTab] = useState<SetupTab>(initialTab);
  const [env, setEnv] = useState<Environment>(frame.settings.environment);
  const { poison_rate, food_speed, phase_steps, memory, evolve_sensors } =
    frame.settings;
  const [conditions, changeConditions] = useState<Conditions>({
    poison_rate,
    food_speed,
    phase_steps,
    memory,
    evolve_sensors,
  });
  const [draft, setDraft] = useState<BrainDraft>(() => ({
    instinct: { ...frame.settings.instinct, hidden: [...frame.settings.instinct.hidden] },
    adaptive: { ...frame.settings.adaptive, hidden: [...frame.settings.adaptive.hidden] },
    predictive: { ...frame.settings.predictive, hidden: [...frame.settings.predictive.hidden] },
    custom: structuredClone(frame.settings.custom),
  }));

  const total =
    draft.instinct.count +
    draft.adaptive.count +
    draft.predictive.count +
    Object.values(draft.custom).reduce((s, c) => s + c.count, 0);
  const overLimit = total > frame.capacity;
  const previewInputs = inputCount({
    ...frame.settings,
    ...conditions,
    environment: env,
  });

  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        if (overLimit) return;
        const data = new FormData(event.currentTarget);
        send("reset", {
          changes: {
            ...conditions,
            environment: env,
            rock_count: Number(
              data.get("rock_count") ?? frame.settings.rock_count,
            ),
            season_steps: Number(
              data.get("season_steps") ?? frame.settings.season_steps,
            ),
            instinct: draft.instinct,
            adaptive: draft.adaptive,
            predictive: draft.predictive,
            custom: draft.custom,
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
          aria-pressed={tab === "brains"}
          onClick={() => setTab("brains")}
        >
          Brains &amp; population · {total}
        </button>
        <button
          type="button"
          aria-pressed={tab === "habitat"}
          onClick={() => setTab("habitat")}
        >
          Habitat · {habitats[env][0]}
        </button>
        <button
          type="button"
          aria-pressed={tab === "conditions"}
          onClick={() => setTab("conditions")}
        >
          Conditions · {conditionCount(conditions)}
        </button>
      </div>
      <div hidden={tab !== "brains"} onInvalidCapture={() => setTab("brains")}>
        <BrainDesigner
          frame={frame}
          inputs={previewInputs}
          draft={draft}
          onChange={setDraft}
        />
      </div>
      <div hidden={tab !== "habitat"} onInvalidCapture={() => setTab("habitat")}>
        <HabitatPicker frame={frame} env={env} onEnv={setEnv} />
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
      <div
        hidden={tab !== "conditions"}
        onInvalidCapture={() => setTab("conditions")}
      >
        <ConditionsForm settings={conditions} change={changeConditions} />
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

type Modal = "habitat" | "brains" | "conditions" | "help" | null;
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
  const isSetup =
    modal === "habitat" || modal === "brains" || modal === "conditions";
  return (
    <header>
      <div className="brand">
        <img src="/evolab.svg" alt="" width="34" height="34" />
        EvoLab
      </div>
      <div className="transport">
        <button title="Reset experiment" onClick={() => setModal("brains")}>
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
              if (chosen.size > 32_000_000) throw Error();
              send("load", { snapshot: JSON.parse(await chosen.text()) });
            } catch {
              update({ error: "Choose an EvoLab JSON snapshot under 32 MB." });
            }
          }}
        />
      </div>
      <dialog
        className={isSetup ? "setup" : ""}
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
        {isSetup ? (
          <ResetForm
            frame={f}
            initialTab={modal}
            close={() => dialog.current?.close()}
          />
        ) : (
          <>
            <h2>{habitats[f.settings.environment][0]}</h2>
            <p>
              {habitats[f.settings.environment][1]} Click the habitat name to
              change worlds, or Brains &amp; starting counts to edit network
              designs.
            </p>
            <p>
              Three built-in types compete: <strong>Instinct</strong> keeps
              fixed weights during life; <strong>Adaptive</strong> updates
              weights after each meal using eligibility traces;{" "}
              <strong>Predictive</strong> runs online TD(λ) actor-critic every
              step using net energy change as its reward.
            </p>
            <p>
              Each type can have 0 to 3 hidden layers (1 to 64 units each), tanh
              or ReLU activations, and output-only or all-layer plasticity. All
              types pass mutated birth weights to offspring.
            </p>
            <p>
              Pause and select a creature to inspect its active connections,
              mute any hidden neuron, place food, and read the exact governing
              equations with live values in the Inspector.
            </p>
            <p>
              Each step costs living + movement × speed² + thinking × enabled
              neurons + plasticity upkeep (learning × plastic weights / 1000).
              Swimmers split at 180 energy and die at 0 energy or age 3,600.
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
        <Controls frame={frame} onBrains={() => setModal("brains")} />
        <Pond
          frame={frame}
          onSetup={() => setModal("habitat")}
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
