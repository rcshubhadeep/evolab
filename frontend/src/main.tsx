import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ChartNoAxesCombined,
  ChevronDown,
  CircleHelp,
  Cpu,
  Download,
  Eye,
  EyeOff,
  Leaf,
  ChartLine,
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
import { Learning } from "./Learning";
import {
  HabitatPicker,
  habitats,
  ConditionsForm,
  conditionCount,
} from "./Habitat";
import { GuideButton, ParameterGuide, Slider, type Key } from "./Parameters";
import { BrainStudio } from "./BrainStudio";
import { PresetCatalogView } from "./Presets";
import { AbundanceSlider, ApexKnobs } from "./ApexPanel";
import "@fontsource-variable/inter/index.css";
import "./style.css";

import { Angel } from "./Angel";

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
      <AbundanceSlider frame={f} />
      {(["food", "regen"] as const).map((name) => (
        <Slider key={name} name={name} frame={f} open={open} />
      ))}
      <div className="meal-values">
        <Slider name="nutrition" frame={f} open={open} />
        {f.settings.environment !== "pond" &&
          f.settings.environment !== "veil" && (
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
      {f.apex ? (
        <ApexKnobs frame={f} />
      ) : (
        <>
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
            title="Open Brain Designer to edit architectures and starting counts"
          >
            Brain Designer
            <b>
              <span className="hybrid">{f.settings.hybrid.count}</span>
              {" · "}
              <span className="predictive">{f.settings.predictive.count}</span>
              {" · "}
              <span className="adaptive">{f.settings.adaptive.count}</span>
              {" · "}
              <span className="instinct">{f.settings.instinct.count}</span>
              {customKeys.length > 0 &&
                " · +" +
                  customKeys.reduce((s, k) => s + f.settings.custom[k].count, 0)}
            </b>
          </button>
        </>
      )}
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
    const shortcuts = (e: KeyboardEvent) => {
      if (document.querySelector("dialog[open]")) return;
      if (
        e.repeat ||
        e.ctrlKey ||
        e.metaKey ||
        e.altKey ||
        e.isComposing ||
        e.defaultPrevented
      )
        return;
      const key = e.key.toLowerCase();
      if (key === "s" || key === "m") {
        if (
          e.target instanceof HTMLElement &&
          (e.target.isContentEditable ||
            e.target.closest("input:not([type=range]),textarea,select"))
        )
          return;
        send("rescue", { angel: key === "s" ? "Solal" : "Malyavan" });
      }
      if (e.key === "Escape") {
        setLarge(false);
        update({ placing: false });
      }
    };
    window.addEventListener("keydown", shortcuts);
    return () => {
      window.removeEventListener("keydown", shortcuts);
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
      <Angel />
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
          Presets &amp; conditions{count > 0 && " · " + count}
        </button>
      </div>
      {(env === "seasonal" || env === "veil" || env === "arena" || phase > 0) &&
        !placing && (
          <div className="hud season">
            {phase > 0 && (
              <span>
                {f.night ? "Night" : "Day"} · {remaining}{" "}
                {remaining === 1 ? "step" : "steps"} left
              </span>
            )}
            {(env === "seasonal" || env === "veil" || env === "arena") && (
              <>
                Season {f.season} · {f.remaining}{" "}
                {f.remaining === 1 ? "step" : "steps"} left
                <button
                  onClick={() => send("season")}
                  title="Start the next season now"
                >
                  {env === "veil" ? "Shift bloom" : "Swap values"}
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
          {env !== "pond" && env !== "veil" && (
            <button
              aria-pressed={placing === "spores"}
              onClick={() => update({ placing: "spores" })}
            >
              <img src="/spores.svg" alt="" />
              Spores
            </button>
          )}
          {f.settings.poison_rate > 0 && env !== "veil" && (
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
          onClick={() => send("add", { kind: "hybrid" })}
        >
          Add a hybrid swimmer <Plus />
        </button>
      )}
      <div className="hud legend pondKey">
        {f.apex ? (
          <span>
            <i className="apex" />
            Apex SAC · Gen #{f.apex.episode}
          </span>
        ) : (
          <>
            <span>
              <i className="hybrid" />
              Hybrid
            </span>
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
          </>
        )}
        {customKeys.map((k) => (
          <span key={k}>
            <i
              style={{
                color: "#" + kindColor(k).pond.toString(16).padStart(6, "0"),
              }}
            />
            {k}
          </span>
        ))}
        {f.settings.predators > 0 && (
          <span>
            <i className="predator-key" />
            Predators ({f.settings.predators})
          </span>
        )}
        <span>
          {f.settings.frozen && <b>Frozen · </b>}
          <img src="/algae.svg" alt="" /> Algae +{f.food_values.algae}
          {env === "veil" && f.settings.poison_rate > 0 ? " / −18" : ""}
        </span>
        {env !== "pond" && env !== "veil" && (
          <span>
            <img src="/spores.svg" alt="" />
            Spores +{f.food_values.spores}
          </span>
        )}
        {f.settings.poison_rate > 0 && env !== "veil" && (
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
              [x(m), 54 - (((m[key] ?? 0) - low) / (high - low)) * 52].join(
                ",",
              ),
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
  const popKeys = f.apex ? ["apex"] : [...BUILTIN_KINDS, ...customKeys];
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
          ) : f.settings.environment === "pond" ||
            f.settings.environment === "veil" ? (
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

function HabitatSetupForm({
  frame,
  close,
  initialTab,
}: {
  frame: Frame;
  close: () => void;
  initialTab: "presets" | "habitat" | "conditions";
}) {
  const [tab, setTab] = useState<"presets" | "habitat" | "conditions">(
    initialTab,
  );
  const [presetId, setPresetId] = useState<string | null>(null);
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

  const chosenPreset = presetId
    ? (frame.presets.find((p) => p.id === presetId) ?? null)
    : null;

  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        const data = new FormData(event.currentTarget);
        if (tab === "presets" && chosenPreset) {
          send("reset", {
            preset: chosenPreset.id,
            changes: {
              frozen: data.has("frozen"),
              seed: Number(data.get("seed")),
            },
          });
          close();
          return;
        }
        send("reset", {
          changes: {
            ...conditions,
            frozen: data.has("frozen"),
            signs:
              frame.settings.signs === 30
                ? 30
                : data.has("communicate")
                  ? 3
                  : 0,
            environment: env,
            rock_count: Number(
              data.get("rock_count") ?? frame.settings.rock_count,
            ),
            season_steps: Number(
              data.get("season_steps") ?? frame.settings.season_steps,
            ),
            predators: Number(
              data.get("predators") ?? frame.settings.predators,
            ),
            storage_cap: Number(
              data.get("storage_cap") ?? frame.settings.storage_cap,
            ),
            seed: Number(data.get("seed")),
          },
        });
        close();
      }}
    >
      <h2>Presets, worlds &amp; conditions</h2>
      <div className="setup-tabs">
        <button
          type="button"
          aria-pressed={tab === "presets"}
          onClick={() => setTab("presets")}
        >
          Presets · Easy / Medium / Hard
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
      <div hidden={tab !== "presets"}>
        <PresetCatalogView
          frame={frame}
          selectedId={presetId}
          onSelect={setPresetId}
        />
      </div>
      <div hidden={tab !== "habitat"} onInvalidCapture={() => setTab("habitat")}>
        <HabitatPicker
          frame={frame}
          env={env}
          onEnv={(next) => {
            setEnv(next);
            if (next === "veil" && env !== next)
              changeConditions({
                ...conditions,
                memory: true,
                poison_rate: 0.2,
              });
          }}
        />
      </div>
      <div
        hidden={tab !== "conditions"}
        onInvalidCapture={() => setTab("conditions")}
      >
        {frame.settings.signs === 30 ? (
          <p>
            10× mode · 30 signs and silence. Pick a preset to return to standard
            size.
          </p>
        ) : (
          <label>
            <input
              name="communicate"
              type="checkbox"
              defaultChecked={frame.settings.signs === 3}
            />{" "}
            Communication · 3 signs and silence, free
          </label>
        )}
        <ConditionsForm
          key={env}
          env={env}
          settings={conditions}
          change={changeConditions}
        />
        <div className="condition">
          <label>
            Predators (0–6)
            <input
              name="predators"
              type="number"
              min="0"
              max="6"
              defaultValue={frame.settings.predators}
            />
          </label>
          <small>
            Patrolling predators with rock-occluded line of sight. Adds 3
            predator sensors and chases swimmers on sight (−75 energy on bite).
          </small>
        </div>
        <div className="condition">
          <label>
            Food storage pouch (0–8)
            <input
              name="storage_cap"
              type="number"
              min="0"
              max="8"
              defaultValue={frame.settings.storage_cap}
            />
          </label>
          <small>
            Stashes up to N food items across all learner types (adds pouch-fill
            sensor plus Store and Eat pouch action heads). Storing poison does
            not hurt until eaten.
          </small>
        </div>
      </div>
      <div className="setup-footer-fields">
        <label className="seed-inline">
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
        <label
          className="frozen-inline"
          title="Memory, energy costs, reproduction and mutation stay active."
        >
          <input
            type="checkbox"
            name="frozen"
            defaultChecked={frame.settings.frozen}
          />{" "}
          Freeze lifetime learning
        </label>
      </div>
      <div className="form-actions">
        <small>
          {tab === "presets" && chosenPreset
            ? `Resets to ${chosenPreset.name} (${chosenPreset.mode} mode).`
            : tab === "presets"
              ? "Select a preset above, or switch to Habitat / Conditions to customize."
              : "Replaces the current pond and history."}
        </small>
        <button type="button" onClick={close}>
          Cancel
        </button>
        <button
          className="primary"
          disabled={tab === "presets" && !chosenPreset}
        >
          {tab === "presets" && chosenPreset
            ? `Load ${chosenPreset.name}`
            : "Reset pond"}
        </button>
      </div>
    </form>
  );
}

type Modal =
  | "presets"
  | "habitat"
  | "brains"
  | "conditions"
  | "help"
  | "learning"
  | null;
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
        <button
          title="World, presets & seed reset"
          onClick={() => setModal("presets")}
        >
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
        <button
          className="designer-btn"
          title="Open Brain Designer studio"
          onClick={() => setModal("brains")}
        >
          <Cpu />
          <span>Brain Designer</span>
        </button>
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
          className="save"
          aria-label="Learning and inheritance"
          title="Pause and compare learning and inheritance"
          onClick={() => {
            update({ report: undefined, trial: undefined, error: "" });
            if (!f.paused) send("pause");
            send("report", f.selected ? { id: f.selected } : {});
            setModal("learning");
          }}
        >
          <ChartLine />
          <span>Learning</span>
        </button>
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
              if (chosen.size > 64_000_000) throw Error();
              send("load", { snapshot: JSON.parse(await chosen.text()) });
            } catch {
              update({ error: "Choose an EvoLab JSON snapshot under 64 MB." });
            }
          }}
        />
      </div>
      <dialog
        className={
          modal === "learning"
            ? "learning-report"
            : modal === "brains"
              ? "brain-studio"
              : modal === "presets" ||
                  modal === "habitat" ||
                  modal === "conditions"
                ? "setup presets-modal"
                : ""
        }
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
        {modal === "learning" ? (
          <Learning />
        ) : modal === "brains" ? (
          <BrainStudio frame={f} close={() => dialog.current?.close()} />
        ) : modal === "presets" ||
          modal === "habitat" ||
          modal === "conditions" ? (
          <HabitatSetupForm
            frame={f}
            initialTab={modal}
            close={() => dialog.current?.close()}
          />
        ) : (
          <>
            <h2>{habitats[f.settings.environment][0]}</h2>
            <p>
              {habitats[f.settings.environment][1]} Click{" "}
              <strong>Brain Designer</strong> in the top bar to design networks
              (up to 4 hidden layers × 128 units) and starting populations.
            </p>
            <p>
              Four built-in types compete: <strong>Instinct</strong> keeps fixed
              weights; <strong>Adaptive</strong> updates on meals via REINFORCE;{" "}
              <strong>Predictive</strong> runs online TD(λ) actor-critic every
              step; <strong>Hybrid</strong> pairs a fixed Instinct pathway with
              an Adaptive or Predictive pathway via μ = μ_inst + β·μ_learn where
              β mutates at birth.
            </p>
            <p>
              All neural inference and PyTorch autograd backprop run in Python.
              Pause and select any creature to mute hidden neurons in any
              pathway and inspect its exact governing equations and live terms.
            </p>
            <p>
              Each step costs living + movement × speed² + thinking × enabled
              neurons + plasticity upkeep (learning × plastic weights / 1000).
              Swimmers split at 180 energy and die at 0 energy or age 3,600.
            </p>
            <p>
              Presets &amp; conditions opens saved setups. Brain Designer can
              scale each layer tenfold and start one of each built-in type.
              Learning pauses the pond. Compare a swimmer's decisions at birth
              and now, review its energy history, or follow its offspring. Close
              the report and press Play to continue.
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
          onConditions={() => setModal("presets")}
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
