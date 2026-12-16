import {
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Focus,
  Network,
  Zap,
} from "lucide-react";
import { send, update, useLab, type Brain, type Frame, type Kind } from "./lab";

export function Cell({ kind }: { kind: Kind }) {
  return (
    <svg
      width="43"
      height="37"
      viewBox="0 0 46 38"
      className={kind}
      aria-hidden="true"
    >
      <g transform="rotate(-20 23 19)" stroke="currentColor" fill="none">
        <path
          strokeWidth="1.2"
          d="M2 23C9 12 11 24 18 18M3 25Q7 20 11 21T19 19"
        />
        <path
          d="M13 19C23 12 34 5 43 19C34 33 23 26 13 19Z"
          fill="currentColor"
          fillOpacity=".18"
          strokeWidth="1.7"
        />
        {[0, 1, 2, 3, 4].map((i) => (
          <path
            key={i}
            d={`M${17 + i * 2} ${17 - 0.55 * i}q3 ${2 + 0.55 * i} 0 ${4 + 1.1 * i}`}
          />
        ))}
        <circle cx="32" cy="19" r="4.6" strokeWidth="2.3" />
        <circle cx="32" cy="19" r="1.6" fill="currentColor" />
      </g>
    </svg>
  );
}

const labels = ["Left", "Front", "Right", "Rivals", "Energy", "Speed"];
const mixedLabels = [
  "Alg L",
  "Alg F",
  "Alg R",
  "Rivals",
  "Energy",
  "Speed",
  "Spore L",
  "Spore F",
  "Spore R",
  "Rock L",
  "Rock F",
  "Rock R",
];
const outputs = ["Turn", "Thrust", "Eat"];
function NetworkMap({
  brain: b,
  id,
  settings,
}: {
  brain: Brain;
  id: number;
  settings: Frame["settings"];
}) {
  const inputLabels = [
    ...(settings.environment === "pond"
      ? labels
      : mixedLabels.slice(0, settings.environment === "archipelago" ? 12 : 9)),
    ...(settings.poison_rate ? ["Tox L", "Tox F", "Tox R"] : []),
    ...(settings.memory ? ["Mem L", "Mem F", "Mem R"] : []),
  ];
  const height = Math.max(182, (inputLabels.length - 1) * 13 + 16);
  const xs = [58, 131, 204];
  const layers = [b.inputs, b.hidden, b.outputs];
  const y = (l: number, i: number) =>
    height / 2 +
    (i - (layers[l].length - 1) / 2) *
      [
        Math.min(26, (height - 16) / (b.inputs.length - 1)),
        Math.min(29, (height - 24) / 7),
        43,
      ][l];
  const color = (v: number) => (v >= 0 ? "#19768a" : "#bc5d2b");
  return (
    <svg
      className="network"
      viewBox={`0 0 264 ${height}`}
      style={{ minHeight: height > 182 ? height * 0.86 : undefined }}
      aria-label="Neural activity"
    >
      {[b.sensory, b.motor].map((matrix, l) =>
        matrix.map((row, i) =>
          row.map((weight, j) => {
            const signal = weight * layers[l][i];
            return (
              <line
                key={l + "-" + i + "-" + j}
                x1={xs[l]}
                y1={y(l, i)}
                x2={xs[l + 1]}
                y2={y(l + 1, j)}
                stroke={color(signal)}
                strokeOpacity={
                  b.muted[l === 0 ? j : i]
                    ? 0.025
                    : 0.12 + Math.min(0.74, Math.abs(signal) * 0.8)
                }
                strokeWidth={0.8 + Math.min(Math.abs(weight), 1)}
              />
            );
          }),
        ),
      )}
      {layers.map((layer, l) =>
        layer.map((v, i) => {
          const mute = () => send("mute", { id, index: i });
          const disabled = l === 1 && b.muted[i];
          const label = [inputLabels[i], "Neuron " + (i + 1), outputs[i]][l];
          return (
            <g
              key={l + "-" + i}
              transform={"translate(" + xs[l] + " " + y(l, i) + ")"}
              {...(l === 1
                ? {
                    role: "button",
                    tabIndex: 0,
                    "aria-label": (disabled ? "Enable " : "Mute ") + label,
                    onClick: mute,
                    onKeyDown: (e: React.KeyboardEvent) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        mute();
                      }
                    },
                  }
                : {})}
            >
              <title>{label + " " + v.toFixed(3)}</title>
              {l === 1 && (
                <rect
                  x="-17"
                  y="-11"
                  width="34"
                  height="22"
                  fill="transparent"
                />
              )}
              <circle
                r={l === 1 ? 8.5 : 5.5}
                fill="#f7f9fb"
                stroke={disabled ? "#667283" : color(v)}
              />
              <circle
                r={l === 1 ? 7 : 5}
                fill={color(v)}
                opacity={disabled ? 0 : 0.12 + 0.88 * Math.abs(v)}
              />
              {disabled && <path d="M-4 -4L4 4M-4 4L4 -4" stroke="#425048" />}
              {l !== 1 && (
                <text
                  x={l === 0 ? -13 : 13}
                  y={4}
                  textAnchor={l === 0 ? "end" : "start"}
                >
                  {label}
                </text>
              )}
            </g>
          );
        }),
      )}
    </svg>
  );
}

export function Inspector({ frame: f }: { frame: Frame }) {
  const follow = useLab((s) => s.follow);
  const comparison = useLab((s) => s.comparison);
  const i = f.swimmers.findIndex((s) => s.id === f.selected);
  const s = f.swimmers[i];
  const cycle = (delta: number) =>
    send("select", {
      id: f.swimmers[(i + delta + f.swimmers.length) % f.swimmers.length].id,
    });
  return (
    <aside className={"panel inspector" + (f.paused ? " inspecting" : "")}>
      <div className="sectionTitle">
        <Crosshair /> Inspector
        <div className="cycle">
          <button
            title="Previous creature"
            disabled={f.swimmers.length < 2}
            onClick={() => cycle(-1)}
          >
            <ChevronLeft />
          </button>
          <button
            title="Next creature"
            disabled={f.swimmers.length < 2}
            onClick={() => cycle(1)}
          >
            <ChevronRight />
          </button>
        </div>
      </div>
      {!s || !f.brain ? (
        <p>Add a swimmer to inspect its brain.</p>
      ) : (
        <>
          <div className="identity">
            <div className={"avatar " + s.kind}>
              <Cell kind={s.kind} />
            </div>
            <div>
              <strong>Creature #{String(s.id).padStart(3, "0")}</strong>
              <div className={s.kind + " capitalize"}>{s.kind}</div>
            </div>
            <button
              title={follow ? "Stop following" : "Follow creature"}
              aria-pressed={follow}
              onClick={() => update({ follow: !follow, zoom: follow ? 1 : 2 })}
            >
              <Focus />
            </button>
          </div>
          <div className="energy">
            <div className="row">
              <Zap /> Energy <span className="spacer" />
              <b>{s.energy.toFixed(1)}</b>
              <small>/ 200</small>
            </div>
            <div className="bar">
              <div style={{ width: s.energy / 2 + "%" }} />
            </div>
          </div>
          <div className="facts">
            <span>
              Age
              <b>
                {s.age.toLocaleString()} <small>steps</small>
              </b>
            </span>
            <span>
              Generation<b>{s.generation}</b>
            </span>
            <span>
              {f.settings.poison_rate ? (
                <>
                  Meals / toxic
                  <b>
                    {s.meals} / {s.poison_meals}
                  </b>
                </>
              ) : f.settings.environment === "pond" ? (
                <>
                  Meals<b>{s.meals}</b>
                </>
              ) : (
                <>
                  Algae / spores
                  <b>
                    {s.meals - s.spore_meals} / {s.spore_meals}
                  </b>
                </>
              )}
            </span>
            <span>
              Offspring<b>{s.offspring}</b>
            </span>
          </div>
          {(f.settings.evolve_sensors || f.settings.phase_steps > 0) && (
            <div className="vision">
              <span>
                Sight <b>{Number(f.sight.toFixed(1))}</b>
              </span>
              <span>
                Side angle <b>±{Number(s.spread.toFixed(1))}°</b>
              </span>
              {f.settings.evolve_sensors && (
                <small>
                  Daylight mean · {f.metrics.mean_sight} units, ±
                  {f.metrics.mean_spread}°
                </small>
              )}
            </div>
          )}
          <div className="sectionTitle divider">
            <Network />
            Neural activity
          </div>
          {f.paused && (
            <div className="decisions" aria-live="polite">
              <div>
                <strong>{comparison?.label ?? "Before noise"}</strong>
                <span>{comparison ? "Before → Now" : "Now"}</span>
              </div>
              {f.brain.outputs.map((v, j) => (
                <div key={j}>
                  <span>{outputs[j]}</span>
                  <code>
                    {comparison && (
                      <span>{comparison.outputs[j].toFixed(4)} → </span>
                    )}
                    {v.toFixed(4)}
                  </code>
                </div>
              ))}
            </div>
          )}
          <NetworkMap brain={f.brain} id={s.id} settings={f.settings} />
          {!f.paused && (
            <div className="legend">
              <span>
                <i className="adaptive" />
                Positive
              </span>
              <span>
                <i className="instinct" />
                Negative
              </span>
            </div>
          )}
          <small className="tip">
            {f.paused
              ? "Click a middle neuron to compare outputs before exploration noise."
              : "Pause to compare decisions or mute a neuron."}
          </small>
        </>
      )}
    </aside>
  );
}
