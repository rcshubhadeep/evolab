import {
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Focus,
  Network,
  Zap,
} from "lucide-react";
import {
  kindClass,
  kindColor,
  send,
  update,
  useLab,
  type Brain,
  type Frame,
  type Kind,
} from "./lab";
import { EquationPanel } from "./Equations";
import { ApexTelemetryPanel } from "./ApexPanel";

export function Cell({ kind }: { kind: Kind }) {
  const cls = kindClass(kind);
  const style =
    cls === "custom-kind" ? { color: kindColor(kind).ui } : undefined;
  return (
    <svg
      width="43"
      height="37"
      viewBox="-18 -15 34 30"
      className={cls}
      style={style}
      aria-hidden="true"
    >
      <g transform="rotate(-16 -1 0)" stroke="currentColor" fill="none">
        {/* Short forked tail fin */}
        <path
          d="M-8.2 -1.7 Q-11.5 -3.4 -15 -4.9 Q-12.4 0 -11.4 0 Q-12.4 0 -15 4.9 Q-11.5 3.4 -8.2 1.7 Z"
          fill="currentColor"
          fillOpacity=".35"
          strokeWidth="1.2"
        />
        {/* Sculpted manta wings */}
        <path
          d="M11.2 0 C8.5 -4.4 3.5 -10.8 -1.4 -10.4 C-4.6 -9.8 -5.4 -3.8 -8.6 -1.7 L-8.6 1.7 C-5.4 3.8 -4.6 9.8 -1.4 10.4 C3.5 10.8 8.5 4.4 11.2 0 Z"
          fill="currentColor"
          fillOpacity=".24"
          strokeWidth="1.5"
        />
        {/* Central dorsal ridge */}
        <path
          d="M8.4 0 Q2 -3.3 -6 0 Q2 3.3 8.4 0 Z"
          fill="currentColor"
          fillOpacity=".15"
          strokeWidth="1"
        />
        {/* Type-specific dorsal core */}
        {kind === "hybrid" ? (
          <>
            <circle
              cx="0.6"
              cy="-1.7"
              r="1.4"
              fill="currentColor"
              stroke="none"
            />
            <circle
              cx="0.6"
              cy="1.7"
              r="1.4"
              fill="currentColor"
              fillOpacity=".55"
              strokeWidth="1"
            />
          </>
        ) : kind === "predictive" ? (
          <>
            <circle cx="0.8" cy="0" r="2.5" strokeWidth="1.1" />
            <circle
              cx="0.8"
              cy="0"
              r="1.05"
              fill="currentColor"
              stroke="none"
            />
          </>
        ) : kind === "adaptive" ? (
          <>
            <circle
              cx="2.4"
              cy="0"
              r="1.25"
              fill="currentColor"
              stroke="none"
            />
            <circle
              cx="-1.4"
              cy="0"
              r="1.05"
              fill="currentColor"
              stroke="none"
            />
          </>
        ) : (
          <circle cx="1" cy="0" r="1.5" fill="currentColor" stroke="none" />
        )}
        {/* Twin eyespots */}
        <circle cx="6.4" cy="-2.3" r="1.15" fill="currentColor" stroke="none" />
        <circle cx="6.4" cy="2.3" r="1.15" fill="currentColor" stroke="none" />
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
import { sign } from "./Signals";
const outputs = ["Turn", "Thrust", "Eat", "Store", "Eat pouch"];

function NetworkMap({
  brain: b,
  id,
  settings,
  layerOffset = 0,
  title,
}: {
  brain: Brain;
  id: number;
  settings: Frame["settings"];
  layerOffset?: number;
  title?: string;
}) {
  if (b.hybrid) {
    const instLayers = b.hybrid.instinct.layers.length;
    return (
      <div className="hybrid-maps">
        <div className="hybrid-beta-bar">
          <span>
            Learner blend <b>β = {b.hybrid.beta.toFixed(3)}</b>
          </span>
          <small>{b.hybrid.learner} residual · μ = μ_inst + β·μ_learn</small>
        </div>
        <NetworkMap
          brain={b.hybrid.instinct}
          id={id}
          settings={settings}
          layerOffset={0}
          title="Instinct pathway (fixed)"
        />
        <NetworkMap
          brain={b.hybrid.learner_net}
          id={id}
          settings={settings}
          layerOffset={instLayers}
          title={`Learner pathway (${b.hybrid.learner})`}
        />
      </div>
    );
  }
  if (b.connections.length === 0) {
    return (
      <div className="custom-net-summary">
        <strong>{b.activation}</strong>
        <span>
          Custom Python network · {b.plastic.toLocaleString()} plastic weights
        </span>
      </div>
    );
  }

  const inputLabels = [
    ...(settings.environment === "pond" || settings.environment === "veil"
      ? labels
      : mixedLabels.slice(
          0,
          settings.environment === "archipelago" ||
            settings.environment === "arena"
            ? 12
            : 9,
        )),
    ...(settings.poison_rate && settings.environment !== "veil"
      ? ["Tox L", "Tox F", "Tox R"]
      : []),
    ...(settings.memory
      ? settings.environment === "veil"
        ? ["Last", "Prev", "Time"]
        : ["Mem L", "Mem F", "Mem R"]
      : []),
    ...(settings.predators > 0 ? ["Pred L", "Pred F", "Pred R"] : []),
    ...(settings.storage_cap > 0 ? ["Pouch"] : []),
    ...Array.from({ length: settings.signs }, (_, i) => "Sign " + (i + 1)),
  ];

  const columns: number[][] = [b.inputs, ...b.layers, b.outputs];
  const nCols = columns.length;
  const maxHidden = Math.max(0, ...b.layers.map((l) => l.length));
  const width = nCols >= 4 ? 290 : 264;
  const height = Math.max(
    182,
    (inputLabels.length - 1) * 13 + 18,
    maxHidden > 16 ? Math.min(280, maxHidden * 6 + 24) : 182,
  );
  const leftX = 54;
  const rightX = width - 54;
  const xs = columns.map((_, c) =>
    nCols === 1 ? width / 2 : leftX + (c * (rightX - leftX)) / (nCols - 1),
  );

  const y = (col: number, idx: number) => {
    const count = columns[col].length;
    if (count <= 1) return height / 2;
    const isOutput = col === nCols - 1;
    const maxStep = isOutput ? 43 : col === 0 ? 26 : count <= 10 ? 28 : 16;
    const pad = col === 0 ? 16 : 20;
    const step = Math.min(maxStep, (height - pad) / (count - 1));
    return height / 2 + (idx - (count - 1) / 2) * step;
  };

  const nodeRadius = (col: number) => {
    if (col === 0 || col === nCols - 1) return 5.2;
    const n = columns[col].length;
    if (n <= 10) return 7.5;
    if (n <= 20) return 5.2;
    if (n <= 36) return 3.6;
    return 2.4;
  };

  const color = (v: number) => (v >= 0 ? "#19768a" : "#bc5d2b");
  const totalEdges = b.connections.reduce((s, c) => s + c.total, 0);
  const shownEdges = b.connections.reduce((s, c) => s + c.shown, 0);

  return (
    <>
      {title && <div className="pathway-map-label">{title}</div>}
      <svg
        className="network"
        viewBox={`0 0 ${width} ${height}`}
        style={{ minHeight: height > 182 ? height * 0.86 : undefined }}
        aria-label="Neural activity"
      >
        {b.connections.map((conn, l) =>
          conn.edges.map(([src, dst, weight, signal]) => {
            const srcMuted = l > 0 && b.muted[l - 1]?.[src];
            const dstMuted = l < b.layers.length && b.muted[l]?.[dst];
            const isMuted = srcMuted || dstMuted;
            return (
              <line
                key={`${l}-${src}-${dst}`}
                x1={xs[l]}
                y1={y(l, src)}
                x2={xs[l + 1]}
                y2={y(l + 1, dst)}
                stroke={color(signal)}
                strokeOpacity={
                  isMuted
                    ? 0.025
                    : 0.1 + Math.min(0.72, Math.abs(signal) * 0.75)
                }
                strokeWidth={0.65 + Math.min(Math.abs(weight), 1) * 0.85}
              />
            );
          }),
        )}
        {columns.map((layer, col) => {
          const isInput = col === 0;
          const isOutput = col === nCols - 1;
          const isHidden = !isInput && !isOutput;
          const hiddenIdx = col - 1;
          const r = nodeRadius(col);
          return layer.map((v, i) => {
            const mute = () =>
              send("mute", { id, layer: layerOffset + hiddenIdx, index: i });
            const disabled = isHidden && !!b.muted[hiddenIdx]?.[i];
            const label = isInput
              ? (inputLabels[i] ?? `In ${i + 1}`)
              : isOutput
                ? outputs[i]
                : b.layers.length > 1
                  ? `L${col} Neuron ${i + 1}`
                  : `Neuron ${i + 1}`;
            const mag = Math.min(1, Math.abs(v));
            return (
              <g
                key={`${col}-${i}`}
                transform={`translate(${xs[col]} ${y(col, i)})`}
                {...(isHidden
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
                <title>{`${label}: ${v.toFixed(3)}`}</title>
                {isHidden && (
                  <rect
                    x={-Math.max(10, r + 4)}
                    y={-Math.max(5, r + 2)}
                    width={Math.max(20, (r + 4) * 2)}
                    height={Math.max(10, (r + 2) * 2)}
                    fill="transparent"
                  />
                )}
                <circle
                  r={r}
                  fill="#f7f9fb"
                  stroke={disabled ? "#667283" : color(v)}
                  strokeWidth={r < 4 ? 0.9 : 1.3}
                />
                <circle
                  r={Math.max(1.5, r - 1.2)}
                  fill={color(v)}
                  opacity={disabled ? 0 : 0.12 + 0.88 * mag}
                />
                {disabled && r >= 3.5 && (
                  <path
                    d={`M${-r * 0.45} ${-r * 0.45}L${r * 0.45} ${r * 0.45}M${-r * 0.45} ${r * 0.45}L${r * 0.45} ${-r * 0.45}`}
                    stroke="#425048"
                    strokeWidth={1.1}
                  />
                )}
                {(isInput || isOutput) && (
                  <text
                    x={isInput ? -11 : 11}
                    y={4}
                    textAnchor={isInput ? "end" : "start"}
                  >
                    {label}
                  </text>
                )}
              </g>
            );
          });
        })}
      </svg>
      {shownEdges < totalEdges && (
        <small className="edge-note">
          Showing {shownEdges.toLocaleString()} / {totalEdges.toLocaleString()}{" "}
          strongest connections
        </small>
      )}
    </>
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
            <div className={"avatar " + kindClass(s.kind)}>
              <Cell kind={s.kind} />
            </div>
            <div>
              <strong>Creature #{String(s.id).padStart(3, "0")}</strong>
              <div
                className={kindClass(s.kind) + " capitalize"}
                style={
                  kindClass(s.kind) === "custom-kind"
                    ? { color: kindColor(s.kind).ui }
                    : undefined
                }
              >
                {s.kind}
              </div>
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
              ) : f.settings.environment === "pond" ||
                f.settings.environment === "veil" ? (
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
          {f.settings.environment === "veil" &&
            f.settings.memory &&
            s.memory && (
              <div className="vision">
                <span>
                  Last meal <b>{(60 * s.memory[0]).toFixed(1)}</b>
                </span>
                <span>
                  Previous <b>{(60 * s.memory[1]).toFixed(1)}</b>
                </span>
                <small>Recency {Math.round(100 * s.memory[2])}%</small>
              </div>
            )}
          {s.sent !== undefined && (
            <div className="vision">
              <span>
                Sent <b>{sign(s.sent)}</b>
              </span>
              <span>
                Heard <b>{sign(s.heard ?? 0)}</b>
              </span>
              <small>
                {f.settings.signs} signs · free
                {f.settings.signs === 30 ? " · 10× network" : ""}
              </small>
            </div>
          )}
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
          {f.settings.storage_cap > 0 && (
            <div className="vision">
              <span>
                Storage pouch{" "}
                <b>
                  {s.pouch?.length ?? 0} / {f.settings.storage_cap}
                </b>
              </span>
              <small>
                {s.pouch && s.pouch.length > 0
                  ? s.pouch.map(([k]) => k).join(" · ")
                  : "Empty"}
              </small>
            </div>
          )}
          {s.kind === "hybrid" && f.brain.hybrid && (
            <div className="vision">
              <span>
                Blend β <b>{f.brain.hybrid.beta.toFixed(3)}</b>
              </span>
              <span>
                Pop. mean β <b>{(f.metrics.mean_beta ?? 0).toFixed(3)}</b>
              </span>
            </div>
          )}
          <div className="sectionTitle divider">
            <Network />
            {s.kind === "apex" ? "Deep RL (SAC)" : "Neural activity"}
          </div>
          {s.kind === "apex" && f.apex ? (
            <>
              <div className="decisions" aria-live="polite">
                <div>
                  <strong>{f.paused ? (comparison?.label ?? "Policy mean") : "Policy mean"}</strong>
                  <span>{f.paused && comparison ? "Before → Now" : "Action"}</span>
                </div>
                {f.brain.outputs.map((v, j) => (
                  <div key={j}>
                    <span>{outputs[j]}</span>
                    <code>
                      {f.paused && comparison && (
                        <span>{comparison.outputs[j].toFixed(4)} → </span>
                      )}
                      {v.toFixed(4)}
                    </code>
                  </div>
                ))}
              </div>
              <ApexTelemetryPanel apex={f.apex} params={f.brain.params} />
            </>
          ) : (
            <>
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
              {!f.paused && f.brain.connections.length > 0 && (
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
              {f.brain.layers.length > 0 && (
                <small className="tip">
                  {f.paused
                    ? "Click any hidden neuron to mute it and compare outputs."
                    : "Pause to compare decisions or mute a hidden neuron."}
                </small>
              )}
            </>
          )}
          {f.equations && <EquationPanel equations={f.equations} />}
        </>
      )}
    </aside>
  );
}
