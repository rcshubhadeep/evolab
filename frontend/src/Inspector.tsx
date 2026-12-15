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
      <g transform="rotate(-23 23 19)" fill="currentColor">
        <path
          d="M23 18Q19 11 6 9Q7 17 23 18M23 20Q19 27 6 29Q7 21 23 20"
          opacity=".7"
        />
        <path
          d="M2 21Q6 16 13 18C23 5 40 6 41 19C41 30 24 33 13 21Q5 18 2 21"
          stroke="#fff"
          strokeOpacity=".5"
        />
        <circle cx="24" cy="19" r="5" fill="#17313d" opacity=".6" />
        <circle cx="24" cy="19" r="2" fill="white" />
        {[15, 23].map((y) => (
          <g key={y}>
            <circle cx="34" cy={y} r="3.3" fill="white" />
            <circle cx="35" cy={y} r="2" fill="#172033" />
          </g>
        ))}
      </g>
    </svg>
  );
}

const labels = ["Left", "Front", "Right", "Rivals", "Energy", "Speed"];
const outputs = ["Turn", "Thrust", "Eat"];
function NetworkMap({ brain: b, id }: { brain: Brain; id: number }) {
  const xs = [58, 131, 204];
  const layers = [b.inputs, b.hidden, b.outputs];
  const y = (l: number, i: number) =>
    90 + (i - (layers[l].length - 1) / 2) * [26, 22, 43][l];
  const color = (v: number) => (v >= 0 ? "#008d84" : "#ce5723");
  return (
    <svg className="network" viewBox="0 0 264 182" aria-label="Neural activity">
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
          const label = [labels[i], "Neuron " + (i + 1), outputs[i]][l];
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
              <circle
                r={l === 1 ? 7 : 5.5}
                fill="#f9fbf6"
                stroke={disabled ? "#667283" : color(v)}
              />
              <circle
                r={l === 1 ? 6 : 5}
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
  const i = f.swimmers.findIndex((s) => s.id === f.selected);
  const s = f.swimmers[i];
  const cycle = (delta: number) =>
    send("select", {
      id: f.swimmers[(i + delta + f.swimmers.length) % f.swimmers.length].id,
    });
  return (
    <aside className="panel inspector">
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
              Meals<b>{s.meals}</b>
            </span>
            <span>
              Offspring<b>{s.offspring}</b>
            </span>
          </div>
          <div className="sectionTitle divider">
            <Network />
            Neural activity
          </div>
          <NetworkMap brain={f.brain} id={s.id} />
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
          <small className="tip">
            Click a middle neuron to mute or enable it.
          </small>
        </>
      )}
    </aside>
  );
}
