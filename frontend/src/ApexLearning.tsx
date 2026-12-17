import { useState } from "react";
import type { ApexEpisode, ApexTelemetry } from "./lab";

type Series = {
  key: string;
  label: string;
  color: string;
  values: number[];
  dashed?: boolean;
};

function movingAvg(vals: number[], win = 5): number[] {
  return vals.map((_, i) => {
    const start = Math.max(0, i - win + 1);
    const slice = vals.slice(start, i + 1);
    return slice.reduce((a, b) => a + b, 0) / slice.length;
  });
}

function ApexChart({
  title,
  subtitle,
  episodes,
  series,
  zeroFloor = true,
}: {
  title: string;
  subtitle: string;
  episodes: ApexEpisode[];
  series: Series[];
  zeroFloor?: boolean;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const n = episodes.length;
  const allVals = series.flatMap((s) => s.values);
  const rawMin = allVals.length ? Math.min(...allVals) : 0;
  const rawMax = allVals.length ? Math.max(...allVals) : 1;
  const lo = zeroFloor ? Math.min(0, rawMin) : rawMin - Math.abs(rawMax - rawMin) * 0.1 - 0.5;
  const hi = Math.max(lo + 1, rawMax * 1.12);

  const W = 320;
  const H = 104;
  const padL = 30;
  const padR = 8;
  const padT = 8;
  const padB = 18;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xOf = (i: number) =>
    n <= 1 ? padL + plotW / 2 : padL + (i / (n - 1)) * plotW;
  const yOf = (v: number) => padT + plotH - ((v - lo) / (hi - lo)) * plotH;

  const active = hoverIdx !== null && hoverIdx < n ? hoverIdx : null;

  return (
    <div className="apex-chart-card">
      <div className="apex-chart-head">
        <div>
          <strong>{title}</strong>
          <small>{subtitle}</small>
        </div>
        <div className="apex-chart-legend">
          {series.map((s) => (
            <span key={s.key}>
              <i style={{ background: s.color }} />
              {s.label}
            </span>
          ))}
        </div>
      </div>

      {n === 0 ? (
        <div className="apex-chart-empty">
          Waiting for Generation 1 to finish…
        </div>
      ) : (
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="apex-chart-svg"
          onPointerLeave={() => setHoverIdx(null)}
          onPointerMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const rel = ((e.clientX - rect.left) / rect.width) * W;
            const frac = Math.max(0, Math.min(1, (rel - padL) / plotW));
            setHoverIdx(Math.round(frac * (n - 1)));
          }}
        >
          {[0, 0.5, 1].map((t) => {
            const val = lo + (hi - lo) * t;
            const y = yOf(val);
            return (
              <g key={t}>
                <line
                  x1={padL}
                  y1={y}
                  x2={W - padR}
                  y2={y}
                  stroke="currentColor"
                  strokeOpacity="0.12"
                />
                <text
                  x={padL - 4}
                  y={y + 3}
                  textAnchor="end"
                  fontSize="8.5"
                  fill="currentColor"
                  opacity="0.58"
                >
                  {Math.abs(val) >= 100 ? Math.round(val) : val.toFixed(val % 1 ? 1 : 0)}
                </text>
              </g>
            );
          })}

          {series.map((s) => {
            if (n === 1) {
              return (
                <circle
                  key={s.key}
                  cx={xOf(0)}
                  cy={yOf(s.values[0])}
                  r="3.2"
                  fill={s.color}
                />
              );
            }
            const pts = s.values
              .map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`)
              .join(" ");
            return (
              <polyline
                key={s.key}
                fill="none"
                stroke={s.color}
                strokeWidth={s.dashed ? 1.5 : 1.9}
                strokeDasharray={s.dashed ? "4 3" : undefined}
                strokeOpacity={s.dashed ? 0.85 : 1}
                points={pts}
              />
            );
          })}

          {active !== null && (
            <>
              <line
                x1={xOf(active)}
                y1={padT}
                x2={xOf(active)}
                y2={H - padB}
                stroke="#355269"
                strokeDasharray="2 2"
              />
              {series.map((s) => (
                <circle
                  key={s.key}
                  cx={xOf(active)}
                  cy={yOf(s.values[active])}
                  r="3"
                  fill={s.color}
                  stroke="#fff"
                  strokeWidth="1"
                />
              ))}
            </>
          )}

          <text
            x={padL}
            y={H - 4}
            fontSize="8.5"
            fill="currentColor"
            opacity="0.55"
          >
            Gen {episodes[0].episode}
          </text>
          <text
            x={W - padR}
            y={H - 4}
            textAnchor="end"
            fontSize="8.5"
            fill="currentColor"
            opacity="0.55"
          >
            Gen {episodes[n - 1].episode}
          </text>
        </svg>
      )}

      {active !== null && (
        <div className="apex-chart-readout">
          <b>Gen {episodes[active].episode}</b>
          {series.map((s) => (
            <span key={s.key}>
              <i style={{ background: s.color }} />
              {s.label}:{" "}
              <b>
                {Number.isInteger(s.values[active])
                  ? s.values[active]
                  : s.values[active].toFixed(2)}
              </b>
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

export function ApexLearningView({ apex }: { apex: ApexTelemetry }) {
  const completed = apex.episodes;
  // Append the current live in-progress generation so early runs still display real numbers.
  const currentLive: ApexEpisode = {
    episode: apex.episode,
    start_tick: 0,
    end_tick: 0,
    steps: apex.episode_steps,
    meals: apex.episode_meals,
    spores: 0,
    poisons: apex.episode_poisons,
    stored: apex.episode_stored,
    stored_poisons: apex.episode_stored_poisons,
    ate_stored: apex.episode_ate_stored,
    collisions: apex.episode_collisions,
    predator_chases: apex.episode_predator_chases,
    predator_hits: apex.episode_predator_hits,
    predator_escapes: apex.episode_predator_escapes,
    total_return: apex.episode_return,
    mean_q: apex.q_value ?? 0,
    alpha: apex.alpha,
    critic_loss: apex.critic_loss,
    updates: apex.updates,
  };
  const data = completed.length >= 2 ? completed : [...completed, currentLive];

  const stepsVals = data.map((e) => e.steps);
  const totalEdible = data.reduce((a, e) => a + e.meals, 0);
  const totalPoison = data.reduce((a, e) => a + e.poisons, 0);
  const totalStored = data.reduce((a, e) => a + e.stored, 0);
  const totalAteStored = data.reduce((a, e) => a + e.ate_stored, 0);
  const totalEscapes = data.reduce((a, e) => a + e.predator_escapes, 0);
  const totalHits = data.reduce((a, e) => a + e.predator_hits, 0);

  return (
    <div className="apex-learning">
      <div className="apex-kpi-strip">
        <div>
          <span>Generation</span>
          <b>#{apex.episode}</b>
        </div>
        <div>
          <span>Best / Avg (10)</span>
          <b>
            {apex.best_steps} / {apex.recent_mean_steps || apex.episode_steps}
          </b>
        </div>
        <div>
          <span>Edible / Poison</span>
          <b>
            {totalEdible} / {totalPoison}
          </b>
        </div>
        <div>
          <span>Stored / Eaten</span>
          <b>
            {totalStored} / {totalAteStored}
          </b>
        </div>
        <div>
          <span>Escapes / Bites</span>
          <b>
            {totalEscapes} / {totalHits}
          </b>
        </div>
        <div>
          <span>SAC Updates</span>
          <b>
            {apex.updates.toLocaleString()} ({apex.device.toUpperCase()})
          </b>
        </div>
      </div>

      {completed.length < 2 && (
        <p className="apex-learning-note">
          Showing live progress for Generation #{apex.episode}. Full multi-generation trend lines fill in automatically as generations complete.
        </p>
      )}

      <div className="apex-chart-grid">
        <ApexChart
          title="Lifespan over generations"
          subtitle="Survival steps per generation + 5-gen moving average"
          episodes={data}
          series={[
            { key: "steps", label: "Steps", color: "#10b981", values: stepsVals },
            {
              key: "avg",
              label: "Avg (5)",
              color: "#1c5a7a",
              values: movingAvg(stepsVals, 5),
              dashed: true,
            },
          ]}
        />

        <ApexChart
          title="Food vs. Poison intake"
          subtitle="Edible meals (fresh + stored) vs. poison eaten"
          episodes={data}
          series={[
            {
              key: "meals",
              label: "Edible",
              color: "#2e8b57",
              values: data.map((e) => e.meals),
            },
            {
              key: "poisons",
              label: "Poison",
              color: "#d94862",
              values: data.map((e) => e.poisons),
            },
          ]}
        />

        <ApexChart
          title="Storing behavior"
          subtitle="Items stashed, eaten from pouch, and poison stashed"
          episodes={data}
          series={[
            {
              key: "stored",
              label: "Stored",
              color: "#246b94",
              values: data.map((e) => e.stored),
            },
            {
              key: "ate_stored",
              label: "Ate pouch",
              color: "#10b981",
              values: data.map((e) => e.ate_stored),
            },
            {
              key: "stored_poisons",
              label: "Stashed poison",
              color: "#d94862",
              values: data.map((e) => e.stored_poisons),
              dashed: true,
            },
          ]}
        />

        <ApexChart
          title="Predator avoidance"
          subtitle="Line-of-sight escapes vs. predator bites taken"
          episodes={data}
          series={[
            {
              key: "escapes",
              label: "Escapes",
              color: "#0d7c58",
              values: data.map((e) => e.predator_escapes),
            },
            {
              key: "hits",
              label: "Bites",
              color: "#d94862",
              values: data.map((e) => e.predator_hits),
            },
          ]}
        />

        <ApexChart
          title="Collisions per generation"
          subtitle="Total rock and wall bounces"
          episodes={data}
          series={[
            {
              key: "collisions",
              label: "Collisions",
              color: "#c47625",
              values: data.map((e) => e.collisions),
            },
          ]}
        />

        <ApexChart
          title="Total return & Mean Q-value"
          subtitle="Cumulative reward and twin-critic value estimate"
          episodes={data}
          zeroFloor={false}
          series={[
            {
              key: "ret",
              label: "Return",
              color: "#6243c2",
              values: data.map((e) => e.total_return),
            },
            {
              key: "q",
              label: "Mean Q",
              color: "#046577",
              values: data.map((e) => e.mean_q),
              dashed: true,
            },
          ]}
        />
      </div>
    </div>
  );
}
