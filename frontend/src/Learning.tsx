import { useState, type CSSProperties } from "react";
import { kindColor, send, useLab, type ApexTelemetry } from "./lab";
import "./learning.css";
import { Signals, type Voice } from "./Signals";
import { ApexLearningView } from "./ApexLearning";

type Sample = {
  age: number;
  energy: number;
  meals: number;
  poison: number;
  drift: number | null;
  sent: number;
  heard: number;
};
type Traits = { sight: number; spread: number; beta: number | null };
type Response = { cue: string; birth: number[]; current: number[] };
type Entry = {
  id: number;
  kind: string;
  generation: number;
  end: "alive" | "energy" | "age";
};
type Life = Entry & {
  tick: number;
  offspring: number;
  signals: Voice | null;
  samples: Sample[];
  traits: Traits;
  costs: Record<string, number>;
  responses: Response[];
  parent: {
    id: number;
    traits: Traits;
    responses: Response[];
    mutation_rms: number | null;
    signals: Voice | null;
  } | null;
};
export type Report = {
  signs: number;
  deliveries: number;
  tick: number;
  creature: Life | null;
  apex?: ApexTelemetry;
  roster: (Entry & { parent: number | null })[];
  population: Record<
    | "living"
    | "births"
    | "deaths"
    | "energy"
    | "age"
    | "unknown"
    | "archive_limit"
    | "cost"
    | "supply",
    number
  >;
};
const actions = ["Turn", "Thrust", "Eat", "Store", "Eat pouch"];
const fmt = (v: number) => v.toFixed(3);
const whose = (entry: Entry) =>
  `#${entry.id} · ${entry.kind} · Gen ${entry.generation}${entry.end === "alive" ? "" : " · deceased"}`;
const load = (id: number) => send("report", { id });

function Responses({
  life,
  inherit,
  action,
  choose,
}: {
  life: Life;
  inherit: boolean;
  action: number;
  choose: (n: number) => void;
}) {
  if (!life.responses.length)
    return <p>This custom brain does not expose comparable birth weights.</p>;
  const parent = inherit ? life.parent : null;
  const headers = parent
    ? ["Parent at birth", "Parent at split", "Child at birth"]
    : ["At birth", life.end === "alive" ? "Now" : "Last step"];
  const actionCount = life.responses[0]?.current.length ?? 3;
  const visibleActions = actions.slice(0, actionCount);
  const activeAction = Math.min(action, visibleActions.length - 1);
  return (
    <>
      <div className="lr-choices">
        <div className="speeds">
          {visibleActions.map((name, i) => (
            <button
              key={name}
              onClick={() => choose(i)}
              aria-pressed={i === activeAction}
            >
              {name}
            </button>
          ))}
        </div>
        <small>
          {
            [
              "Negative turns left. Positive turns right.",
              "Higher values increase swimming speed.",
              "Above zero, the swimmer tries to eat nearby food.",
              "Above zero, the swimmer stashes nearby food into its pouch.",
              "Above zero, the swimmer eats the oldest item from its pouch.",
            ][activeAction]
          }
        </small>
      </div>
      <div className="lr-scroll">
        <table className="lr-cues">
          <thead>
            <tr>
              <th>Test signal</th>
              <th>
                <div className="lr-scale">
                  <span>−1</span>
                  <span>0</span>
                  <span>+1</span>
                </div>
              </th>
              {headers.map((h, i) => (
                <th key={h}>
                  <i className={"lr-dot d" + i} />
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {life.responses.map((r) => {
              const p = parent?.responses.find((item) => item.cue === r.cue);
              const values = p
                ? [
                    p.birth[activeAction],
                    p.current[activeAction],
                    r.birth[activeAction],
                  ]
                : [r.birth[activeAction], r.current[activeAction]];
              const points = values.map((v) => (v + 1) * 50);
              const min = Math.min(...points);
              return (
                <tr key={r.cue}>
                  <th scope="row">{r.cue}</th>
                  <td>
                    <div className="lr-rail" aria-hidden="true">
                      <b
                        style={{
                          left: min + "%",
                          width: Math.max(...points) - min + "%",
                        }}
                      />
                      {points.map((x, i) => (
                        <i
                          key={i}
                          className={"lr-dot d" + i}
                          style={{ left: x + "%" }}
                        />
                      ))}
                    </div>
                  </td>
                  {values.map((v, i) => (
                    <td key={i}>{fmt(v)}</td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <small>
        Each row uses identical sensor readings for every network, with energy
        110, speed 1.5, and no rivals, memory, mutes or exploration noise.
        Changes show a different response. They don’t establish better foraging.
      </small>
    </>
  );
}

function Lifetime({ life }: { life: Life }) {
  const series = life.samples;
  const last = series.at(-1)!;
  const [idx, setIdx] = useState(series.length - 1);
  const selected = series[idx];
  const start = series[0].age;
  const x = (s: Sample) =>
    ((s.age - start) / Math.max(1, last.age - start)) * 100;
  return (
    <>
      {start > 0 && (
        <p>
          This save has no earlier samples. Recording starts at age {start}.
          Birth weights are still available for built-in brains.
        </p>
      )}
      {series.length > 1 ? (
        <>
          <div className="lr-sample">
            Age {selected.age} · {selected.meals} meals including{" "}
            {selected.poison} toxic
          </div>
          {(["energy", "drift"] as const).map((field) => {
            if (last[field] === null) return null;
            const high =
              field === "energy"
                ? 200
                : Math.max(...series.map((s) => s.drift ?? 0));
            const y = (s: Sample) =>
              98 - (96 * Math.max(0, s[field] ?? 0)) / (high || 1);
            const format = (v: number) =>
              field === "energy" ? v.toFixed(1) : v.toFixed(5);
            return (
              <div key={field} className="lr-line">
                <div className="row">
                  {field === "energy"
                    ? "Energy"
                    : "Change in policy weights since birth (RMS)"}{" "}
                  <b>{format(selected[field]!)}</b>
                </div>
                <div
                  className="lr-plot"
                  onPointerMove={(e) => {
                    const b = e.currentTarget.getBoundingClientRect();
                    const pos = (100 * (e.clientX - b.left)) / b.width;
                    setIdx(
                      series.reduce(
                        (best, s, i) =>
                          Math.abs(x(s) - pos) < Math.abs(x(series[best]) - pos)
                            ? i
                            : best,
                        0,
                      ),
                    );
                  }}
                >
                  <svg
                    viewBox="0 0 100 100"
                    preserveAspectRatio="none"
                    role="img"
                    aria-label={field + " over age"}
                  >
                    <polyline
                      points={series.map((s) => x(s) + "," + y(s)).join(" ")}
                      fill="none"
                      stroke={field === "energy" ? "#167969" : "#5d53ab"}
                      strokeWidth="2"
                      vectorEffect="non-scaling-stroke"
                    />
                  </svg>
                  <div
                    className="lr-marker"
                    style={{ left: x(selected) + "%" }}
                  >
                    <i style={{ top: y(selected) + "%" }} />
                  </div>
                  <small>{format(high)}</small>
                  <small>0</small>
                </div>
              </div>
            );
          })}
          <input
            type="range"
            aria-label="Sample age"
            min={0}
            max={series.length - 1}
            value={idx}
            style={
              {
                "--percent": (100 * idx) / (series.length - 1) + "%",
              } as CSSProperties
            }
            onChange={(e) => setIdx(Number(e.target.value))}
          />
          <div className="lr-scale">
            <small>Age {start}</small>
            <small>Age {last.age}</small>
          </div>
          <small>
            Samples every 50 steps plus the latest reading. Energy also falls
            when a parent splits. RMS measures changes to policy weights and
            biases, excluding the separate value head.
          </small>
        </>
      ) : (
        <p>
          Advance the simulation for a second reading. This swimmer has one
          recorded point.
        </p>
      )}
      <div className="lr-costs">
        {Object.entries(life.costs).map(([k, v]) => (
          <span key={k}>
            {k === "upkeep" ? "Learning" : k}
            <b>{v.toFixed(4)}</b>
          </span>
        ))}
      </div>
      <small>Energy cost at the recorded speed and settings, per step.</small>
    </>
  );
}

function Family({ report, life }: { report: Report; life: Life }) {
  const kids = report.roster.filter((s) => s.parent === life.id);
  const parent = life.parent;
  const traits = (t: Traits) =>
    `Sight ${t.sight.toFixed(1)} · ±${t.spread.toFixed(1)}°` +
    (t.beta !== null ? ` · β ${fmt(t.beta)}` : "");
  return (
    <>
      <div className="lr-family">
        {parent && (
          <div>
            <button
              disabled={!report.roster.some((s) => s.id === parent.id)}
              onClick={() => load(parent.id)}
            >
              Parent #{parent.id}
            </button>
            <span>{traits(parent.traits)}</span>
          </div>
        )}
        <div>
          <strong>
            #{life.id} · Gen {life.generation}
          </strong>
          <span>{traits(life.traits)}</span>
        </div>
        <div>
          <strong>{life.offspring} offspring</strong>
          {kids.map((s) => (
            <button key={s.id} onClick={() => load(s.id)}>
              #{s.id} {s.end !== "alive" ? "(died)" : ""}
            </button>
          ))}
        </div>
      </div>
      {kids.length < life.offspring && (
        <small>
          Some offspring predate recording or have left the archive.
        </small>
      )}
      {!parent && (
        <p>
          {life.generation === 1
            ? "This swimmer started independently. It has no parent."
            : "The snapshot did not record this swimmer’s parent."}{" "}
          {kids.length
            ? "Choose an offspring above to see what it inherited."
            : "Choose a later generation to compare it with its parent."}
        </p>
      )}
      {parent?.mutation_rms != null && (
        <p>
          Parent to child weight change at birth ·{" "}
          <b>{parent.mutation_rms.toFixed(5)} RMS</b>. The child inherits the
          parent’s birth weights with mutation. Lifetime edits and mutes stay
          with the parent.
        </p>
      )}
    </>
  );
}

function Population({ population: p }: Pick<Report, "population">) {
  const high = Math.max(p.cost, Math.abs(p.supply), 0.001);
  return (
    <>
      <h3>Population at this step</h3>
      <div className="lr-facts">
        <strong>{p.living} alive</strong>
        <span>{p.births} births</span>
        <span>{p.deaths} deaths</span>
      </div>
      <div className="lr-budget">
        {["Current energy cost", "Expected energy from regrowth"].map(
          (key, i) => {
            const n = i ? p.supply : p.cost;
            return (
              <div key={key}>
                <div className="row">
                  {key}
                  <b>{fmt(n)} / step</b>
                </div>
                <div>
                  <div
                    style={{
                      width: (Math.abs(n) / high) * 100 + "%",
                      background: i && n >= 0 ? "#197d72" : "#b15b37",
                    }}
                  />
                </div>
              </div>
            );
          },
        )}
      </div>
      <p>
        Cost uses the living swimmers’ current speeds. Regrowth assumes there is
        room for food and every new item is eaten, including poison. Food
        already in the water and missed meals can make actual intake very
        different.
      </p>
      <h3>Recorded deaths</h3>
      <div className="lr-facts">
        <span>
          Out of energy <b>{p.energy}</b>
        </span>
        <span>
          Age limit <b>{p.age}</b>
        </span>
        <span>
          Unknown <b>{p.unknown}</b>
        </span>
      </div>
      <p>
        Older saves only include a death count. New runs keep individual records
        for the last {p.archive_limit} deaths. Select a swimmer above to inspect
        its final readings.
      </p>
    </>
  );
}

export function Learning() {
  const { report, error } = useLab();
  const [tab, setTab] = useState("Decisions");
  const [action, choose] = useState(2);
  const life = report?.creature;
  const last = life?.samples.at(-1);
  return (
    <>
      <div className="lr-title">
        <h2>Learning &amp; inheritance</h2>
        {report && <small>Paused · Step {report.tick.toLocaleString()}</small>}
        {life && (
          <select
            aria-label="Swimmer record"
            value={life.id}
            onChange={(e) => load(Number(e.target.value))}
          >
            {report.roster.map((s) => (
              <option key={s.id} value={s.id}>
                {whose(s)}
              </option>
            ))}
          </select>
        )}
      </div>
      {error && <p role="alert">{error}</p>}
      {!report ? (
        !error && <p>Reading swimmer records…</p>
      ) : report.apex ? (
        <ApexLearningView apex={report.apex} />
      ) : (
        <>
          <nav aria-label="Report sections">
            {[
              "Decisions",
              "Signals",
              "Lifetime",
              "Inheritance",
              "Population",
            ].map((t) => (
              <button
                key={t}
                disabled={!life && t !== "Population"}
                aria-pressed={(life ? tab : "Population") === t}
                onClick={() => setTab(t)}
              >
                {t}
              </button>
            ))}
          </nav>
          {tab === "Population" || !life || !last ? (
            <Population population={report.population} />
          ) : (
            <>
              <div className="lr-facts">
                <strong style={{ color: kindColor(life.kind).ui }}>
                  #{life.id} · {life.kind}
                </strong>
                <span>
                  {life.end === "alive"
                    ? "Age " + last.age
                    : `Died at step ${life.tick} · ${life.end === "age" ? "age limit" : "energy depleted"}`}
                </span>
                <span>
                  {last.meals} meals · {last.poison} toxic
                </span>
                <span>{life.offspring} offspring</span>
                {last.drift !== null && (
                  <span title="Root mean square difference from birth across policy weights and biases">
                    Weight change <b>{last.drift.toFixed(5)}</b> RMS
                  </span>
                )}
              </div>
              {tab === "Signals" ? (
                <Signals key={life.id} report={report} life={life} />
              ) : tab === "Lifetime" ? (
                <Lifetime key={life.id} life={life} />
              ) : (
                <>
                  {tab === "Inheritance" && (
                    <Family report={report} life={life} />
                  )}
                  {(tab === "Decisions" || life.parent) && (
                    <Responses
                      life={life}
                      inherit={tab === "Inheritance"}
                      action={action}
                      choose={choose}
                    />
                  )}
                </>
              )}
            </>
          )}
        </>
      )}
    </>
  );
}
