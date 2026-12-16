import { useState } from "react";
import { send, update, useLab } from "./lab";
import type { Report } from "./Learning";
import "./signals.css";

type Policy = { actions: number[][]; replies: number[] };
export type Voice = {
  sent: number;
  heard: number;
  counts: number[];
  received: number[];
  birth: Policy;
  current: Policy;
};
export type Trial = {
  tick: number;
  steps: number;
  outcomes: {
    mode: string;
    alive: number;
    changed: number;
    energy: number;
    meals: number;
    poison_meals: number;
    births: number;
    deliveries: number;
  }[];
};
export const sign = (n: number) => ["Silence", "○", "△", "□"][n] ?? "S" + n;
function Bar({ n, max }: { n: number; max: number }) {
  return (
    <div className="sg-meter">
      <i style={{ width: (100 * n) / Math.max(1, max) + "%" }} />
      <b>{n.toFixed(Number.isInteger(n) ? 0 : 1)}</b>
    </div>
  );
}
function TrialView() {
  const trial = useLab((s) => s.trial);
  return (
    <>
      <p>
        Run three copies of this pond for 100 steps. Muting removes all signs.
        Shuffling redistributes signs among listeners each step, preserving
        silence. Your pond stays paused.
      </p>
      {trial === "pending" ? (
        <p role="status">Running three copies…</p>
      ) : trial ? (
        <>
          <div className="sg-scroll">
            <table>
              <thead>
                <tr>
                  <th>Delivery</th>
                  <th>Total energy</th>
                  <th>Heard</th>
                  <th>Changed</th>
                  <th>Meals</th>
                  <th>Toxic</th>
                  <th>Births</th>
                  <th>Alive</th>
                </tr>
              </thead>
              <tbody>
                {trial.outcomes.map((r) => (
                  <tr key={r.mode}>
                    <th>{r.mode}</th>
                    <td>
                      <Bar
                        n={r.energy}
                        max={Math.max(...trial.outcomes.map((s) => s.energy))}
                      />
                    </td>
                    <td>{r.deliveries}</td>
                    <td>{r.changed}</td>
                    <td>{r.meals}</td>
                    <td>{r.poison_meals}</td>
                    <td>{r.births}</td>
                    <td>{r.alive}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <small>
            Changed counts altered deliveries within each copy.{" "}
            {trial.outcomes[2].changed === 0
              ? "Shuffling changed nothing in this trial. Try a larger group."
              : "One short trial cannot establish a fitness advantage. Compare multiple seeds."}
          </small>
        </>
      ) : (
        <button
          className="primary"
          onClick={() => {
            update({ trial: "pending", error: "" });
            send("compare_signals", { steps: 100 });
          }}
        >
          Compare delivery
        </button>
      )}
    </>
  );
}
type Life = NonNullable<Report["creature"]>;
export function Signals({ report, life }: { report: Report; life: Life }) {
  const [view, show] = useState("Usage");
  const [motor, pick] = useState(0);
  const v = life.signals;
  if (!v)
    return (
      <p>
        {report.signs
          ? "This custom brain has no sign head."
          : "Select the Signals preset under Presets & conditions to start a communicating population."}
      </p>
    );
  const last = life.samples.at(-1)!;
  const parent = life.parent?.signals;
  const actions = ["Turn", "Thrust", "Eat"];
  return (
    <div className="sg">
      <div className="lr-choices">
        <div className="speeds">
          {["Usage", "Response", "Family", "Experiment"].map((t) => (
            <button key={t} aria-pressed={view === t} onClick={() => show(t)}>
              {t}
            </button>
          ))}
        </div>
        <small>
          {report.signs} signs · Free · {report.deliveries.toLocaleString()}{" "}
          deliveries in pond
        </small>
      </div>
      {view === "Usage" ? (
        <>
          <div className="sg-scroll">
            <table>
              <thead>
                <tr>
                  <th>Sign</th>
                  <th>Sent</th>
                  <th>Heard</th>
                </tr>
              </thead>
              <tbody>
                {v.counts.map((n, i) => (
                  <tr key={i}>
                    <th>{sign(i)}</th>
                    <td>
                      <Bar n={n} max={last.age} />
                    </td>
                    <td>
                      <Bar n={v.received[i]} max={last.age} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <small>
            Counts over {last.age} steps. Silence includes having no neighbour
            within 125 units. Each swimmer hears the closest neighbour’s
            previous choice.
          </small>
          {life.samples.length > 1 && (
            <>
              <h3>Signs over time</h3>
              <div className="sg-history">
                {life.samples.slice(1).map((s, i) => {
                  const a = life.samples[i],
                    sent = s.sent - a.sent,
                    heard = s.heard - a.heard;
                  return (
                    <div
                      key={i}
                      title={
                        "Age " +
                        a.age +
                        "–" +
                        s.age +
                        " · " +
                        sent +
                        " sent · " +
                        heard +
                        " heard"
                      }
                    >
                      <i
                        style={{ height: (100 * sent) / (s.age - a.age) + "%" }}
                      />
                      <i
                        style={{
                          height: (100 * heard) / (s.age - a.age) + "%",
                        }}
                      />
                    </div>
                  );
                })}
              </div>
              <div className="lr-scale">
                <small>Age {life.samples[0].age}</small>
                <small>
                  Share of steps · <b style={{ color: "#196e89" }}>Sent</b> /{" "}
                  <b style={{ color: "#845092" }}>Heard</b>
                </small>
                <small>{last.age}</small>
              </div>
            </>
          )}
        </>
      ) : view === "Experiment" ? (
        <TrialView />
      ) : view === "Family" ? (
        parent ? (
          <>
            <p>
              Preferred reply for each incoming sign, before exploration. Only
              the parent’s starting weights are inherited, with mutation.
            </p>
            <div className="sg-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Heard</th>
                    <th>Parent at birth</th>
                    <th>Parent at split</th>
                    <th>Child at birth</th>
                    <th>Child latest</th>
                  </tr>
                </thead>
                <tbody>
                  {v.counts.map((_, i) => (
                    <tr key={i}>
                      <th>{sign(i)}</th>
                      {[parent.birth, parent.current, v.birth, v.current].map(
                        (p, j) => (
                          <td key={j}>{sign(p.replies[i])}</td>
                        ),
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <small>
              Shared preferences alone cannot distinguish inherited behaviour
              from learned conventions.
            </small>
          </>
        ) : (
          <p>
            Select a second-generation swimmer to compare replies with its
            parent.
          </p>
        )
      ) : (
        <>
          <div className="lr-choices">
            <div className="speeds">
              {actions.map((a, i) => (
                <button
                  key={a}
                  aria-pressed={motor === i}
                  onClick={() => pick(i)}
                >
                  {a}
                </button>
              ))}
            </div>
            <small>−1 left edge · 0 centre · +1 right edge</small>
          </div>
          <div className="sg-scroll">
            <table>
              <thead>
                <tr>
                  <th>Heard</th>
                  <th>{actions[motor]} response</th>
                  <th>At birth</th>
                  <th>Latest</th>
                  <th>Reply</th>
                </tr>
              </thead>
              <tbody>
                {v.counts.map((_, i) => {
                  const a = v.birth.actions[i][motor],
                    b = v.current.actions[i][motor];
                  return (
                    <tr key={i}>
                      <th>{sign(i)}</th>
                      <td>
                        <div className="sg-axis">
                          <i style={{ left: 50 + 50 * a + "%" }} />
                          <i style={{ left: 50 + 50 * b + "%" }} />
                        </div>
                      </td>
                      <td>{a.toFixed(3)}</td>
                      <td>{b.toFixed(3)}</td>
                      <td>{sign(v.current.replies[i])}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <small>
            Hollow dots show birth responses. Filled dots show the latest.
            Compare each row to silence. Energy 110, speed 1.5, all other senses
            zero, no mutes or noise. A difference can already exist at birth.
          </small>
        </>
      )}
    </div>
  );
}
