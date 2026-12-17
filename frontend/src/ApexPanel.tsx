import { useState } from "react";
import { send, type ApexConfig, type ApexRewardConfig, type ApexTelemetry, type Frame } from "./lab";

const REWARD_KNOBS: {
  key: keyof ApexRewardConfig;
  label: string;
  min: number;
  max: number;
  step: number;
  hint: string;
}[] = [
  {
    key: "energy",
    label: "Energy gain",
    min: 0,
    max: 5,
    step: 0.1,
    hint: "Normalized net meal minus upkeep (ΔE / 10).",
  },
  {
    key: "death_penalty",
    label: "Starvation penalty",
    min: 0,
    max: 25,
    step: 0.5,
    hint: "Terminal penalty on starvation episode end.",
  },
  {
    key: "survival_bonus",
    label: "Survival bonus",
    min: 0,
    max: 1,
    step: 0.02,
    hint: "Per-step alive reward. Zero disables completely.",
  },
  {
    key: "forage_shaping",
    label: "Forage PBRS",
    min: 0,
    max: 2,
    step: 0.05,
    hint: "Policy-invariant γΦ(s') − Φ(s) toward edible food.",
  },
  {
    key: "novelty_bonus",
    label: "Curiosity (RND)",
    min: 0,
    max: 2,
    step: 0.05,
    hint: "Live RND prediction-error bonus. Skipped when 0.",
  },
  {
    key: "collision_penalty",
    label: "Collision penalty",
    min: 0,
    max: 2,
    step: 0.05,
    hint: "Penalty when bouncing off rocks or walls.",
  },
  {
    key: "effort_penalty",
    label: "Effort penalty",
    min: 0,
    max: 1,
    step: 0.02,
    hint: "Penalty on squared turn and thrust.",
  },
];

const ARCH_PRESETS: { label: string; hidden: number[] }[] = [
  { label: "64×64", hidden: [64, 64] },
  { label: "128×128", hidden: [128, 128] },
  { label: "256×256", hidden: [256, 256] },
  { label: "256×128×64", hidden: [256, 128, 64] },
];

export function ApexKnobs({ frame }: { frame: Frame }) {
  const cfg: ApexConfig = frame.settings.apex;
  const rw = cfg.rewards;
  const [archOpen, setArchOpen] = useState(false);
  const [draftHidden, setDraftHidden] = useState<number[]>(cfg.hidden);
  const [draftStack, setDraftStack] = useState<number>(cfg.frame_stack);
  const [draftBuffer, setDraftBuffer] = useState<number>(cfg.buffer_size);

  function setReward(key: keyof ApexRewardConfig, value: number) {
    send("config", { changes: { apex: { rewards: { [key]: value } } } });
  }

  function setRL(patch: Partial<ApexConfig>) {
    send("config", { changes: { apex: patch } });
  }

  return (
    <div className="apex-knobs">
      <h3>Reward knobs (live)</h3>
      {REWARD_KNOBS.map((k) => {
        const val = rw[k.key];
        const off = val === 0;
        return (
          <label className={`slider apex-knob ${off ? "is-off" : ""}`} key={k.key} title={k.hint}>
            <span className="row">
              <span>{k.label}</span>
              <span className="spacer" />
              <output className={off ? "knob-off" : "knob-on"}>
                {off ? "OFF" : val.toFixed(k.step < 0.1 ? 2 : 1)}
              </output>
            </span>
            <input
              type="range"
              min={k.min}
              max={k.max}
              step={k.step}
              value={val}
              onChange={(e) => setReward(k.key, Number(e.target.value))}
            />
          </label>
        );
      })}

      <h3>SAC training (live)</h3>
      <label className="slider apex-knob">
        <span className="row">
          <span>Learning rate</span>
          <span className="spacer" />
          <output>{cfg.lr.toExponential(1)}</output>
        </span>
        <input
          type="range"
          min={0.00005}
          max={0.002}
          step={0.00005}
          value={cfg.lr}
          onChange={(e) => setRL({ lr: Number(e.target.value) })}
        />
      </label>

      <label className="slider apex-knob">
        <span className="row">
          <span>Discount γ</span>
          <span className="spacer" />
          <output>{cfg.gamma.toFixed(3)}</output>
        </span>
        <input
          type="range"
          min={0.85}
          max={0.999}
          step={0.002}
          value={cfg.gamma}
          onChange={(e) => setRL({ gamma: Number(e.target.value) })}
        />
      </label>

      <label className="slider apex-knob">
        <span className="row">
          <span>Train every</span>
          <span className="spacer" />
          <output>{cfg.train_every} {cfg.train_every === 1 ? "step" : "steps"}</output>
        </span>
        <input
          type="range"
          min={1}
          max={16}
          step={1}
          value={cfg.train_every}
          onChange={(e) => setRL({ train_every: Number(e.target.value) })}
        />
      </label>

      <label className="slider apex-knob">
        <span className="row">
          <span>Updates / train</span>
          <span className="spacer" />
          <output className={cfg.updates_per_step === 0 ? "knob-off" : ""}>
            {cfg.updates_per_step === 0 ? "PAUSED" : cfg.updates_per_step}
          </output>
        </span>
        <input
          type="range"
          min={0}
          max={6}
          step={1}
          value={cfg.updates_per_step}
          onChange={(e) => setRL({ updates_per_step: Number(e.target.value) })}
        />
      </label>

      <label className="slider apex-knob">
        <span className="row">
          <span>Batch size</span>
          <span className="spacer" />
          <output>{cfg.batch_size}</output>
        </span>
        <input
          type="range"
          min={16}
          max={256}
          step={16}
          value={cfg.batch_size}
          onChange={(e) => setRL({ batch_size: Number(e.target.value) })}
        />
      </label>

      <label className="row apex-toggle">
        <input
          type="checkbox"
          checked={cfg.auto_alpha}
          onChange={(e) => setRL({ auto_alpha: e.target.checked })}
        />
        <span>Auto entropy α</span>
        <span className="spacer" />
        <output>{(frame.apex?.alpha ?? cfg.alpha).toFixed(3)}</output>
      </label>

      {!cfg.auto_alpha && (
        <label className="slider apex-knob">
          <span className="row">
            <span>Manual α</span>
            <span className="spacer" />
            <output>{cfg.alpha.toFixed(2)}</output>
          </span>
          <input
            type="range"
            min={0}
            max={1}
            step={0.02}
            value={cfg.alpha}
            onChange={(e) => setRL({ alpha: Number(e.target.value) })}
          />
        </label>
      )}

      <button
        type="button"
        className="start-counts apex-arch-toggle"
        onClick={() => {
          setDraftHidden(cfg.hidden);
          setDraftStack(cfg.frame_stack);
          setDraftBuffer(cfg.buffer_size);
          setArchOpen(!archOpen);
        }}
      >
        SAC Architecture
        <b>[{cfg.hidden.join("×")}] · {cfg.frame_stack}f</b>
      </button>

      {archOpen && (
        <div className="apex-arch-box">
          <div className="apex-arch-chips">
            {ARCH_PRESETS.map((p) => {
              const active = JSON.stringify(p.hidden) === JSON.stringify(draftHidden);
              return (
                <button
                  type="button"
                  key={p.label}
                  aria-pressed={active}
                  onClick={() => setDraftHidden(p.hidden)}
                >
                  {p.label}
                </button>
              );
            })}
          </div>
          <label className="row">
            <span>Frame stack</span>
            <span className="spacer" />
            <input
              type="number"
              min={1}
              max={8}
              value={draftStack}
              onChange={(e) => setDraftStack(Math.max(1, Math.min(8, Number(e.target.value) || 1)))}
            />
          </label>
          <label className="row">
            <span>Buffer size</span>
            <span className="spacer" />
            <input
              type="number"
              min={1000}
              max={200000}
              step={5000}
              value={draftBuffer}
              onChange={(e) =>
                setDraftBuffer(Math.max(1000, Math.min(200000, Number(e.target.value) || 1000)))
              }
            />
          </label>
          <button
            type="button"
            className="primary"
            onClick={() => {
              send("reset", {
                changes: {
                  apex: {
                    hidden: draftHidden,
                    frame_stack: draftStack,
                    buffer_size: draftBuffer,
                  },
                },
              });
              setArchOpen(false);
            }}
          >
            Apply &amp; reset arena
          </button>
        </div>
      )}
    </div>
  );
}

export function ApexTelemetryPanel({
  apex,
  params,
}: {
  apex: ApexTelemetry;
  params: number;
}) {
  const fillPct = Math.min(100, (apex.buffer_size / Math.max(1, apex.buffer_capacity)) * 100);
  const eps = apex.episodes;
  const maxSteps = Math.max(100, ...eps.map((e) => e.steps), apex.episode_steps);
  const points = eps.map((e, i) => {
    const x = eps.length <= 1 ? 260 : (i / (eps.length - 1)) * 260;
    const y = 54 - (e.steps / maxSteps) * 48;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const activeRewardParts = Object.entries(apex.reward_breakdown);

  return (
    <div className="apex-telemetry">
      <div className="apex-grid">
        <div>
          <span>Episode</span>
          <b>#{apex.episode}</b>
        </div>
        <div>
          <span>Alive</span>
          <b>{apex.episode_steps}</b>
        </div>
        <div>
          <span>Best</span>
          <b>{apex.best_steps}</b>
        </div>
        <div>
          <span>Avg (10)</span>
          <b>{apex.recent_mean_steps || "—"}</b>
        </div>
      </div>

      <div className="apex-buffer">
        <div className="row">
          <span>Replay buffer</span>
          <span className={`device-badge ${apex.device === "cuda" ? "is-gpu" : ""}`}>
            {apex.device.toUpperCase()}
          </span>
          <span className="spacer" />
          <b>
            {apex.buffer_size.toLocaleString()} / {apex.buffer_capacity.toLocaleString()}
          </b>
        </div>
        <div className="apex-bar">
          <i style={{ width: `${fillPct}%` }} />
        </div>
      </div>

      <div className="apex-stats">
        <span>
          Updates <b>{apex.updates.toLocaleString()}</b>
        </span>
        <span>
          Q-value <b>{apex.q_value !== null ? apex.q_value.toFixed(2) : "—"}</b>
        </span>
        <span>
          α <b>{apex.alpha.toFixed(3)}</b>
        </span>
        <span>
          L_Q <b>{apex.critic_loss !== null ? apex.critic_loss.toFixed(3) : "warmup"}</b>
        </span>
        <span>
          L_π <b>{apex.actor_loss !== null ? apex.actor_loss.toFixed(3) : "warmup"}</b>
        </span>
        <span>
          Params <b>{params.toLocaleString()}</b>
        </span>
      </div>

      {activeRewardParts.length > 0 && (
        <div className="apex-breakdown">
          <span>Last reward terms</span>
          <div className="apex-pills">
            {activeRewardParts.map(([k, v]) => (
              <span key={k} className={v >= 0 ? "pos" : "neg"}>
                {k.replace("_", " ")} {v >= 0 ? "+" : ""}
                {v.toFixed(3)}
              </span>
            ))}
          </div>
        </div>
      )}

      <div className="apex-curve">
        <div className="row">
          <span>Episode survival steps</span>
          <span className="spacer" />
          <small>
            {eps.length > 0
              ? `${eps.length} completed · max ${maxSteps}`
              : "Completes on first starvation"}
          </small>
        </div>
        <svg viewBox="0 0 264 58" className="apex-spark" aria-label="Episode survival steps">
          <line x1="0" y1="54" x2="264" y2="54" stroke="currentColor" strokeOpacity="0.16" />
          {eps.length >= 2 && (
            <polyline
              fill="none"
              stroke="#10b981"
              strokeWidth="1.8"
              points={points.join(" ")}
            />
          )}
          {eps.length === 1 && (
            <circle cx="132" cy={54 - (eps[0].steps / maxSteps) * 48} r="3" fill="#10b981" />
          )}
        </svg>
      </div>
    </div>
  );
}
