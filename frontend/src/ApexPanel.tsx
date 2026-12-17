import { useState, type CSSProperties } from "react";
import {
  send,
  type Abundance,
  type ApexArch,
  type ApexConfig,
  type ApexRewardConfig,
  type ApexTelemetry,
  type Frame,
} from "./lab";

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
    hint: "Normalized actual energy gained minus upkeep (ΔE / 10).",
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

const BACKBONES: { value: ApexArch; label: string }[] = [
  { value: "transformer", label: "Transformer" },
  { value: "resnet", label: "ResNet" },
  { value: "mlp", label: "MLP" },
];

const D_MODELS = [128, 192, 256, 384, 512];
const HEAD_OPTIONS = [2, 4, 8];

const MODALITY_COLORS: Record<string, string> = {
  Predators: "#d94862",
  Poison: "#e06d88",
  Rocks: "#6b7f96",
  Algae: "#2e8b57",
  Spores: "#c4841d",
  Pouch: "#246b94",
  Body: "#6243c2",
  Memory: "#0d7c58",
  Signs: "#4a77b5",
};

const ABUNDANCES: { value: Abundance; label: string }[] = [
  { value: "lean", label: "Lean" },
  { value: "balanced", label: "Balanced" },
  { value: "bountiful", label: "Bountiful" },
];

function pctStyle(val: number, min: number, max: number): CSSProperties {
  const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
  return { "--percent": `${Math.max(0, Math.min(100, pct))}%` } as CSSProperties;
}

export function AbundanceSlider({ frame }: { frame: Frame }) {
  const idx = Math.max(
    0,
    ABUNDANCES.findIndex((a) => a.value === frame.settings.abundance),
  );
  const current = ABUNDANCES[idx];
  return (
    <label
      className="slider abundance-slider"
      title="Mild 3-level food abundance modifier: Lean (0.8× cap, 0.75× regen), Balanced (1.0×), Bountiful (1.2× cap, 1.25× regen)."
    >
      <span>Season supply</span>
      <output className={`abundance-${current.value}`}>{current.label}</output>
      <input
        type="range"
        min={0}
        max={2}
        step={1}
        value={idx}
        style={pctStyle(idx, 0, 2)}
        onChange={(e) =>
          send("config", {
            changes: { abundance: ABUNDANCES[Number(e.target.value)].value },
          })
        }
      />
      <div className="abundance-ticks">
        <span>Lean</span>
        <span>Balanced</span>
        <span>Bountiful</span>
      </div>
    </label>
  );
}

export function ApexKnobs({ frame }: { frame: Frame }) {
  const cfg: ApexConfig = frame.settings.apex;
  const rw = cfg.rewards;
  const [archOpen, setArchOpen] = useState(false);
  const [draftArch, setDraftArch] = useState<ApexArch>(cfg.arch);
  const [draftDModel, setDraftDModel] = useState<number>(cfg.d_model);
  const [draftHeads, setDraftHeads] = useState<number>(cfg.n_heads);
  const [draftLayers, setDraftLayers] = useState<number>(cfg.n_layers);
  const [draftHidden, setDraftHidden] = useState<number[]>(cfg.hidden);
  const [draftStack, setDraftStack] = useState<number>(cfg.frame_stack);
  const [draftBuffer, setDraftBuffer] = useState<number>(cfg.buffer_size);
  const [draftPredators, setDraftPredators] = useState<number>(
    frame.settings.predators,
  );
  const [draftStorage, setDraftStorage] = useState<number>(
    frame.settings.storage_cap,
  );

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
          <label
            className={`slider apex-knob ${off ? "is-off" : ""}`}
            key={k.key}
            title={k.hint}
          >
            <span>{k.label}</span>
            <output className={off ? "knob-off" : "knob-on"}>
              {off ? "OFF" : val.toFixed(k.step < 0.1 ? 2 : 1)}
            </output>
            <input
              type="range"
              min={k.min}
              max={k.max}
              step={k.step}
              value={val}
              style={pctStyle(val, k.min, k.max)}
              onChange={(e) => setReward(k.key, Number(e.target.value))}
            />
          </label>
        );
      })}

      <h3>SAC training (live)</h3>
      <label className="slider apex-knob">
        <span>Learning rate</span>
        <output>{cfg.lr.toExponential(1)}</output>
        <input
          type="range"
          min={0.00005}
          max={0.002}
          step={0.00005}
          value={cfg.lr}
          style={pctStyle(cfg.lr, 0.00005, 0.002)}
          onChange={(e) => setRL({ lr: Number(e.target.value) })}
        />
      </label>

      <label className="slider apex-knob">
        <span>Discount γ</span>
        <output>{cfg.gamma.toFixed(3)}</output>
        <input
          type="range"
          min={0.85}
          max={0.999}
          step={0.002}
          value={cfg.gamma}
          style={pctStyle(cfg.gamma, 0.85, 0.999)}
          onChange={(e) => setRL({ gamma: Number(e.target.value) })}
        />
      </label>

      <label className="slider apex-knob">
        <span>Train every</span>
        <output>
          {cfg.train_every} {cfg.train_every === 1 ? "step" : "steps"}
        </output>
        <input
          type="range"
          min={1}
          max={16}
          step={1}
          value={cfg.train_every}
          style={pctStyle(cfg.train_every, 1, 16)}
          onChange={(e) => setRL({ train_every: Number(e.target.value) })}
        />
      </label>

      <label className="slider apex-knob">
        <span>Updates / train</span>
        <output className={cfg.updates_per_step === 0 ? "knob-off" : ""}>
          {cfg.updates_per_step === 0 ? "PAUSED" : cfg.updates_per_step}
        </output>
        <input
          type="range"
          min={0}
          max={6}
          step={1}
          value={cfg.updates_per_step}
          style={pctStyle(cfg.updates_per_step, 0, 6)}
          onChange={(e) => setRL({ updates_per_step: Number(e.target.value) })}
        />
      </label>

      <label className="slider apex-knob">
        <span>Batch size</span>
        <output>{cfg.batch_size}</output>
        <input
          type="range"
          min={16}
          max={256}
          step={16}
          value={cfg.batch_size}
          style={pctStyle(cfg.batch_size, 16, 256)}
          onChange={(e) => setRL({ batch_size: Number(e.target.value) })}
        />
      </label>

      <label
        className="slider apex-knob"
        title="Polyak averaging rate updating slow target Q-critics each gradient step."
      >
        <span>Target smoothing τ</span>
        <output>{cfg.tau.toFixed(3)}</output>
        <input
          type="range"
          min={0.001}
          max={0.05}
          step={0.001}
          value={cfg.tau}
          style={pctStyle(cfg.tau, 0.001, 0.05)}
          onChange={(e) => setRL({ tau: Number(e.target.value) })}
        />
      </label>

      <label
        className="slider apex-knob"
        title="Initial experience steps collected before the first gradient update runs."
      >
        <span>Warmup steps</span>
        <output>{cfg.learning_starts}</output>
        <input
          type="range"
          min={32}
          max={2048}
          step={32}
          value={cfg.learning_starts}
          style={pctStyle(cfg.learning_starts, 32, 2048)}
          onChange={(e) => setRL({ learning_starts: Number(e.target.value) })}
        />
      </label>

      <label
        className={`slider apex-knob ${cfg.respawn_mutation === 0 ? "is-off" : ""}`}
        title="Gentle Gaussian perturbation on actor weights at each generation respawn (critics & replay buffer stay intact)."
      >
        <span>Respawn mutation</span>
        <output className={cfg.respawn_mutation === 0 ? "knob-off" : "knob-on"}>
          {cfg.respawn_mutation === 0 ? "OFF" : cfg.respawn_mutation.toFixed(3)}
        </output>
        <input
          type="range"
          min={0}
          max={0.05}
          step={0.001}
          value={cfg.respawn_mutation}
          style={pctStyle(cfg.respawn_mutation, 0, 0.05)}
          onChange={(e) => setRL({ respawn_mutation: Number(e.target.value) })}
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
          <span>Manual α</span>
          <output>{cfg.alpha.toFixed(2)}</output>
          <input
            type="range"
            min={0}
            max={1}
            step={0.02}
            value={cfg.alpha}
            style={pctStyle(cfg.alpha, 0, 1)}
            onChange={(e) => setRL({ alpha: Number(e.target.value) })}
          />
        </label>
      )}

      <button
        type="button"
        className="start-counts apex-arch-toggle"
        onClick={() => {
          setDraftArch(cfg.arch);
          setDraftDModel(cfg.d_model);
          setDraftHeads(cfg.n_heads);
          setDraftLayers(cfg.n_layers);
          setDraftHidden(cfg.hidden);
          setDraftStack(cfg.frame_stack);
          setDraftBuffer(cfg.buffer_size);
          setDraftPredators(frame.settings.predators);
          setDraftStorage(frame.settings.storage_cap);
          setArchOpen(!archOpen);
        }}
      >
        Arena &amp; Backbone
        <b>
          {cfg.arch === "transformer"
            ? `Attn ${cfg.n_layers}L×${cfg.d_model}`
            : cfg.arch === "resnet"
              ? `Res ${cfg.n_layers}B×${cfg.d_model}`
              : cfg.arch === "mlp"
                ? `MLP ${cfg.hidden.join("×")}`
                : `${cfg.arch} ${cfg.n_layers}L×${cfg.d_model}`}
        </b>
      </button>

      {archOpen && (
        <div className="apex-arch-box">
          <div className="apex-arch-chips">
            {[
              ...BACKBONES,
              ...(frame.registered_apex_encoders ?? []).map((name) => ({
                value: name,
                label: name,
              })),
            ].map((b) => (
              <button
                type="button"
                key={b.value}
                aria-pressed={draftArch === b.value}
                onClick={() => setDraftArch(b.value)}
              >
                {b.label}
              </button>
            ))}
          </div>

          {draftArch === "mlp" ? (
            <div className="apex-arch-chips">
              {[
                { label: "64×64", hidden: [64, 64] },
                { label: "128×128", hidden: [128, 128] },
                { label: "256×256", hidden: [256, 256] },
              ].map((p) => {
                const active =
                  JSON.stringify(p.hidden) === JSON.stringify(draftHidden);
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
          ) : (
            <>
              <label className="row">
                <span>Width (d_model)</span>
                <span className="spacer" />
                <select
                  value={draftDModel}
                  onChange={(e) => setDraftDModel(Number(e.target.value))}
                >
                  {D_MODELS.map((d) => (
                    <option key={d} value={d}>
                      {d}
                    </option>
                  ))}
                </select>
              </label>
              <label className="row">
                <span>{draftArch === "resnet" ? "Res blocks" : "Layers"}</span>
                <span className="spacer" />
                <input
                  type="number"
                  min={1}
                  max={6}
                  value={draftLayers}
                  onChange={(e) =>
                    setDraftLayers(
                      Math.max(1, Math.min(6, Number(e.target.value) || 1)),
                    )
                  }
                />
              </label>
              {draftArch !== "resnet" && (
                <label className="row">
                  <span>Heads</span>
                  <span className="spacer" />
                  <select
                    value={draftHeads}
                    onChange={(e) => setDraftHeads(Number(e.target.value))}
                  >
                    {HEAD_OPTIONS.filter((h) => draftDModel % h === 0).map(
                      (h) => (
                        <option key={h} value={h}>
                          {h} heads
                        </option>
                      ),
                    )}
                  </select>
                </label>
              )}
            </>
          )}
          <label className="row">
            <span>Predators</span>
            <span className="spacer" />
            <input
              type="number"
              min={0}
              max={6}
              value={draftPredators}
              onChange={(e) =>
                setDraftPredators(
                  Math.max(0, Math.min(6, Number(e.target.value) || 0)),
                )
              }
            />
          </label>
          <label className="row">
            <span>Storage pouch</span>
            <span className="spacer" />
            <input
              type="number"
              min={0}
              max={8}
              value={draftStorage}
              onChange={(e) =>
                setDraftStorage(
                  Math.max(0, Math.min(8, Number(e.target.value) || 0)),
                )
              }
            />
          </label>
          <label className="row">
            <span>Frame stack</span>
            <span className="spacer" />
            <input
              type="number"
              min={1}
              max={16}
              value={draftStack}
              onChange={(e) =>
                setDraftStack(
                  Math.max(1, Math.min(16, Number(e.target.value) || 1)),
                )
              }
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
                setDraftBuffer(
                  Math.max(1000, Math.min(200000, Number(e.target.value) || 1000)),
                )
              }
            />
          </label>
          <button
            type="button"
            className="primary"
            onClick={() => {
              const safeHeads = draftDModel % draftHeads === 0 ? draftHeads : 4;
              send("reset", {
                changes: {
                  predators: draftPredators,
                  storage_cap: draftStorage,
                  apex: {
                    arch: draftArch,
                    d_model: draftDModel,
                    n_heads: safeHeads,
                    n_layers: draftLayers,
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
  const fillPct = Math.min(
    100,
    (apex.buffer_size / Math.max(1, apex.buffer_capacity)) * 100,
  );
  const eps = apex.episodes;
  const maxSteps = Math.max(
    100,
    ...eps.map((e) => e.steps),
    apex.episode_steps,
  );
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
          <span>Gen</span>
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
          <span
            className={`device-badge ${apex.device === "cuda" ? "is-gpu" : ""}`}
          >
            {apex.device.toUpperCase()}
          </span>
          <span className="device-badge">{apex.arch.toUpperCase()}</span>
          <span className="spacer" />
          <b>
            {apex.buffer_size.toLocaleString()} /{" "}
            {apex.buffer_capacity.toLocaleString()}
          </b>
        </div>
        <div className="apex-bar">
          <i style={{ width: `${fillPct}%` }} />
        </div>
      </div>

      {apex.arch === "transformer" && Object.keys(apex.attention || {}).length > 0 && (
        <div className="apex-attn">
          <div className="row">
            <span>Attention focus</span>
            <span className="spacer" />
            <small>
              {apex.n_layers}L × {apex.d_model}d × {apex.n_heads}H
            </small>
          </div>
          <div className="apex-attn-rows">
            {Object.entries(apex.attention)
              .sort((a, b) => b[1] - a[1])
              .map(([name, weight]) => (
                <div key={name} className="apex-attn-row">
                  <span>{name}</span>
                  <div className="apex-attn-track">
                    <i
                      style={{
                        width: `${Math.min(100, weight * 100)}%`,
                        background: MODALITY_COLORS[name] ?? "#0d7c58",
                      }}
                    />
                  </div>
                  <b>{Math.round(weight * 100)}%</b>
                </div>
              ))}
          </div>
        </div>
      )}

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
          Stored / Ate{" "}
          <b>
            {apex.episode_stored} / {apex.episode_ate_stored}
          </b>
        </span>
        <span>
          Esc / Bites{" "}
          <b>
            {apex.episode_predator_escapes} / {apex.episode_predator_hits}
          </b>
        </span>
        <span>
          Collisions <b>{apex.episode_collisions}</b>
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
          <span>Lifespan across generations</span>
          <span className="spacer" />
          <small>
            {eps.length > 0
              ? `${eps.length} gens · ${params.toLocaleString()} params`
              : `${params.toLocaleString()} params`}
          </small>
        </div>
        <svg
          viewBox="0 0 264 58"
          className="apex-spark"
          aria-label="Generation lifespan steps"
        >
          <line
            x1="0"
            y1="54"
            x2="264"
            y2="54"
            stroke="currentColor"
            strokeOpacity="0.16"
          />
          {eps.length >= 2 && (
            <polyline
              fill="none"
              stroke="#10b981"
              strokeWidth="1.8"
              points={points.join(" ")}
            />
          )}
          {eps.length === 1 && (
            <circle
              cx="132"
              cy={54 - (eps[0].steps / maxSteps) * 48}
              r="3"
              fill="#10b981"
            />
          )}
        </svg>
      </div>
    </div>
  );
}
