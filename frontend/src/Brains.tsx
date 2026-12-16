import { useState } from "react";
import { ChevronDown, ChevronUp, Minus, Plus, X } from "lucide-react";
import brainGuides from "../../src/evolab/brains.json";
import {
  BUILTIN_KINDS,
  type Activation,
  type AdaptiveConfig,
  type BuiltinKind,
  type CustomConfig,
  type Frame,
  type InstinctConfig,
  type Plasticity,
  type PredictiveConfig,
} from "./lab";
import { Cell } from "./Inspector";
import { weightCounts } from "./Parameters";

const roleText: Record<BuiltinKind, string> = {
  predictive: "Online TD(λ) actor-critic · updates every step",
  adaptive: "Meal-triggered REINFORCE · updates on meals",
  instinct: "Fixed weights · evolves only via mutation",
};

export type BrainDraft = {
  instinct: InstinctConfig;
  adaptive: AdaptiveConfig;
  predictive: PredictiveConfig;
  custom: Record<string, CustomConfig>;
};

function LayerEditor({
  hidden,
  onChange,
}: {
  hidden: number[];
  onChange: (next: number[]) => void;
}) {
  const clampWidth = (n: number) => Math.max(1, Math.min(64, Math.round(n)));
  const stepWidth = (idx: number, delta: number) => {
    const next = [...hidden];
    next[idx] = clampWidth(next[idx] + delta);
    onChange(next);
  };
  return (
    <div className="layer-editor">
      <div className="design-label" title={brainGuides.hidden.effect}>
        Hidden layers <small>(0–3 layers, 1–64 units)</small>
      </div>
      <div className="layer-chips">
        {hidden.length === 0 ? (
          <span className="linear-badge">Linear (sensors → 3 outputs)</span>
        ) : (
          hidden.map((width, idx) => (
            <div className="layer-chip" key={idx}>
              <span className="chip-tag">L{idx + 1}</span>
              <button
                type="button"
                title="Decrease units"
                disabled={width <= 1}
                onClick={() => stepWidth(idx, width > 16 ? -4 : -1)}
              >
                <Minus />
              </button>
              <input
                type="number"
                aria-label={`Hidden layer ${idx + 1} units`}
                min={1}
                max={64}
                value={width}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v) && v >= 1 && v <= 64) {
                    const next = [...hidden];
                    next[idx] = Math.round(v);
                    onChange(next);
                  }
                }}
              />
              <button
                type="button"
                title="Increase units"
                disabled={width >= 64}
                onClick={() => stepWidth(idx, width >= 16 ? 4 : 1)}
              >
                <Plus />
              </button>
              <button
                type="button"
                className="chip-remove"
                title={`Remove layer ${idx + 1}`}
                onClick={() => onChange(hidden.filter((_, i) => i !== idx))}
              >
                <X />
              </button>
            </div>
          ))
        )}
        {hidden.length < 3 && (
          <button
            type="button"
            className="add-layer"
            onClick={() => onChange([...hidden, hidden.at(-1) ?? 8])}
          >
            <Plus /> Layer
          </button>
        )}
      </div>
    </div>
  );
}

function Segmented<T extends string>({
  label,
  title,
  value,
  options,
  onChange,
}: {
  label: string;
  title: string;
  value: T;
  options: [T, string][];
  onChange: (v: T) => void;
}) {
  return (
    <div className="seg-field">
      <span className="design-label" title={title}>
        {label}
      </span>
      <div className="seg-group" role="group" aria-label={label}>
        {options.map(([opt, text]) => (
          <button
            type="button"
            key={opt}
            aria-pressed={value === opt}
            onClick={() => onChange(opt)}
          >
            {text}
          </button>
        ))}
      </div>
    </div>
  );
}

function ParamInput({
  label,
  title,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  title: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
}) {
  return (
    <label className="param-input" title={title}>
      <span>{label}</span>
      <input
        type="number"
        min={min}
        max={max}
        step={step}
        required
        value={value}
        onChange={(e) => {
          const v = Number(e.target.value);
          if (Number.isFinite(v)) onChange(v);
        }}
      />
    </label>
  );
}

export function BrainDesigner({
  frame,
  inputs,
  draft,
  onChange,
}: {
  frame: Frame;
  inputs: number;
  draft: BrainDraft;
  onChange: (next: BrainDraft) => void;
}) {
  const [expanded, setExpanded] = useState<BuiltinKind | null>("predictive");
  const total =
    draft.instinct.count +
    draft.adaptive.count +
    draft.predictive.count +
    Object.values(draft.custom).reduce((s, c) => s + c.count, 0);
  const overLimit = total > frame.capacity;
  const round = (n: number) => Number(n.toFixed(4));

  const updateKind = <K extends BuiltinKind>(
    kind: K,
    patch: Partial<BrainDraft[K]>,
  ) => {
    onChange({
      ...draft,
      [kind]: { ...draft[kind], ...patch },
    });
  };

  const setCounts = (p: number, a: number, i: number) => {
    const custom: Record<string, CustomConfig> = {};
    for (const [k, v] of Object.entries(draft.custom)) {
      custom[k] = { ...v, count: 0 };
    }
    onChange({
      ...draft,
      predictive: { ...draft.predictive, count: p },
      adaptive: { ...draft.adaptive, count: a },
      instinct: { ...draft.instinct, count: i },
      custom,
    });
  };

  const customNames = Array.from(
    new Set([...frame.registered_brains, ...Object.keys(draft.custom)]),
  );

  return (
    <div className="brain-designer">
      <div className="start-total">
        Starting population &amp; brains
        <output aria-live="polite" className={overLimit ? "over-limit" : ""}>
          {total} / {frame.capacity}
        </output>
      </div>

      <div className="presets">
        {(
          [
            ["6 + 6 + 6", 6, 6, 6],
            ["One predictive", 1, 0, 0],
            ["One adaptive", 0, 1, 0],
            ["One instinct", 0, 0, 1],
            ["Empty", 0, 0, 0],
          ] as const
        ).map(([label, p, a, i]) => (
          <button
            type="button"
            key={label}
            onClick={() => setCounts(p, a, i)}
          >
            {label}
          </button>
        ))}
      </div>

      {overLimit && (
        <p role="alert" className="over-limit">
          Reduce the total to {frame.capacity} or fewer swimmers.
        </p>
      )}

      <div className="species-cards">
        {BUILTIN_KINDS.map((kind) => {
          const cfg = draft[kind];
          const isOpen = expanded === kind;
          const plastic: "none" | Plasticity =
            kind === "instinct" ? "none" : (cfg as AdaptiveConfig).plastic;
          const stats = weightCounts(
            inputs,
            cfg.hidden,
            kind === "predictive",
            plastic,
          );
          const thinkCost = round(stats.hiddenUnits * frame.settings.thinking);
          const upkeepCost = round(
            (stats.plastic * frame.settings.learning) / 1000,
          );
          const archTag = cfg.hidden.length
            ? `[${cfg.hidden.join(", ")}] ${cfg.activation}`
            : "Linear";

          return (
            <div
              className={"species-card" + (isOpen ? " open" : "")}
              key={kind}
            >
              <div className="species-head">
                <Cell kind={kind} />
                <div className="species-meta">
                  <strong className={kind + " capitalize"}>{kind}</strong>
                  <small>{roleText[kind]}</small>
                </div>
                <button
                  type="button"
                  className="design-toggle"
                  aria-expanded={isOpen}
                  onClick={() => setExpanded(isOpen ? null : kind)}
                >
                  <span>{archTag}</span>
                  {isOpen ? <ChevronUp /> : <ChevronDown />}
                </button>
                <input
                  className="species-count"
                  aria-label={`${kind} starting count`}
                  type="number"
                  min={0}
                  max={frame.capacity}
                  required
                  value={cfg.count}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    if (Number.isFinite(v) && v >= 0)
                      updateKind(kind, { count: Math.round(v) });
                  }}
                />
              </div>

              {isOpen && (
                <div className="species-body">
                  <LayerEditor
                    hidden={cfg.hidden}
                    onChange={(hidden) => updateKind(kind, { hidden })}
                  />

                  <div className="design-row">
                    {cfg.hidden.length > 0 && (
                      <Segmented<Activation>
                        label="Activation"
                        title={brainGuides.activation.effect}
                        value={cfg.activation}
                        options={[
                          ["tanh", "tanh"],
                          ["relu", "ReLU"],
                        ]}
                        onChange={(activation) =>
                          updateKind(kind, { activation })
                        }
                      />
                    )}
                    {kind !== "instinct" && (
                      <Segmented<Plasticity>
                        label="Plastic layers"
                        title={brainGuides.plastic.effect}
                        value={(cfg as AdaptiveConfig).plastic}
                        options={[
                          ["output", "Output"],
                          ["all", "All layers"],
                        ]}
                        onChange={(p) =>
                          updateKind(kind, { plastic: p } as Partial<
                            BrainDraft[typeof kind]
                          >)
                        }
                      />
                    )}
                  </div>

                  {kind === "adaptive" && (
                    <div className="param-grid">
                      <ParamInput
                        label="Learning rate (α)"
                        title={brainGuides.rate.effect}
                        value={draft.adaptive.rate}
                        min={0}
                        max={0.1}
                        step={0.0005}
                        onChange={(rate) => updateKind("adaptive", { rate })}
                      />
                      <ParamInput
                        label="Trace decay (λ)"
                        title={brainGuides.trace_decay.effect}
                        value={draft.adaptive.trace_decay}
                        min={0}
                        max={0.999}
                        step={0.01}
                        onChange={(trace_decay) =>
                          updateKind("adaptive", { trace_decay })
                        }
                      />
                    </div>
                  )}

                  {kind === "predictive" && (
                    <div className="param-grid">
                      <ParamInput
                        label="Actor rate (α_π)"
                        title={brainGuides.actor_rate.effect}
                        value={draft.predictive.actor_rate}
                        min={0}
                        max={0.1}
                        step={0.0001}
                        onChange={(actor_rate) =>
                          updateKind("predictive", { actor_rate })
                        }
                      />
                      <ParamInput
                        label="Critic rate (α_V)"
                        title={brainGuides.critic_rate.effect}
                        value={draft.predictive.critic_rate}
                        min={0}
                        max={0.2}
                        step={0.0005}
                        onChange={(critic_rate) =>
                          updateKind("predictive", { critic_rate })
                        }
                      />
                      <ParamInput
                        label="Discount (γ)"
                        title={brainGuides.discount.effect}
                        value={draft.predictive.discount}
                        min={0}
                        max={0.999}
                        step={0.01}
                        onChange={(discount) =>
                          updateKind("predictive", { discount })
                        }
                      />
                      <ParamInput
                        label="Trace decay (λ)"
                        title={brainGuides.trace_decay.effect}
                        value={draft.predictive.trace_decay}
                        min={0}
                        max={0.999}
                        step={0.01}
                        onChange={(trace_decay) =>
                          updateKind("predictive", { trace_decay })
                        }
                      />
                    </div>
                  )}

                  <div className="budget-line">
                    <b>{stats.total.toLocaleString()}</b> weights (
                    <b>{stats.plastic.toLocaleString()}</b> plastic) ·{" "}
                    {thinkCost} thinking
                    {stats.plastic > 0 ? ` + ${upkeepCost} upkeep` : ""} / step
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>

      {customNames.length > 0 && (
        <div className="custom-brains">
          <div className="design-label">Loaded Python plugins</div>
          {customNames.map((name) => {
            const current = draft.custom[name] ?? {
              count: 0,
              brain: name,
              params: {},
            };
            return (
              <div className="species-card" key={name}>
                <div className="species-head">
                  <Cell kind={name} />
                  <div className="species-meta">
                    <strong>{name}</strong>
                    <small>Custom Python brain ({current.brain || name})</small>
                  </div>
                  <input
                    className="species-count"
                    aria-label={`${name} starting count`}
                    type="number"
                    min={0}
                    max={frame.capacity}
                    value={current.count}
                    onChange={(e) => {
                      const count = Math.max(0, Math.round(Number(e.target.value)));
                      const nextCustom = { ...draft.custom };
                      if (count === 0) {
                        delete nextCustom[name];
                      } else {
                        nextCustom[name] = { ...current, count };
                      }
                      onChange({ ...draft, custom: nextCustom });
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
