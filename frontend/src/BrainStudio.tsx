import { useRef, useState } from "react";
import { Download, Minus, Plus, Upload, X } from "lucide-react";
import brainGuides from "../../src/evolab/brains.json";
import {
  BUILTIN_KINDS,
  MAX_LAYERS,
  MAX_UNITS,
  kindColor,
  send,
  type Activation,
  type AdaptiveConfig,
  type BuiltinKind,
  type CustomConfig,
  type Frame,
  type HybridConfig,
  type HybridLearner,
  type InstinctConfig,
  type Plasticity,
  type PredictiveConfig,
} from "./lab";
import { Cell } from "./Inspector";
import { hybridWeightCounts, inputCount, weightCounts } from "./Parameters";

export type BrainDraft = {
  instinct: InstinctConfig;
  adaptive: AdaptiveConfig;
  predictive: PredictiveConfig;
  hybrid: HybridConfig;
  custom: Record<string, CustomConfig>;
};

const TEMPLATES: [string, number[]][] = [
  ["Linear", []],
  ["Compact", [8]],
  ["Wide", [32]],
  ["Deep", [16, 16]],
  ["Heavy", [64, 64, 32]],
  ["Max", [128, 128, 64, 32]],
];

const ROLE_DESC: Record<BuiltinKind, string> = {
  hybrid:
    "Fixed Instinct backbone + plastic learner (μ_inst + β·μ_learn), β evolves at birth",
  predictive:
    "Online TD(λ) actor-critic with value head V(s), updates every step",
  adaptive:
    "Meal-triggered REINFORCE with eligibility traces, updates on meals",
  instinct:
    "Fixed weights during life, improves only across generations via mutation",
};

function clampWidth(n: number, MAX_UNITS: number) {
  return Math.max(1, Math.min(MAX_UNITS, Math.round(n)));
}

function LayerChipBar({
  limit: MAX_UNITS,
  label,
  hidden,
  onChange,
  showTemplates = false,
}: {
  label: string;
  hidden: number[];
  onChange: (next: number[]) => void;
  showTemplates?: boolean;
  limit: number;
}) {
  const step = (idx: number, dir: 1 | -1) => {
    const cur = hidden[idx];
    const delta =
      dir > 0
        ? cur >= 64
          ? 16
          : cur >= 16
            ? 4
            : 1
        : cur > 64
          ? -16
          : cur > 16
            ? -4
            : -1;
    const next = [...hidden];
    next[idx] = clampWidth(cur + delta, MAX_UNITS);
    onChange(next);
  };
  return (
    <div className="layer-editor">
      <div className="design-label-row">
        <span className="design-label" title={brainGuides.hidden.effect}>
          {label}{" "}
          <small>
            (0–{MAX_LAYERS} layers, 1–{MAX_UNITS} units)
          </small>
        </span>
        {showTemplates && (
          <div className="template-pills">
            {TEMPLATES.map(([name, shape]) => (
              <button
                type="button"
                key={name}
                aria-pressed={
                  hidden.length === shape.length &&
                  hidden.every((v, i) => v === shape[i])
                }
                onClick={() => onChange([...shape])}
              >
                {name}
              </button>
            ))}
          </div>
        )}
      </div>
      <div className="layer-chips">
        {hidden.length === 0 ? (
          <span className="linear-badge">Linear (no hidden layers)</span>
        ) : (
          hidden.map((width, idx) => (
            <div className="layer-chip" key={idx}>
              <span className="chip-tag">L{idx + 1}</span>
              <button
                type="button"
                title="Decrease units"
                disabled={width <= 1}
                onClick={() => step(idx, -1)}
              >
                <Minus />
              </button>
              <input
                type="number"
                aria-label={`${label} layer ${idx + 1} units`}
                min={1}
                max={MAX_UNITS}
                value={width}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v) && v >= 1 && v <= MAX_UNITS) {
                    const next = [...hidden];
                    next[idx] = Math.round(v);
                    onChange(next);
                  }
                }}
              />
              <button
                type="button"
                title="Increase units"
                disabled={width >= MAX_UNITS}
                onClick={() => step(idx, 1)}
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
        {hidden.length < MAX_LAYERS && (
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

function ArchitectureDiagram({
  outputs,
  kind,
  inputs,
  draft,
}: {
  kind: BuiltinKind;
  inputs: number;
  outputs: number;
  draft: BrainDraft;
}) {
  if (kind === "hybrid") {
    const cfg = draft.hybrid;
    const instDims = [inputs, ...cfg.instinct_hidden, outputs];
    const lrnDims = [inputs, ...cfg.learner_hidden, outputs];
    const maxCols = Math.max(instDims.length, lrnDims.length) + 1;
    const W = 540;
    const H = 176;
    const colX = (i: number, total: number) =>
      54 + (i * (W - 204)) / Math.max(1, total - 1);
    const barH = (units: number) =>
      Math.max(18, Math.min(48, 14 + Math.log2(units + 1) * 5.2));
    const lrnColor =
      cfg.learner === "predictive"
        ? kindColor("predictive").ui
        : kindColor("adaptive").ui;
    const instColor = kindColor("instinct").ui;
    const combX = W - 56;

    const renderTrack = (
      dims: number[],
      cy: number,
      color: string,
      tag: string,
      plastic: "none" | Plasticity,
      act: Activation,
    ) => {
      const hidden = dims.slice(1, -1);
      const count = hidden.length + 2; // hidden + output (input is shared at x=54)
      const xs = [
        54,
        ...hidden.map((_, idx) => colX(idx + 1, count + 1)),
        colX(count, count + 1),
      ];
      return (
        <g>
          {xs.slice(0, -1).map((x1, idx) => {
            const x2 = xs[idx + 1];
            const y1 = idx === 0 ? H / 2 : cy;
            const wCount = (dims[idx] + 1) * dims[idx + 1];
            const isPlastic =
              plastic === "all" ||
              (plastic === "output" && idx === xs.length - 2);
            return (
              <g key={idx}>
                <line
                  x1={x1 + 18}
                  y1={y1}
                  x2={x2 - 18}
                  y2={cy}
                  stroke={color}
                  strokeWidth={isPlastic ? 2.2 : 1.3}
                  strokeDasharray={isPlastic ? undefined : "4 3"}
                  opacity={0.75}
                />
                <text
                  x={(x1 + x2) / 2}
                  y={(y1 + cy) / 2 - 5}
                  textAnchor="middle"
                  className="diag-edge"
                >
                  {wCount.toLocaleString()}
                </text>
              </g>
            );
          })}
          <line
            x1={xs.at(-1)! + 26}
            y1={cy}
            x2={combX - 28}
            y2={H / 2}
            stroke={color}
            strokeWidth={1.8}
          />
          {hidden.map((u, idx) => {
            const bh = barH(u);
            const x = xs[idx + 1];
            return (
              <g key={idx} transform={`translate(${x} ${cy})`}>
                <rect
                  x={-17}
                  y={-bh / 2}
                  width={34}
                  height={bh}
                  rx={4}
                  fill="#ffffff"
                  stroke={color}
                  strokeWidth={1.6}
                />
                <text y={3} textAnchor="middle" className="diag-num">
                  {u}
                </text>
                <text y={bh / 2 + 11} textAnchor="middle" className="diag-sub">
                  {act}
                </text>
              </g>
            );
          })}
          <g transform={`translate(${xs.at(-1)!} ${cy})`}>
            <rect
              x={-26}
              y={-14}
              width={52}
              height={28}
              rx={4}
              fill={color}
              fillOpacity={0.14}
              stroke={color}
              strokeWidth={1.5}
            />
            <text y={4} textAnchor="middle" className="diag-num">
              {tag}
            </text>
          </g>
        </g>
      );
    };

    return (
      <svg
        className="arch-diagram"
        viewBox={`0 0 ${W} ${H}`}
        aria-label="Hybrid dual-pathway architecture diagram"
        data-cols={maxCols}
      >
        {renderTrack(
          instDims,
          44,
          instColor,
          "μ_inst",
          "none",
          cfg.instinct_activation,
        )}
        {renderTrack(
          lrnDims,
          130,
          lrnColor,
          "μ_learn",
          cfg.plastic,
          cfg.learner_activation,
        )}
        {/* Shared sensor input block */}
        <g transform={`translate(54 ${H / 2})`}>
          <rect x={-24} y={-22} width={48} height={44} rx={5} fill="#182f48" />
          <text y={-2} textAnchor="middle" fill="#ffffff" className="diag-num">
            {inputs}
          </text>
          <text y={12} textAnchor="middle" fill="#b7d0e4" className="diag-sub">
            sensors
          </text>
        </g>
        {/* Combiner node */}
        <g transform={`translate(${combX} ${H / 2})`}>
          <rect
            x={-26}
            y={-26}
            width={52}
            height={52}
            rx={6}
            fill="#b8236b"
            fillOpacity={0.12}
            stroke="#b8236b"
            strokeWidth={1.8}
          />
          <text y={-5} textAnchor="middle" className="diag-num" fill="#b8236b">
            + β·μ
          </text>
          <text y={10} textAnchor="middle" className="diag-sub" fill="#b8236b">
            β={cfg.beta.toFixed(2)}
          </text>
          <text y={38} textAnchor="middle" className="diag-sub">
            {outputs} outputs{cfg.learner === "predictive" ? " + V" : ""}
          </text>
        </g>
      </svg>
    );
  }

  const cfg = draft[kind];
  const dims = [inputs, ...cfg.hidden, outputs];
  const W = 540;
  const H = 132;
  const color = kindColor(kind).ui;
  const plastic: "none" | Plasticity =
    kind === "instinct" ? "none" : (cfg as AdaptiveConfig).plastic;
  const xs = dims.map((_, i) => 56 + (i * (W - 112)) / (dims.length - 1));
  const barH = (units: number) =>
    Math.max(24, Math.min(72, 16 + Math.log2(units + 1) * 7.5));

  return (
    <svg
      className="arch-diagram"
      viewBox={`0 0 ${W} ${H}`}
      aria-label={`${kind} network architecture diagram`}
    >
      {dims.slice(0, -1).map((fanIn, idx) => {
        const fanOut = dims[idx + 1];
        const x1 = xs[idx];
        const x2 = xs[idx + 1];
        const wCount = (fanIn + 1) * fanOut;
        const isPlastic =
          plastic === "all" ||
          (plastic === "output" && idx === dims.length - 2);
        return (
          <g key={idx}>
            <line
              x1={x1 + 22}
              y1={H / 2}
              x2={x2 - 22}
              y2={H / 2}
              stroke={color}
              strokeWidth={isPlastic ? 2.4 : 1.4}
              strokeDasharray={isPlastic ? undefined : "4 3"}
              opacity={0.75}
            />
            <text
              x={(x1 + x2) / 2}
              y={H / 2 - 8}
              textAnchor="middle"
              className="diag-edge"
            >
              {fanIn + 1}×{fanOut}
            </text>
            <text
              x={(x1 + x2) / 2}
              y={H / 2 + 15}
              textAnchor="middle"
              className="diag-sub"
            >
              {wCount.toLocaleString()} {isPlastic ? "plastic" : "fixed"}
            </text>
          </g>
        );
      })}
      {dims.map((units, idx) => {
        const isIn = idx === 0;
        const isOut = idx === dims.length - 1;
        const bh = isIn || isOut ? 48 : barH(units);
        return (
          <g key={idx} transform={`translate(${xs[idx]} ${H / 2})`}>
            <rect
              x={-22}
              y={-bh / 2}
              width={44}
              height={bh}
              rx={5}
              fill={isIn ? "#182f48" : isOut ? color : "#ffffff"}
              fillOpacity={isOut ? 0.14 : 1}
              stroke={isIn ? "#182f48" : color}
              strokeWidth={1.7}
            />
            <text
              y={isIn || isOut ? -2 : 4}
              textAnchor="middle"
              fill={isIn ? "#ffffff" : "#182634"}
              className="diag-num"
            >
              {units}
            </text>
            <text
              y={isIn || isOut ? 12 : bh / 2 + 13}
              textAnchor="middle"
              fill={isIn ? "#b7d0e4" : "#516173"}
              className="diag-sub"
            >
              {isIn
                ? "sensors"
                : isOut
                  ? kind === "predictive"
                    ? outputs + " + V(s)"
                    : "outputs"
                  : cfg.activation}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function BrainStudio({
  frame,
  close,
}: {
  frame: Frame;
  close: () => void;
}) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [selected, setSelected] = useState<BuiltinKind>("hybrid");
  const [notice, setNotice] = useState("");
  const [draft, setDraft] = useState<BrainDraft>(() => ({
    instinct: {
      ...frame.settings.instinct,
      hidden: [...frame.settings.instinct.hidden],
    },
    adaptive: {
      ...frame.settings.adaptive,
      hidden: [...frame.settings.adaptive.hidden],
    },
    predictive: {
      ...frame.settings.predictive,
      hidden: [...frame.settings.predictive.hidden],
    },
    hybrid: {
      ...frame.settings.hybrid,
      instinct_hidden: [...frame.settings.hybrid.instinct_hidden],
      learner_hidden: [...frame.settings.hybrid.learner_hidden],
    },
    custom: structuredClone(frame.settings.custom),
  }));

  const scale = frame.settings.signs === 30 ? 10 : 1;
  const limit = MAX_UNITS * scale;
  const inputs = inputCount(frame.settings) + frame.settings.signs;
  const motor = frame.settings.storage_cap > 0 ? 5 : 3;
  const outputs = frame.settings.signs ? frame.settings.signs + motor + 1 : motor;
  const round = (n: number) => Number(n.toFixed(4));
  const total =
    draft.hybrid.count +
    draft.predictive.count +
    draft.adaptive.count +
    draft.instinct.count +
    Object.values(draft.custom).reduce((s, c) => s + c.count, 0);
  const overLimit = total > frame.capacity;

  const updateKind = <K extends BuiltinKind>(
    kind: K,
    patch: Partial<BrainDraft[K]>,
  ) => {
    setDraft((prev) => ({ ...prev, [kind]: { ...prev[kind], ...patch } }));
  };

  const setPresetCounts = (h: number, p: number, a: number, i: number) => {
    const custom: Record<string, CustomConfig> = {};
    for (const [k, v] of Object.entries(draft.custom))
      custom[k] = { ...v, count: 0 };
    setDraft((prev) => ({
      ...prev,
      hybrid: { ...prev.hybrid, count: h },
      predictive: { ...prev.predictive, count: p },
      adaptive: { ...prev.adaptive, count: a },
      instinct: { ...prev.instinct, count: i },
      custom,
    }));
  };

  const billed = (kind: BuiltinKind) => {
    const units = (v: number) => Math.ceil(v / scale);
    const n = inputCount(frame.settings);
    if (kind === "hybrid")
      return hybridWeightCounts(
        n,
        {
          ...draft.hybrid,
          instinct_hidden: draft.hybrid.instinct_hidden.map(units),
          learner_hidden: draft.hybrid.learner_hidden.map(units),
        },
        motor,
      );
    const cfg = draft[kind];
    return weightCounts(
      n,
      cfg.hidden.map(units),
      kind === "predictive",
      kind === "instinct" ? "none" : (cfg as AdaptiveConfig).plastic,
      motor,
    );
  };
  const statsFor = (kind: BuiltinKind) => {
    if (kind === "hybrid")
      return hybridWeightCounts(inputs, draft.hybrid, outputs);
    const cfg = draft[kind];
    return weightCounts(
      inputs,
      cfg.hidden,
      kind === "predictive",
      kind === "instinct" ? "none" : (cfg as AdaptiveConfig).plastic,
      outputs,
    );
  };

  const summaryTag = (kind: BuiltinKind) => {
    if (kind === "hybrid") {
      const h = draft.hybrid;
      const a = h.instinct_hidden.length
        ? `[${h.instinct_hidden.join(",")}]`
        : "Lin";
      const b = h.learner_hidden.length
        ? `[${h.learner_hidden.join(",")}]`
        : "Lin";
      return `${a}+${b} · ${h.learner.slice(0, 4)} · β=${h.beta.toFixed(2)}`;
    }
    const cfg = draft[kind];
    return cfg.hidden.length
      ? `[${cfg.hidden.join(", ")}] ${cfg.activation}`
      : "Linear";
  };

  const exportDesign = () => {
    const payload = {
      signs: frame.settings.signs,
      instinct: draft.instinct,
      adaptive: draft.adaptive,
      predictive: draft.predictive,
      hybrid: draft.hybrid,
      ...(Object.keys(draft.custom).length ? { custom: draft.custom } : {}),
    };
    const link = document.createElement("a");
    link.download = "evolab-brains.json";
    link.href = URL.createObjectURL(
      new Blob([JSON.stringify(payload, null, 2)], {
        type: "application/json",
      }),
    );
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    setNotice(
      "Downloaded evolab-brains.json (compatible with evolab run --config).",
    );
  };

  const importDesign = async (file: File) => {
    try {
      const data = JSON.parse(await file.text());
      if (!data || typeof data !== "object") throw Error();
      setDraft((prev) => ({
        instinct: data.instinct
          ? { ...prev.instinct, ...data.instinct }
          : prev.instinct,
        adaptive: data.adaptive
          ? { ...prev.adaptive, ...data.adaptive }
          : prev.adaptive,
        predictive: data.predictive
          ? { ...prev.predictive, ...data.predictive }
          : prev.predictive,
        hybrid: data.hybrid ? { ...prev.hybrid, ...data.hybrid } : prev.hybrid,
        custom: data.custom ? { ...data.custom } : prev.custom,
      }));
      setNotice(`Loaded brain design from ${file.name}.`);
    } catch {
      setNotice("Could not parse brain design JSON.");
    }
  };

  const activeStats = statsFor(selected);
  const thinkCost = round(
    (activeStats.hiddenUnits / scale) * frame.settings.thinking,
  );
  const upkeepCost = round(
    (billed(selected).plastic * frame.settings.learning) / 1000,
  );
  const totalBrainCost = round(thinkCost + upkeepCost);
  const customNames = Array.from(
    new Set([...frame.registered_brains, ...Object.keys(draft.custom)]),
  );

  return (
    <form
      className="studio-form"
      onSubmit={(e) => {
        e.preventDefault();
        if (overLimit) return;
        send("reset", {
          changes: {
            instinct: draft.instinct,
            adaptive: draft.adaptive,
            predictive: draft.predictive,
            hybrid: draft.hybrid,
            custom: draft.custom,
          },
        });
        close();
      }}
    >
      <div className="studio-top">
        <div>
          <h2>Brain Designer</h2>
          <small>
            {scale === 1
              ? "10× scales every layer and resets to four swimmers with 30 free signs."
              : "10× active · 30 free signs · billed at original widths."}
          </small>
        </div>
        <div className="studio-io">
          {scale === 1 && (
            <button
              type="button"
              title="Multiply all built-in layer widths by ten, reset with one of each and pause"
              onClick={() => {
                send("scale", { changes: draft });
                close();
              }}
            >
              10× brains &amp; reset
            </button>
          )}
          <button
            type="button"
            onClick={exportDesign}
            title="Export brain design JSON"
          >
            <Download /> Export JSON
          </button>
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            title="Import brain design JSON"
          >
            <Upload /> Import JSON
          </button>
          <input
            hidden
            style={{ display: "none" }}
            ref={fileRef}
            type="file"
            accept=".json"
            onChange={(e) => {
              const f = e.target.files?.[0];
              e.target.value = "";
              if (f) importDesign(f);
            }}
          />
        </div>
      </div>

      {notice && <div className="studio-notice">{notice}</div>}

      <div className="studio-grid">
        <div className="studio-rail">
          <div className="start-total">
            Population &amp; comparison
            <output
              aria-live="polite"
              className={overLimit ? "over-limit" : ""}
            >
              {total} / {frame.capacity}
            </output>
          </div>
          <div className="presets">
            {(
              [
                ["6 each", 6, 6, 6, 6],
                ["Hybrid vs Pred", 9, 9, 0, 0],
                ["Hybrid vs Inst", 9, 0, 0, 9],
                ["One hybrid", 1, 0, 0, 0],
                ["Empty", 0, 0, 0, 0],
              ] as const
            ).map(([label, h, p, a, i]) => (
              <button
                type="button"
                key={label}
                onClick={() => setPresetCounts(h, p, a, i)}
              >
                {label}
              </button>
            ))}
          </div>
          {overLimit && (
            <p role="alert" className="over-limit">
              Reduce total to {frame.capacity} or fewer.
            </p>
          )}
          <div className="rail-list">
            {BUILTIN_KINDS.map((kind) => {
              const st = statsFor(kind);
              const cost = round(
                (st.hiddenUnits / scale) * frame.settings.thinking +
                  (billed(kind).plastic * frame.settings.learning) / 1000,
              );
              const active = selected === kind;
              return (
                <div
                  key={kind}
                  className={"rail-item" + (active ? " active" : "")}
                  onClick={() => setSelected(kind)}
                >
                  <Cell kind={kind} />
                  <div className="rail-info">
                    <strong className={kind + " capitalize"}>{kind}</strong>
                    <span className="rail-arch">{summaryTag(kind)}</span>
                    <small>
                      {st.total.toLocaleString()}w ·{" "}
                      {st.plastic.toLocaleString()}p · {cost}/step
                    </small>
                  </div>
                  <input
                    className="species-count"
                    aria-label={`${kind} starting count`}
                    type="number"
                    min={0}
                    max={frame.capacity}
                    required
                    value={draft[kind].count}
                    onClick={(e) => e.stopPropagation()}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (Number.isFinite(v) && v >= 0)
                        updateKind(kind, { count: Math.round(v) });
                    }}
                  />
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
                  <div className="rail-item" key={name}>
                    <Cell kind={name} />
                    <div className="rail-info">
                      <strong>{name}</strong>
                      <small>Python plugin</small>
                    </div>
                    <input
                      className="species-count"
                      aria-label={`${name} starting count`}
                      type="number"
                      min={0}
                      max={frame.capacity}
                      value={current.count}
                      onChange={(e) => {
                        const count = Math.max(
                          0,
                          Math.round(Number(e.target.value)),
                        );
                        const nextCustom = { ...draft.custom };
                        if (count === 0) delete nextCustom[name];
                        else nextCustom[name] = { ...current, count };
                        setDraft((prev) => ({ ...prev, custom: nextCustom }));
                      }}
                    />
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="studio-editor">
          <div className="editor-head">
            <strong className={selected + " capitalize"}>
              {selected} architecture
            </strong>
            <small>{ROLE_DESC[selected]}</small>
          </div>

          <ArchitectureDiagram
            outputs={outputs}
            kind={selected}
            inputs={inputs}
            draft={draft}
          />

          {selected === "hybrid" ? (
            <div className="hybrid-controls">
              <div className="design-row">
                <Segmented<HybridLearner>
                  label="Paired learner"
                  title={brainGuides.learner.effect}
                  value={draft.hybrid.learner}
                  options={[
                    ["predictive", "Predictive (TD-λ)"],
                    ["adaptive", "Adaptive (REINFORCE)"],
                  ]}
                  onChange={(learner) => updateKind("hybrid", { learner })}
                />
                <div className="beta-control" title={brainGuides.beta.effect}>
                  <div className="beta-head">
                    <span className="design-label">Initial blend (β)</span>
                    <output>{draft.hybrid.beta.toFixed(2)}</output>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={draft.hybrid.beta}
                    onChange={(e) =>
                      updateKind("hybrid", { beta: Number(e.target.value) })
                    }
                  />
                  <small>
                    Mutates at birth so evolution tunes Instinct vs. Learning
                  </small>
                </div>
              </div>

              <div className="pathway-box">
                <div className="pathway-title instinct">
                  Instinct pathway (fixed · 0 upkeep)
                </div>
                <LayerChipBar
                  limit={limit}
                  label="Instinct layers"
                  hidden={draft.hybrid.instinct_hidden}
                  showTemplates
                  onChange={(instinct_hidden) =>
                    updateKind("hybrid", { instinct_hidden })
                  }
                />
                {draft.hybrid.instinct_hidden.length > 0 && (
                  <Segmented<Activation>
                    label="Instinct activation"
                    title={brainGuides.instinct_activation.effect}
                    value={draft.hybrid.instinct_activation}
                    options={[
                      ["tanh", "tanh"],
                      ["relu", "ReLU"],
                    ]}
                    onChange={(instinct_activation) =>
                      updateKind("hybrid", { instinct_activation })
                    }
                  />
                )}
              </div>

              <div className="pathway-box">
                <div
                  className={
                    "pathway-title " +
                    (draft.hybrid.learner === "predictive"
                      ? "predictive"
                      : "adaptive")
                  }
                >
                  Learner pathway ({draft.hybrid.learner} · plastic)
                </div>
                <LayerChipBar
                  limit={limit}
                  label="Learner layers"
                  hidden={draft.hybrid.learner_hidden}
                  showTemplates
                  onChange={(learner_hidden) =>
                    updateKind("hybrid", { learner_hidden })
                  }
                />
                <div className="design-row">
                  {draft.hybrid.learner_hidden.length > 0 && (
                    <Segmented<Activation>
                      label="Learner activation"
                      title={brainGuides.learner_activation.effect}
                      value={draft.hybrid.learner_activation}
                      options={[
                        ["tanh", "tanh"],
                        ["relu", "ReLU"],
                      ]}
                      onChange={(learner_activation) =>
                        updateKind("hybrid", { learner_activation })
                      }
                    />
                  )}
                  <Segmented<Plasticity>
                    label="Plastic layers"
                    title={brainGuides.plastic.effect}
                    value={draft.hybrid.plastic}
                    options={[
                      ["output", "Output"],
                      ["all", "All layers"],
                    ]}
                    onChange={(plastic) => updateKind("hybrid", { plastic })}
                  />
                </div>

                {draft.hybrid.learner === "adaptive" ? (
                  <div className="param-grid">
                    <ParamInput
                      label="Learning rate (α)"
                      title={brainGuides.rate.effect}
                      value={draft.hybrid.rate}
                      min={0}
                      max={0.1}
                      step={0.0005}
                      onChange={(rate) => updateKind("hybrid", { rate })}
                    />
                    <ParamInput
                      label="Trace decay (λ)"
                      title={brainGuides.trace_decay.effect}
                      value={draft.hybrid.trace_decay}
                      min={0}
                      max={0.999}
                      step={0.01}
                      onChange={(trace_decay) =>
                        updateKind("hybrid", { trace_decay })
                      }
                    />
                  </div>
                ) : (
                  <div className="param-grid">
                    <ParamInput
                      label="Actor rate (α_π)"
                      title={brainGuides.actor_rate.effect}
                      value={draft.hybrid.actor_rate}
                      min={0}
                      max={0.1}
                      step={0.0001}
                      onChange={(actor_rate) =>
                        updateKind("hybrid", { actor_rate })
                      }
                    />
                    <ParamInput
                      label="Critic rate (α_V)"
                      title={brainGuides.critic_rate.effect}
                      value={draft.hybrid.critic_rate}
                      min={0}
                      max={0.2}
                      step={0.0005}
                      onChange={(critic_rate) =>
                        updateKind("hybrid", { critic_rate })
                      }
                    />
                    <ParamInput
                      label="Discount (γ)"
                      title={brainGuides.discount.effect}
                      value={draft.hybrid.discount}
                      min={0}
                      max={0.999}
                      step={0.01}
                      onChange={(discount) =>
                        updateKind("hybrid", { discount })
                      }
                    />
                    <ParamInput
                      label="Trace decay (λ)"
                      title={brainGuides.trace_decay.effect}
                      value={draft.hybrid.trace_decay}
                      min={0}
                      max={0.999}
                      step={0.01}
                      onChange={(trace_decay) =>
                        updateKind("hybrid", { trace_decay })
                      }
                    />
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="single-controls">
              <LayerChipBar
                limit={limit}
                label="Hidden layers"
                hidden={draft[selected].hidden}
                showTemplates
                onChange={(hidden) => updateKind(selected, { hidden })}
              />
              <div className="design-row">
                {draft[selected].hidden.length > 0 && (
                  <Segmented<Activation>
                    label="Activation"
                    title={brainGuides.activation.effect}
                    value={draft[selected].activation}
                    options={[
                      ["tanh", "tanh"],
                      ["relu", "ReLU"],
                    ]}
                    onChange={(activation) =>
                      updateKind(selected, { activation })
                    }
                  />
                )}
                {selected !== "instinct" && (
                  <Segmented<Plasticity>
                    label="Plastic layers"
                    title={brainGuides.plastic.effect}
                    value={(draft[selected] as AdaptiveConfig).plastic}
                    options={[
                      ["output", "Output"],
                      ["all", "All layers"],
                    ]}
                    onChange={(plastic) =>
                      updateKind(selected, { plastic } as Partial<
                        BrainDraft[typeof selected]
                      >)
                    }
                  />
                )}
              </div>
              {selected === "adaptive" && (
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
              {selected === "predictive" && (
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
            </div>
          )}

          <div className="studio-budget">
            <div>
              <b>{activeStats.total.toLocaleString()}</b> weights (
              <b>{activeStats.plastic.toLocaleString()}</b> plastic) ·{" "}
              <b>{activeStats.hiddenUnits}</b> hidden neurons
            </div>
            <div>
              {thinkCost} thinking
              {activeStats.plastic > 0 ? ` + ${upkeepCost} upkeep` : ""} ={" "}
              <b>{totalBrainCost}</b> energy/step
            </div>
            {totalBrainCost > 0.25 && (
              <small className="budget-warn">
                Large brain at current energy sliders — lower Thinking or
                Learning upkeep after reset if founders starve early.
              </small>
            )}
          </div>
        </div>
      </div>

      <div className="form-actions">
        {scale === 1 ? (
          <>
            <small>
              Apply uses your starting counts. Both reset options replace the
              current pond and history.
            </small>
          </>
        ) : (
          <small>
            10× mode · 30 signs + silence · charged at baseline width. Use the
            population + controls to introduce swimmers.
          </small>
        )}
        <button type="button" onClick={close}>
          Cancel
        </button>
        <button className="primary" disabled={overLimit}>
          Apply &amp; reset pond
        </button>
      </div>
    </form>
  );
}
