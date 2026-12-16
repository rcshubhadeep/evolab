import { useRef, useState } from "react";
import { Download, Plus, Upload } from "lucide-react";
import { send, type Frame, type Preset, type PresetMode } from "./lab";
import { habitats } from "./Habitat";

const MODES: PresetMode[] = ["easy", "medium", "hard"];
const MODE_META: Record<PresetMode, { label: string; blurb: string }> = {
  easy: {
    label: "Easy mode",
    blurb: "Forgiving energy budgets and steadier worlds for observing baseline dynamics.",
  },
  medium: {
    label: "Medium mode",
    blurb: "Balanced selection pressure with obstacles, currents, shifting seasons or larger brains.",
  },
  hard: {
    label: "Hard mode",
    blurb: "Harsh conditions, tight energy budgets or demanding 10× networks where lineages can collapse.",
  },
};

function slugify(name: string) {
  return name
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
}

export function PresetCatalogView({
  frame,
  selectedId,
  onSelect,
}: {
  frame: Frame;
  selectedId: string | null;
  onSelect: (id: string | null) => void;
}) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [filter, setFilter] = useState<"all" | PresetMode>("all");
  const [creating, setCreating] = useState(false);
  const [newName, setNewName] = useState("");
  const [newMode, setNewMode] = useState<PresetMode>("medium");
  const [newSummary, setNewSummary] = useState("");
  const [notice, setNotice] = useState("");

  const presets = frame.presets ?? [];
  const counts: Record<PresetMode, number> = { easy: 0, medium: 0, hard: 0 };
  for (const p of presets) counts[p.mode] += 1;

  const visibleModes = filter === "all" ? MODES : [filter];

  const buildCurrentPresetPayload = () => {
    const cleanName =
      newName.trim() || `${habitats[frame.settings.environment][0]} custom`;
    const id = slugify(cleanName) || "custom-preset";
    const { seed: _seed, ...settingsWithoutSeed } = frame.settings;
    return {
      id,
      name: cleanName,
      mode: newMode,
      summary:
        newSummary.trim() ||
        `Saved ${habitats[frame.settings.environment][0]} setup.`,
      settings: settingsWithoutSeed,
    };
  };

  const registerCurrent = () => {
    const payload = buildCurrentPresetPayload();
    send("register_preset", { preset_data: payload });
    onSelect(payload.id);
    setCreating(false);
    setNewName("");
    setNewSummary("");
    setNotice(
      `Added "${payload.name}" under ${payload.mode} mode. Download JSON to reuse it across restarts or CLI runs.`,
    );
  };

  const downloadCurrent = () => {
    const payload = buildCurrentPresetPayload();
    const link = document.createElement("a");
    link.download = `${payload.id}.json`;
    link.href = URL.createObjectURL(
      new Blob([JSON.stringify(payload, null, 2)], {
        type: "application/json",
      }),
    );
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    setNotice(
      `Downloaded ${payload.id}.json — drop it in presets/${payload.mode}/ or run with --config ${payload.id}.json.`,
    );
  };

  const importPresetFile = async (file: File) => {
    try {
      const parsed = JSON.parse(await file.text());
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed))
        throw Error();
      const stem = file.name.replace(/\.json$/i, "");
      const fallbackMode: PresetMode = filter === "all" ? "medium" : filter;
      const payload =
        "settings" in parsed &&
        parsed.settings &&
        typeof parsed.settings === "object"
          ? {
              id: parsed.id || slugify(parsed.name || stem),
              name: parsed.name || stem.replace(/[-_]+/g, " "),
              mode: MODES.includes(parsed.mode) ? parsed.mode : fallbackMode,
              summary: parsed.summary || "",
              settings: parsed.settings,
            }
          : {
              id: slugify(stem),
              name: stem
                .replace(/[-_]+/g, " ")
                .replace(/\b\w/g, (c) => c.toUpperCase()),
              mode: fallbackMode,
              summary: `Imported from ${file.name}.`,
              settings: parsed,
            };
      send("register_preset", { preset_data: payload });
      onSelect(payload.id);
      setNotice(
        `Imported "${payload.name}" under ${payload.mode} mode. Click Reset pond to launch it.`,
      );
    } catch {
      setNotice("Could not parse preset JSON. Choose a valid EvoLab JSON file.");
    }
  };

  return (
    <div className="preset-catalog">
      <div className="preset-toolbar">
        <div className="seg-group" role="group" aria-label="Filter by mode">
          <button
            type="button"
            aria-pressed={filter === "all"}
            onClick={() => setFilter("all")}
          >
            All ({presets.length})
          </button>
          {MODES.map((m) => (
            <button
              type="button"
              key={m}
              aria-pressed={filter === m}
              onClick={() => setFilter(m)}
            >
              <span className={"mode-dot mode-" + m} />
              {m[0].toUpperCase() + m.slice(1)} ({counts[m]})
            </button>
          ))}
        </div>
        <div className="preset-actions">
          <button
            type="button"
            aria-pressed={creating}
            onClick={() => setCreating(!creating)}
            title="Save the current pond setup as a reusable preset"
          >
            <Plus /> Save current
          </button>
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            title="Import a preset or settings JSON file without writing code"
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
              if (f) importPresetFile(f);
            }}
          />
        </div>
      </div>

      {notice && <div className="studio-notice">{notice}</div>}

      {creating && (
        <div className="preset-creator">
          <div className="preset-creator-row">
            <label>
              Preset name
              <input
                type="text"
                placeholder="e.g. Harsh Tidal Bloom"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
              />
            </label>
            <label>
              Mode
              <select
                value={newMode}
                onChange={(e) => setNewMode(e.target.value as PresetMode)}
              >
                <option value="easy">Easy</option>
                <option value="medium">Medium</option>
                <option value="hard">Hard</option>
              </select>
            </label>
          </div>
          <label>
            Short description
            <input
              type="text"
              placeholder="Optional note on what makes this preset distinct"
              value={newSummary}
              onChange={(e) => setNewSummary(e.target.value)}
            />
          </label>
          <div className="preset-creator-actions">
            <small>
              No code needed: add to this session or download a JSON file for{" "}
              <code>presets/{newMode}/</code>.
            </small>
            <button type="button" onClick={downloadCurrent}>
              <Download /> Download JSON
            </button>
            <button type="button" className="primary" onClick={registerCurrent}>
              Add to {newMode} mode
            </button>
          </div>
        </div>
      )}

      <div className="preset-groups">
        {visibleModes.map((mode) => {
          const items: Preset[] = presets.filter((p) => p.mode === mode);
          return (
            <section className="preset-group" key={mode}>
              <div className="preset-group-head">
                <span className={"mode-badge mode-" + mode}>
                  {MODE_META[mode].label}
                </span>
                <small>{MODE_META[mode].blurb}</small>
              </div>
              <div className="preset-grid">
                {items.map((p) => (
                  <button
                    type="button"
                    key={p.id}
                    className="preset-card"
                    aria-pressed={selectedId === p.id}
                    onClick={() => onSelect(selectedId === p.id ? null : p.id)}
                  >
                    <div className="preset-card-top">
                      <strong>{p.name}</strong>
                      <span className="preset-env">
                        {habitats[p.environment]?.[0] ?? p.environment}
                      </span>
                    </div>
                    <small>{p.summary}</small>
                    {p.source !== "builtin" && (
                      <span className="preset-source">{p.source}</span>
                    )}
                  </button>
                ))}
              </div>
            </section>
          );
        })}
      </div>
    </div>
  );
}
