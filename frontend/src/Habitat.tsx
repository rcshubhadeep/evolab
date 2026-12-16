import { drawSeabed } from "./seabed";
import { useEffect, useRef, useState } from "react";
import type { Conditions, Environment, Frame } from "./lab";
import descriptions from "../../src/evolab/conditions.json";
import preset from "../../configs/conditions.json";

const keys = Object.keys(descriptions).filter(
  (k) => k !== "signs" && k !== "frozen",
) as (keyof Conditions)[];
export function conditionCount(settings: Conditions) {
  return keys.filter((k) => settings[k]).length;
}

export function ConditionsForm({
  env,
  settings,
  change,
}: {
  env: Environment;
  settings: Conditions;
  change: (s: Conditions) => void;
}) {
  const [revision, resetInputs] = useState(0);
  return (
    <div className="conditions">
      <div className="row">
        <strong>Optional in every habitat</strong>
        <span className="spacer" />
        <button
          type="button"
          onClick={() => {
            resetInputs(revision + 1);
            change({
              poison_rate: preset.poison_rate,
              food_speed: preset.food_speed,
              phase_steps: preset.phase_steps,
              memory: true,
              evolve_sensors: true,
            });
          }}
        >
          Enable all
        </button>
        <button
          type="button"
          onClick={() =>
            change({
              poison_rate: 0,
              food_speed: 0,
              phase_steps: 0,
              memory: false,
              evolve_sensors: false,
            })
          }
        >
          Clear
        </button>
      </div>
      {keys.map((key) => {
        const info = descriptions[key];
        const { label, effect, selection } =
          env === "veil" && "veil" in info ? info.veil : info;
        const value = settings[key];
        const numeric = typeof value === "number";
        return (
          <div key={key} className="condition">
            <label>
              <input
                type="checkbox"
                checked={!!value}
                onChange={(e) =>
                  change({
                    ...settings,
                    [key]: e.target.checked ? preset[key] : numeric ? 0 : false,
                  })
                }
              />
              {label}
            </label>
            {numeric && !!value && (
              <input
                aria-label={label + " value"}
                key={revision}
                type="number"
                min={key === "phase_steps" ? 1 : 0.01}
                max={
                  key === "phase_steps" ? 10000 : key === "food_speed" ? 3 : 1
                }
                step={key === "phase_steps" ? 1 : "any"}
                required
                defaultValue={value}
                onChange={(e) => {
                  if (e.currentTarget.validity.valid)
                    change({
                      ...settings,
                      [key]: Number(e.currentTarget.value),
                    });
                }}
              />
            )}
            <small>
              {effect} {selection}
            </small>
          </div>
        );
      })}
    </div>
  );
}

export const habitats = {
  pond: [
    "Open Pond",
    "Open water and one food source. A simple baseline for navigation.",
  ],
  archipelago: [
    "Archipelago",
    "Rocky islands block movement and hide food. Swimmers can sense the banks.",
  ],
  seasonal: [
    "Seasonal Lagoon",
    "Algae and spores trade energy values each season. Swimmers must learn from meals.",
  ],
  veil: [
    "Veil Basin",
    "An invisible toxic bloom shifts each season. Only a swimmer that eats knows the outcome.",
  ],
  tidal: [
    "Tidal Channel",
    "Food and swimmers drift east and wrap around. The current is strongest in the middle.",
  ],
  arena: [
    "Apex Arena",
    "Rocky islands plus shifting algae/spore seasons — built for a single deep-RL mind with live reward knobs.",
  ],
};

function MapIcon({ env }: { env: Environment }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    // Representative preview. The live map gets the exact rock layout from the engine.
    drawSeabed(
      ref.current!,
      env,
      env === "archipelago" || env === "arena"
        ? [
            [156, 230, 104],
            [445, 380, 140],
            [662, 140, 92],
            [252, 503, 53],
            [765, 410, 66],
          ]
        : [],
      env === "seasonal",
    );
  }, [env]);
  return <canvas ref={ref} width={260} height={154} aria-hidden="true" />;
}

export function HabitatPicker({
  frame,
  env,
  onEnv,
}: {
  frame: Frame;
  env: Environment;
  onEnv: (next: Environment) => void;
}) {
  return (
    <div className="habitats">
      <div className="map-options" role="group" aria-label="Environment">
        {(Object.keys(habitats) as Environment[]).map((key) => (
          <button
            type="button"
            key={key}
            aria-pressed={key === env}
            onClick={() => onEnv(key)}
          >
            <MapIcon env={key} />
            {habitats[key][0]}
          </button>
        ))}
      </div>
      <p>{habitats[env][1]}</p>
      {(env === "archipelago" || env === "arena") && (
        <label>
          Rock count
          <input
            type="number"
            name="rock_count"
            min="1"
            max="12"
            required
            defaultValue={frame.settings.rock_count}
          />
        </label>
      )}
      {(env === "seasonal" || env === "veil" || env === "arena") && (
        <label>
          Steps per season
          <input
            type="number"
            name="season_steps"
            min="20"
            max="10000"
            required
            defaultValue={frame.settings.season_steps}
          />
        </label>
      )}
    </div>
  );
}
