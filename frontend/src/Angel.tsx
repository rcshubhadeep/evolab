import { useEffect, type CSSProperties } from "react";
import { update, useLab } from "./lab";
import "./angel.css";

function Cherub({ sun }: { sun: boolean }) {
  const hair = sun ? "#9b432b" : "#342456";
  const skin = sun ? "#ffca95" : "#e9a575";
  return (
    <svg
      viewBox="-85 -66 170 133"
      width="158"
      aria-hidden="true"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      {[-1, 1].map((side) => (
        <g key={side} transform={`scale(${side} 1)`}>
          <g className="feathers">
            <path
              d="M16 20Q27 5 51 0Q73 -5 78 -16Q84 7 63 15Q77 19 55 29Q64 33 49 38Q31 42 16 26"
              fill="#fffdf1"
              stroke="#c2eaf5"
              strokeWidth="3"
            />
            <path
              d="M31 24Q56 21 65 9M34 31Q46 31 53 26"
              fill="none"
              stroke="#b7dfed"
              strokeWidth="3"
            />
          </g>
          <ellipse cx="12" cy="51" rx="7" ry="10" fill={skin} />
        </g>
      ))}
      <path
        d="M-15 13Q-21 26 -27 46Q0 60 27 46Q21 26 15 13"
        fill="currentColor"
        stroke="#fff6df"
        strokeWidth="4"
      />
      <circle cy="-8" r="34" fill={hair} />
      {[-1, 1].map((side) => (
        <circle key={side} cx={side * 31} cy="1" r="7" fill={skin} />
      ))}
      <ellipse cy="-3" rx="30" ry="27" fill={skin} />
      {sun ? (
        <g fill={hair}>
          {[-2, -1, 0, 1, 2].map((i) => (
            <circle key={i} cx={i * 13} cy={-28 + Math.abs(i) * 5} r="11" />
          ))}
        </g>
      ) : (
        <path
          fill={hair}
          d="M-32 0Q-35 -46 3 -40Q30 -41 32 -5Q16 -8 11 -23Q4 -11 -14 -11L-9 -18Q-19 -7 -32 0"
        />
      )}
      <g className="angel-eyes" fill="#322037">
        <ellipse cx="-12" cy="-2" rx="3.6" ry="5" />
        {sun ? (
          <path
            d="M8 0q4 -6 9 -2"
            fill="none"
            stroke="#322037"
            strokeWidth="3"
          />
        ) : (
          <ellipse cx="12" cy="-2" rx="3.6" ry="5" />
        )}
        <circle cx="-11" cy="-4" r="1.4" fill="white" />
      </g>
      <ellipse cx="-20" cy="6" rx="6" ry="3.5" fill="#ff8274" />
      <ellipse cx="20" cy="6" rx="6" ry="3.5" fill="#ff8274" />
      <path d="M-6 7Q0 10 6 7Q4 19 -4 14Z" fill="#81274a" />
      <ellipse
        cy="-49"
        rx="24"
        ry="6"
        fill="none"
        stroke="#ffd357"
        strokeWidth="6"
      />
      <ellipse
        cy="-50"
        rx="24"
        ry="6"
        fill="none"
        stroke="#fffbc1"
        strokeWidth="2"
      />
      {sun ? (
        <path d="M22 -60l3 8 8 3 -8 3 -3 8 -3 -8 -8 -3 8 -3Z" fill="white" />
      ) : (
        <path d="M24 -59a11 11 0 1 0 9 16q-15 1 -9 -16" fill="#fff4a1" />
      )}
      <circle cx="-12" cy="33" r="7" fill={skin} />
      <circle cx="12" cy="33" r="7" fill={skin} />
      <path
        d="M0 45C-27 26 -6 21 0 29C6 21 27 26 0 45"
        fill="#ff487c"
        stroke="white"
        strokeWidth="2"
      />
    </svg>
  );
}

export function Angel() {
  const visit = useLab((s) => s.visit);
  useEffect(() => {
    if (!visit) return;
    const timer = setTimeout(() => {
      if (useLab.getState().visit === visit) update({ visit: undefined });
    }, 3600);
    return () => clearTimeout(timer);
  }, [visit]);
  if (!visit) return null;
  const sun = visit.angel === "Solal";
  const gift = visit.newcomer
    ? "New friend!"
    : visit.gain > 0
      ? `+${Number(visit.gain.toFixed(1))} energy`
      : "Full of energy!";
  return (
    <div
      key={visit.start}
      role="status"
      className={"angel-visit " + (sun ? "sun" : "moon")}
    >
      <div className="angel-flight">
        <div className="angel-bob">
          <Cherub sun={sun} />
          <strong>{visit.angel}</strong>
        </div>
      </div>
      <div className="angel-gift" aria-hidden="true">
        {sun ? "♥" : "★"}
      </div>
      <div className="angel-burst" aria-hidden="true">
        {Array.from({ length: 12 }, (_, i) => (
          <i
            key={i}
            style={
              {
                "--turn": i * 30 + "deg",
                "--reach": i % 2 ? "-52px" : "-77px",
              } as CSSProperties
            }
          >
            {i % 3 ? "✦" : sun ? "♥" : "★"}
          </i>
        ))}
      </div>
      <b className="angel-caption">{gift}</b>
    </div>
  );
}
