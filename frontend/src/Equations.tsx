import { useMemo, useState, type ReactNode } from "react";
import { Sigma } from "lucide-react";
import type { Equations } from "./lab";

const IDENT_RE = /[A-Za-z0-9_\u0370-\u03ff]/;

function formatSymbol(sym: string): ReactNode {
  const clean = sym.replace(/'/g, "′");
  const idx = clean.indexOf("_");
  if (idx <= 0 || idx === clean.length - 1) return clean;
  return (
    <>
      {clean.slice(0, idx)}
      <sub>{clean.slice(idx + 1)}</sub>
    </>
  );
}

type Segment = { text: string; term?: string };

function tokenizeLine(line: string, sortedTerms: string[]): Segment[] {
  const out: Segment[] = [];
  let buf = "";
  let i = 0;
  while (i < line.length) {
    let matched: string | undefined;
    for (const sym of sortedTerms) {
      if (!line.startsWith(sym, i)) continue;
      const firstIsIdent = IDENT_RE.test(sym[0]);
      const lastIsIdent = IDENT_RE.test(sym[sym.length - 1]);
      if (firstIsIdent && i > 0 && IDENT_RE.test(line[i - 1])) continue;
      if (
        lastIsIdent &&
        i + sym.length < line.length &&
        IDENT_RE.test(line[i + sym.length])
      )
        continue;
      matched = sym;
      break;
    }
    if (matched) {
      if (buf) {
        out.push({ text: buf });
        buf = "";
      }
      out.push({ text: matched, term: matched });
      i += matched.length;
    } else {
      buf += line[i];
      i += 1;
    }
  }
  if (buf) out.push({ text: buf });
  return out;
}

function formatPlainText(text: string): ReactNode {
  // Format standalone subscripts in non-term tokens such as ∇_θ or θ_child
  const parts = text.split(/([A-Za-z\u0370-\u03ff∇]+_[A-Za-z0-9\u0370-\u03ff]+)/g);
  return parts.map((part, idx) =>
    part.includes("_") ? <span key={idx}>{formatSymbol(part)}</span> : part,
  );
}

export function EquationPanel({ equations }: { equations: Equations }) {
  const [hovered, setHovered] = useState<string | null>(null);
  const [pinned, setPinned] = useState<string | null>(null);
  const activeKey =
    (hovered && equations.terms[hovered] ? hovered : null) ??
    (pinned && equations.terms[pinned] ? pinned : null);
  const activeTerm = activeKey ? equations.terms[activeKey] : null;

  const sortedTerms = useMemo(
    () => Object.keys(equations.terms).sort((a, b) => b.length - a.length),
    [equations.terms],
  );

  const { summary } = equations;
  const showTelemetry =
    summary.kind === "predictive" ||
    summary.value !== null ||
    summary.beta !== null && summary.beta !== undefined;
  const fmt = (n: number | null, signed = false) =>
    n === null ? "pending" : (signed && n >= 0 ? "+" : "") + n.toFixed(3);

  return (
    <section className="equations-panel" aria-label="Governing equations">
      <div className="sectionTitle divider">
        <Sigma />
        Governing equations
      </div>
      <div className="eq-arch">
        <span>{summary.architecture}</span>
        <span>
          {summary.params.toLocaleString()} weights ·{" "}
          {summary.plastic.toLocaleString()} plastic
        </span>
      </div>

      {showTelemetry && (
        <div className="td-strip">
          {summary.beta !== null && summary.beta !== undefined && (
            <div>
              <span>Blend β</span>
              <b>{summary.beta.toFixed(3)}</b>
            </div>
          )}
          {(summary.kind === "predictive" || summary.value !== null) && (
            <>
              <div>
                <span>Value V(s)</span>
                <b>{fmt(summary.value, true)}</b>
              </div>
              <div>
                <span>Step r</span>
                <b>{fmt(summary.reward, true)}</b>
              </div>
              <div>
                <span>Surprise δ</span>
                <b
                  className={
                    summary.td_error === null
                      ? ""
                      : summary.td_error >= 0
                        ? "td-pos"
                        : "td-neg"
                  }
                >
                  {fmt(summary.td_error, true)}
                </b>
              </div>
            </>
          )}
        </div>
      )}

      <div className="eq-sections">
        {equations.sections.map((section) => (
          <div className="eq-section" key={section.title}>
            <div className="eq-heading">{section.title}</div>
            {section.lines.map((line, li) => (
              <div className="eq-line" key={li}>
                {tokenizeLine(line, sortedTerms).map((seg, si) =>
                  seg.term ? (
                    <button
                      type="button"
                      key={si}
                      className={
                        "eq-sym" + (activeKey === seg.term ? " active" : "")
                      }
                      onMouseEnter={() => setHovered(seg.term!)}
                      onMouseLeave={() => setHovered(null)}
                      onFocus={() => setHovered(seg.term!)}
                      onBlur={() => setHovered(null)}
                      onClick={() =>
                        setPinned(pinned === seg.term ? null : seg.term!)
                      }
                    >
                      {formatSymbol(seg.text)}
                    </button>
                  ) : (
                    <span key={si}>{formatPlainText(seg.text)}</span>
                  ),
                )}
              </div>
            ))}
          </div>
        ))}
      </div>

      {activeKey && activeTerm ? (
        <div className="eq-callout" aria-live="polite">
          <div className="eq-callout-head">
            <span className="eq-sym active">{formatSymbol(activeKey)}</span>
            <strong>{activeTerm.name}</strong>
            <code>{activeTerm.value}</code>
          </div>
          <p>{activeTerm.meaning}</p>
        </div>
      ) : (
        <small className="eq-hint">
          Hover or click any symbol to highlight it and inspect its meaning.
        </small>
      )}

      <div className="eq-terms">
        {Object.entries(equations.terms).map(([sym, term]) => (
          <button
            type="button"
            key={sym}
            className={"eq-term-row" + (activeKey === sym ? " active" : "")}
            onMouseEnter={() => setHovered(sym)}
            onMouseLeave={() => setHovered(null)}
            onClick={() => setPinned(pinned === sym ? null : sym)}
          >
            <span className="eq-term-sym">{formatSymbol(sym)}</span>
            <span className="eq-term-body">
              <span className="eq-term-top">
                <b>{term.name}</b>
                <code>{term.value}</code>
              </span>
              <small>{term.meaning}</small>
            </span>
          </button>
        ))}
      </div>
    </section>
  );
}
