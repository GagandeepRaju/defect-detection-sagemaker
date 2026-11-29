import type { Result } from "../types";

interface Props {
  status: "idle" | "checking" | "done" | "error";
  result: Result | null;
  error: string | null;
  slow: boolean;
  threshold: number;
  showHeat: boolean;
  onShowHeat: (show: boolean) => void;
}

/** The inspection ticket: verdict, where the score sits against the threshold, and the heatmap switch. */
export default function Ticket({ status, result, error, slow, threshold, showHeat, onShowHeat }: Props) {
  const score = status === "done" && result ? result.probability : null;
  const verdict = score == null ? null : result!.defective ? "defective" : "good";

  return (
    <section className={`ticket${verdict ? ` is-${verdict}` : ""}`} aria-live="polite">
      <h2 className="ticket-heading">Inspection result</h2>

      {status === "idle" && <p className="ticket-wait">No product checked yet.</p>}

      {status === "checking" && (
        <p className="ticket-wait">
          {slow
            ? "Waking the model. The first check after a quiet spell can take up to a minute."
            : "Checking the photo…"}
        </p>
      )}

      {status === "error" && <p className="ticket-error">{error}</p>}

      {verdict && result && (
        <>
          <p className="verdict">{verdict === "defective" ? "Defective" : "Good"}</p>
          <p className="ticket-line">
            The model scored this photo <strong>{result.probability.toFixed(2)}</strong>. Anything at{" "}
            {threshold.toFixed(2)} or above is flagged.
          </p>
        </>
      )}

      <div className="gauge" role="img" aria-label={gaugeLabel(score, threshold)}>
        <div className="gauge-track">
          <div className="gauge-flagged" style={{ left: `${threshold * 100}%` }} />
          {score != null && <div className="gauge-needle" style={{ left: `${score * 100}%` }} />}
        </div>
        <div className="gauge-scale" aria-hidden="true">
          <span>0</span>
          <span className="gauge-threshold" style={{ left: `${Math.min(74, Math.max(26, threshold * 100))}%` }}>
            flagged from {threshold.toFixed(2)}
          </span>
          <span>1</span>
        </div>
      </div>

      {verdict && result && (
        <>
          {result.truth && (
            <p className="ticket-line">
              An inspector labelled this sample <strong>{result.truth}</strong>.{" "}
              {result.truth === verdict ? "The model agrees." : "The model got this one wrong."}
            </p>
          )}
          <label className="switch">
            <input type="checkbox" checked={showHeat} onChange={(event) => onShowHeat(event.target.checked)} />
            <span>Show where the model looked</span>
          </label>
          <p className="ticket-note">
            {verdict === "defective"
              ? "Warm patches mark the regions that pushed the score up."
              : "Nothing pushed the score past the threshold. The map shows the regions it weighed most."}
          </p>
          <p className="ticket-note">Answered in {(result.model_ms / 1000).toFixed(1)} s by the SageMaker endpoint.</p>
        </>
      )}
    </section>
  );
}

function gaugeLabel(score: number | null, threshold: number): string {
  return score == null
    ? `Score gauge from 0 to 1. Products are flagged from ${threshold.toFixed(2)}.`
    : `Score ${score.toFixed(2)} on a scale from 0 to 1. Products are flagged from ${threshold.toFixed(2)}.`;
}
