import { useEffect, useRef, useState } from "react";
import { check, getInfo, sampleUrl, warmModel } from "./api";
import Report from "./components/Report";
import Stage from "./components/Stage";
import Ticket from "./components/Ticket";
import { productName } from "./names";
import type { Info, Result, Sample } from "./types";

type Status = "idle" | "checking" | "done" | "error";

export default function App() {
  const [info, setInfo] = useState<Info | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [activeSample, setActiveSample] = useState<string | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [slow, setSlow] = useState(false);
  const [showHeat, setShowHeat] = useState(true);
  const run = useRef(0);
  const objectUrl = useRef<string | null>(null);

  useEffect(() => {
    getInfo()
      .then((loaded) => {
        setInfo(loaded);
        if (loaded.model_connected) warmModel();
      })
      .catch((problem: Error) => setLoadError(problem.message));
  }, []);

  async function start(input: { file: File } | { sample: Sample }) {
    const id = ++run.current;
    if (objectUrl.current) URL.revokeObjectURL(objectUrl.current);
    objectUrl.current = "file" in input ? URL.createObjectURL(input.file) : null;
    setImageUrl(objectUrl.current ?? sampleUrl((input as { sample: Sample }).sample.file));
    setActiveSample("sample" in input ? input.sample.file : null);
    setStatus("checking");
    setResult(null);
    setError(null);
    setSlow(false);
    const slowTimer = window.setTimeout(() => run.current === id && setSlow(true), 4000);
    try {
      const answer = await check("file" in input ? { file: input.file } : { sample: input.sample.file });
      if (run.current !== id) return;
      setResult(answer);
      setShowHeat(answer.defective);
      setStatus("done");
    } catch (problem) {
      if (run.current !== id) return;
      setError(problem instanceof Error ? problem.message : "Something went wrong.");
      setStatus("error");
    } finally {
      window.clearTimeout(slowTimer);
    }
  }

  function onFile(file: File) {
    const limit = info?.limits.max_upload_mb ?? 8;
    if (file.size > limit * 1024 * 1024) {
      setError(`That photo is larger than ${limit} MB. Use a smaller one.`);
      setStatus("error");
      return;
    }
    void start({ file });
  }

  const connected = info?.model_connected ?? false;
  const checking = status === "checking";
  const products = info?.report ? Object.keys(info.report.per_category).sort().map(productName) : [];

  return (
    <div className="page">
      <header className="masthead">
        <nav className="masthead-links" aria-label="Project links">
          <a href="../">Gagandeep Raju's portfolio</a>
          <a href="https://github.com/GagandeepRaju/defect-detection-sagemaker">Source on GitHub</a>
        </nav>
        <h1>Is this product defective?</h1>
        <p className="intro">
          Give the model a product photo. It answers good or defective and shows which part of the photo
          made it suspicious. The model is an EfficientNet fine-tuned in TensorFlow and served from an
          Amazon SageMaker endpoint.
        </p>
      </header>

      {loadError && <p className="notice is-problem">{loadError}</p>}
      {info && !connected && (
        <p className="notice">
          The model isn't connected yet. It is being trained and deployed to SageMaker, so checks are
          switched off for now.
        </p>
      )}

      <main>
        <div className="bench">
          <Stage
            imageUrl={imageUrl}
            heatmap={status === "done" && result ? result.heatmap : null}
            showHeat={showHeat}
            checking={checking}
            disabled={!connected || checking}
            onFile={onFile}
          />
          <Ticket
            status={status}
            result={result}
            error={error}
            slow={slow}
            threshold={info?.threshold ?? 0.5}
            showHeat={showHeat}
            onShowHeat={setShowHeat}
          />
        </div>

        {info && info.samples.length > 0 && (
          <section className="tray">
            <h2>Samples from the test set</h2>
            <p>
              The model never saw these during training. Each one has an inspector's label, which is revealed
              after the check.
            </p>
            <ul>
              {info.samples.map((sample) => (
                <li key={sample.file}>
                  <button
                    type="button"
                    className={`sample${activeSample === sample.file ? " is-active" : ""}`}
                    disabled={!connected || checking}
                    onClick={() => void start({ sample })}
                  >
                    <img src={sampleUrl(sample.file)} alt="" loading="lazy" />
                    <span>{productName(sample.category)}</span>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}

        {products.length > 0 && (
          <p className="scope">
            The model only knows the {products.length} products it was trained on: {products.join(", ")}. A
            photo of anything else still gets a score, but the score won't mean much.
          </p>
        )}

        {info?.report && <Report report={info.report} />}
      </main>

      <footer className="credits">
        <p>
          Training photos and samples come from the{" "}
          <a href="https://registry.opendata.aws/visa/">Visual Anomaly (VisA) dataset</a> by Amazon Science,
          licensed CC BY 4.0. Photos you upload are sent to the model and not stored.
        </p>
      </footer>
    </div>
  );
}
