import { percent, productName } from "../names";
import type { Report as ReportData } from "../types";

/** How the model did on photos it never saw during training. */
export default function Report({ report }: { report: ReportData }) {
  const { confusion } = report.test;
  const defective = confusion.defective_as_defective + confusion.defective_as_good;
  const good = confusion.good_as_good + confusion.good_as_defective;
  const categories = Object.entries(report.per_category).sort(([a], [b]) => a.localeCompare(b));

  return (
    <section className="report">
      <h2>How good is it?</h2>
      <p className="report-lead">
        The model was tested once on {report.images.test.toLocaleString()} photos it never saw during training.
        Of {defective.toLocaleString()} defective products it caught{" "}
        {confusion.defective_as_defective.toLocaleString()}, and it wrongly flagged{" "}
        {confusion.good_as_defective.toLocaleString()} of {good.toLocaleString()} good ones.
      </p>

      <dl className="figures">
        <div>
          <dt>Defects caught</dt>
          <dd>{percent(report.test.defect_recall)}</dd>
        </div>
        <div>
          <dt>Flags that were right</dt>
          <dd>{percent(report.test.defect_precision)}</dd>
        </div>
        <div>
          <dt>Photos judged correctly</dt>
          <dd>{percent(report.test.accuracy)}</dd>
        </div>
        <div>
          <dt>ROC AUC</dt>
          <dd>{report.test.auc == null ? "n/a" : report.test.auc.toFixed(3)}</dd>
        </div>
      </dl>

      <div className="report-tables">
        <table>
          <caption>Test photos by outcome</caption>
          <thead>
            <tr>
              <th scope="col">Actually</th>
              <th scope="col" className="number">
                Model said good
              </th>
              <th scope="col" className="number">
                Model said defective
              </th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Good</th>
              <td className="number">{confusion.good_as_good.toLocaleString()}</td>
              <td className="number is-miss">{confusion.good_as_defective.toLocaleString()}</td>
            </tr>
            <tr>
              <th scope="row">Defective</th>
              <td className="number is-miss">{confusion.defective_as_good.toLocaleString()}</td>
              <td className="number">{confusion.defective_as_defective.toLocaleString()}</td>
            </tr>
          </tbody>
        </table>

        <table>
          <caption>By product</caption>
          <thead>
            <tr>
              <th scope="col">Product</th>
              <th scope="col" className="number">
                Defects caught
              </th>
              <th scope="col" className="number">
                ROC AUC
              </th>
            </tr>
          </thead>
          <tbody>
            {categories.map(([category, score]) => (
              <tr key={category}>
                <th scope="row">{productName(category)}</th>
                <td className="number">{percent(score.defect_recall)}</td>
                <td className="number">{score.auc == null ? "n/a" : score.auc.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <p className="report-method">
        {report.model}. Trained in TensorFlow on {report.images.train.toLocaleString()} photos at{" "}
        {report.image_size}×{report.image_size} pixels, with {report.images.val.toLocaleString()} more used to
        pick the best epoch and the threshold.
      </p>
    </section>
  );
}
