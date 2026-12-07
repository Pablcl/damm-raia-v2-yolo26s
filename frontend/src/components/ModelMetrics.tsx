import {
  ArrowDownToLine,
  Loader2,
  RefreshCw,
  TriangleAlert,
} from "lucide-react";
import { useEffect, useState } from "react";
import { request } from "../api";

type Scores = {
  precision: number;
  recall: number;
  f1: number;
  tp: number;
  fp: number;
  fn: number;
};
type Training = {
  id: string;
  title: string;
  version: string;
  trained_at: string;
  date_note: string;
  epochs_completed: number;
  epochs_requested: number;
  best_epoch: number;
  imgsz: number;
  batch: number;
  optimizer: string;
  learning_rate: number;
  base: string;
  status: string;
  status_note: string;
  split_counts: { train: number; val: number; test: number };
  approved_images: number;
};
type HistoryEntry = {
  id: string;
  title: string;
  kind: string;
  evaluated_at: string;
  model_version: string;
  training_id: string | null;
  image_count: number;
  precision: number;
  recall: number;
  f1: number;
  map50: number | null;
  map50_95: number | null;
  protocol: string;
};
type History = {
  latest_id: string | null;
  trainings: Training[];
  evaluations: HistoryEntry[];
};
type Evaluation = {
  available: boolean;
  matches_active?: boolean;
  is_latest?: boolean;
  selected_id?: string;
  message?: string;
  report?: {
    evaluated_at: string;
    title?: string;
    kind?: string;
    date_note?: string;
    training_id?: string;
    model: {
      version: string;
      name?: string;
      path: string;
      imgsz: number;
      secondary_imgsz: number | null;
    };
    images: Scores & {
      map50: number | null;
      map50_95: number | null;
      image_count: number;
      box_count: number;
      negative_images: number;
      confidence: number;
      iou_match: number;
      ap_min_confidence: number;
      ap_note: string;
      per_class: (Scores & { name: string; expected: number })[];
    };
    video_scene_count: number;
    videos: {
      filename: string;
      result: string;
      matched_events: number;
      missed_placements: number;
      missed_removals: number;
      extra_events: number;
      possible_double_counts: number;
      total_absolute_count_error: number;
      false_alerts: number;
      tolerance_seconds: number;
    }[];
    limitations: string[];
  };
};
const pct = (n: number) =>
  new Intl.NumberFormat("es-ES", {
    style: "percent",
    maximumFractionDigits: 1,
  }).format(n);
export function ModelMetrics() {
  const [data, setData] = useState<Evaluation>();
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [selectedId, setSelectedId] = useState("");
  const [history, setHistory] = useState<History>();
  const [loading, setLoading] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    request<History>("/model/metrics/history", { signal: controller.signal })
      .then(setHistory)
      .catch((e) => {
        if (!controller.signal.aborted) setError(e.message);
      });
    return () => controller.abort();
  }, [attempt]);
  useEffect(() => {
    const controller = new AbortController();
    setError("");
    setLoading(true);
    request<Evaluation>(
      "/model/metrics" +
        (selectedId ? "?evaluation=" + encodeURIComponent(selectedId) : ""),
      { signal: controller.signal },
    )
      .then((result) => {
        setData(result);
        setLoading(false);
      })
      .catch((e) => {
        if (!controller.signal.aborted) setError(e.message);
      });
    return () => controller.abort();
  }, [attempt, selectedId]);
  if (error)
    return (
      <div className="error-banner" role="alert">
        <TriangleAlert size={18} />
        <span>{error}</span>
        <button
          className="button secondary"
          onClick={() => setAttempt(attempt + 1)}
        >
          <RefreshCw size={15} />
          Volver a cargar
        </button>
      </div>
    );
  if (!data || !history)
    return (
      <div className="evaluation-loading" role="status">
        <Loader2 size={20} className="spin" />
        Cargando métricas…
      </div>
    );
  if (!data.available || !data.report)
    return (
      <div className="evaluation-empty">
        <h2>Sin evaluación guardada</h2>
        <p>{data.message}</p>
      </div>
    );
  const r = data.report;
  const m = r.images;
  const training = history.trainings.find((t) => t.id === r.training_id);
  const evaluationTitle = (entry: (typeof history.evaluations)[number]) =>
    entry.id === history.latest_id
      ? entry.title
      : entry.title.replace("configuración actual", "configuración histórica");
  const historyRows = [...history.evaluations].sort(
    (a, b) => Date.parse(b.evaluated_at) - Date.parse(a.evaluated_at),
  );
  const shortDate = (date: string) =>
    new Intl.DateTimeFormat("es-ES", {
      dateStyle: "medium",
      timeZone: "Europe/Madrid",
    }).format(new Date(date));
  const reportLink =
    "/api/model/metrics/report" +
    (data.selected_id
      ? "?evaluation=" + encodeURIComponent(data.selected_id)
      : "");
  const date = new Intl.DateTimeFormat("es-ES", {
    dateStyle: "medium",
    timeStyle: "short",
    timeZone: "Europe/Madrid",
  }).format(new Date(r.evaluated_at));
  return (
    <div className="evaluation-page" aria-busy={loading}>
      <div className="evaluation-picker">
        <label htmlFor="evaluation-select">Evaluación que estás viendo</label>
        <select
          id="evaluation-select"
          value={selectedId}
          onChange={(e) => setSelectedId(e.target.value)}
        >
          <option value="">Último test guardado</option>
          {historyRows
            .filter((e) => e.id !== history.latest_id)
            .map((e) => (
              <option key={e.id} value={e.id}>
                {evaluationTitle(e)} · {shortDate(e.evaluated_at)}
              </option>
            ))}
        </select>
        <p>
          Seleccionar un resultado no cambia el modelo de la aplicación. Los
          mismos pesos pueden tener varios tests con ajustes distintos.
        </p>
        {loading && <span role="status">Cargando evaluación…</span>}
      </div>
      <div className="evaluation-meta">
        <div>
          <span
            className={`status ${data.matches_active ? "status-success" : data.is_latest ? "status-amber" : "status-muted"}`}
          >
            {data.is_latest
              ? data.matches_active
                ? "Último test · configuración actual"
                : "Último test · configuración cambiada"
              : "Evaluación histórica"}
          </span>
          <p>
            {r.model.name ?? (r.model.path.replaceAll("\\", "/") === "models/best_v1.pt" ? "YOLO11n" : r.model.version)} · Fecha: {date}
          </p>
        </div>
        <a className="button secondary" href={reportLink} download>
          <ArrowDownToLine size={16} />
          Descargar resultados
        </a>
      </div>
      {!data.matches_active && data.is_latest && (
        <div className="evaluation-warning" role="status">
          <TriangleAlert size={18} />
          <p>
            El modelo o la configuración han cambiado. Estos resultados
            corresponden al test guardado, no a la configuración actual.
          </p>
        </div>
      )}
      {r.date_note && <p className="evaluation-caption">{r.date_note}</p>}
      {training && (
        <div className="evaluation-training-summary">
          <strong>{training.title}</strong>
          <span>
            {training.split_counts.train} imágenes de entrenamiento ·{" "}
            {training.split_counts.val} de validación ·{" "}
            {training.split_counts.test ?? 0} de test
          </span>
          <span>
            {training.epochs_completed} épocas realizadas · mejor época:{" "}
            {training.best_epoch}
          </span>
        </div>
      )}
      <section aria-labelledby="detection-metrics-title">
        <div className="evaluation-section-title">
          <h2 id="detection-metrics-title">Detección en imágenes</h2>
          <span>
            {m.image_count} imágenes · {m.box_count} cajas etiquetadas
          </span>
        </div>
        <div className="evaluation-cards">
          {[
            ["Precisión", m.precision, "Detecciones que fueron correctas"],
            ["Recall", m.recall, "Cajas reales que encontró"],
            ["F1", m.f1, "Combina precisión y recall"],
            ["mAP50", m.map50, "Producto y rectángulo, con IoU del 50 %"],
            ["mAP50-95", m.map50_95, "Rectángulos evaluados con más exigencia"],
          ].map(([name, value, note]) => (
            <article className="evaluation-card" key={String(name)}>
              <h3>{name}</h3>
              <strong>{value == null ? "—" : pct(Number(value))}</strong>
              <p>{note}</p>
            </article>
          ))}
        </div>
        <div className="evaluation-counts">
          <span>
            <b>{m.tp}</b> detecciones correctas
          </span>
          <span>
            <b>{m.fp}</b> detecciones extra
          </span>
          <span>
            <b>{m.fn}</b>{" "}
            {m.fn === 1 ? "caja sin detectar" : "cajas sin detectar"}
          </span>
        </div>
        <p className="evaluation-caption">
          Precisión, recall y F1: confianza mínima {pct(m.confidence)} e IoU
          mínima {pct(m.iou_match)}. La IoU mide cuánto coinciden el rectángulo
          detectado y el etiquetado.
        </p>
        <div className="evaluation-table-wrap">
          <table className="evaluation-table">
            <caption>Resultados por producto</caption>
            <thead>
              <tr>
                <th>Producto</th>
                <th>Cajas etiquetadas</th>
                <th>Correctas</th>
                <th>Extra</th>
                <th>Sin detectar</th>
                <th>Precisión</th>
                <th>Recall</th>
                <th>F1</th>
              </tr>
            </thead>
            <tbody>
              {m.per_class.map((c) => (
                <tr key={c.name}>
                  <th scope="row">{c.name}</th>
                  <td>{c.expected}</td>
                  <td>{c.tp}</td>
                  <td>{c.fp}</td>
                  <td>{c.fn}</td>
                  <td>{pct(c.precision)}</td>
                  <td>{pct(c.recall)}</td>
                  <td>{pct(c.f1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      {r.videos.length > 0 && (
        <section aria-labelledby="video-metrics-title">
          <div className="evaluation-section-title">
            <h2 id="video-metrics-title">Conteo en vídeo</h2>
            <span>
              {r.videos.length} archivos · {r.video_scene_count} escena
            </span>
          </div>
          <p className="evaluation-caption">
            El original y su recorte son el mismo caso. Estas pruebas comprueban
            colocaciones y retiradas; no miden la fiabilidad en otros almacenes.
          </p>
          <div className="evaluation-videos">
            {r.videos.map((v) => (
              <article className="evaluation-video" key={v.filename}>
                <div>
                  <h3>
                    {v.filename.includes("_recortado")
                      ? "Vídeo recortado"
                      : "Vídeo original"}
                  </h3>
                  <span
                    className={`status ${v.result === "Correcto" ? "status-success" : "status-amber"}`}
                  >
                    {v.result}
                  </span>
                </div>
                <dl>
                  <div>
                    <dt>Movimientos acertados</dt>
                    <dd>{v.matched_events}</dd>
                  </div>
                  <div>
                    <dt>Colocaciones perdidas</dt>
                    <dd>{v.missed_placements}</dd>
                  </div>
                  <div>
                    <dt>Retiradas perdidas</dt>
                    <dd>{v.missed_removals}</dd>
                  </div>
                  <div>
                    <dt>Colocaciones o retiradas extra</dt>
                    <dd>{v.extra_events}</dd>
                  </div>
                  <div>
                    <dt>Posibles dobles conteos</dt>
                    <dd>{v.possible_double_counts}</dd>
                  </div>
                  <div>
                    <dt>Error final de cantidades</dt>
                    <dd>{v.total_absolute_count_error}</dd>
                  </div>
                  <div>
                    <dt>Avisos sin justificar</dt>
                    <dd>{v.false_alerts}</dd>
                  </div>
                </dl>
                <p>
                  Tiempos aproximados: tolerancia de{" "}
                  {v.tolerance_seconds.toLocaleString("es-ES")} s al comparar
                  los eventos.
                </p>
              </article>
            ))}
          </div>
        </section>
      )}
      <section
        className="evaluation-limits"
        aria-labelledby="evaluation-limits-title"
      >
        <h2 id="evaluation-limits-title">Qué falta comprobar</h2>
        <ul>
          {r.limitations.map((text) => (
            <li key={text}>{text}</li>
          ))}
        </ul>
      </section>
      <section className="evaluation-history">
        <div className="evaluation-section-title">
          <h2>Historial de evaluaciones</h2>
          <span>{history.evaluations.length} resultados guardados</span>
        </div>
        <p className="evaluation-caption">
          Cada fila es una evaluación, no necesariamente un entrenamiento nuevo.
          Las pruebas sin mAP calculada muestran un guion. Compara las condiciones del
          test antes de comparar las cifras.
        </p>
        <div className="evaluation-table-wrap">
          <table className="evaluation-table">
            <thead>
              <tr>
                <th>Evaluación</th>
                <th>Fecha</th>
                <th>Imágenes</th>
                <th>Precisión</th>
                <th>Recall</th>
                <th>F1</th>
                <th>mAP50</th>
                <th>mAP50-95</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {historyRows.map((e) => (
                <tr
                  key={e.id}
                  className={
                    data.selected_id === e.id ||
                    (!selectedId && e.id === history.latest_id)
                      ? "evaluation-selected-row"
                      : ""
                  }
                >
                  <th scope="row">{evaluationTitle(e)}</th>
                  <td>{shortDate(e.evaluated_at)}</td>
                  <td>{e.image_count}</td>
                  <td>{pct(e.precision)}</td>
                  <td>{pct(e.recall)}</td>
                  <td>{pct(e.f1)}</td>
                  <td>{e.map50 == null ? "—" : pct(e.map50)}</td>
                  <td>{e.map50_95 == null ? "—" : pct(e.map50_95)}</td>
                  <td>
                    <button
                      className="inline-link"
                      aria-label={`Ver ${evaluationTitle(e)}`}
                      onClick={() => {
                        setSelectedId(e.id === history.latest_id ? "" : e.id);
                        window.scrollTo({ top: 0, behavior: "smooth" });
                      }}
                    >
                      Ver
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <section>
        <div className="evaluation-section-title">
          <h2>Entrenamientos</h2>
          <span>{history.trainings.length} entrenamientos guardados</span>
        </div>
        <div className="evaluation-table-wrap">
          <table className="evaluation-table">
            <thead>
              <tr>
                <th>Modelo</th>
                <th>Fecha del checkpoint</th>
                <th>Entrenamiento</th>
                <th>Validación</th>
                <th>Test</th>
                <th>Épocas</th>
                <th>Mejor época</th>
                <th>Estado</th>
              </tr>
            </thead>
            <tbody>
              {history.trainings.map((t) => (
                <tr key={t.id}>
                  <th scope="row">{t.title}</th>
                  <td>{shortDate(t.trained_at)}</td>
                  <td>{t.split_counts.train} imágenes</td>
                  <td>{t.split_counts.val}</td>
                  <td>{t.split_counts.test}</td>
                  <td>
                    {t.epochs_completed} / {t.epochs_requested}
                  </td>
                  <td>{t.best_epoch}</td>
                  <td>
                    {t.status === "active"
                      ? "Modelo activo"
                      : t.status === "rejected"
                        ? "No activado"
                        : t.status === "previous"
                          ? "Versión anterior"
                          : "Candidato"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <details className="evaluation-details">
          <summary>Ajustes y decisiones de entrenamiento</summary>
          {history.trainings.map((t) => (
            <div key={t.id}>
              <p>
                <strong>{t.title}</strong> · {t.status_note}
              </p>
              <p>
                Base: {t.base.split(/[\\/]/).pop()} · resolución {t.imgsz} px ·
                lote {t.batch} · {t.optimizer} · aprendizaje {t.learning_rate}.
              </p>
              <p>{t.date_note}</p>
            </div>
          ))}
        </details>
      </section>
      <details className="evaluation-details">
        <summary>Datos del test</summary>
        <p>
          Entrada principal: {r.model.imgsz} px. Segunda comprobación:{" "}
          {r.model.secondary_imgsz
            ? `${r.model.secondary_imgsz} px`
            : "no utilizada"}
          . Conjunto: test.
        </p>
        <p>
          {m.ap_note} El color y la memoria de colocaciones se comprueban en
          vídeo, no en estas métricas de imágenes.
        </p>
        <p>
          Esta página lee resultados guardados. No inicia entrenamiento ni
          ejecuta un test al abrirla.
        </p>
      </details>
    </div>
  );
}
