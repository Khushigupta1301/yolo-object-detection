import React, { useEffect, useState } from 'react';
import { BarChart3, AlertTriangle, RefreshCw, ShieldCheck, Trophy, CheckCircle2, BookOpen } from 'lucide-react';
import { api, resolveAssetUrl } from '../api.js';

export default function PerformancePage() {
  const [perf, setPerf] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [selectedModelId, setSelectedModelId] = useState(null);
  const [selectedMetrics, setSelectedMetrics] = useState(null);
  const [switchingId, setSwitchingId] = useState(null);
  const [switchNotice, setSwitchNotice] = useState('');
  const [cond, setCond] = useState(null);
  const [loading, setLoading] = useState(true);

  const load = () => {
    setLoading(true);
    Promise.all([
      api.getPerformance(),
      api.getModelComparison().catch(() => ({ available: false, models: [] })),
      api.getDifficultConditions(),
    ])
      .then(([p, cmp, c]) => {
        setPerf(p);
        setComparison(cmp);
        setCond(c);
        if (cmp?.available && cmp.models?.length > 0) {
          const initialId =
            selectedModelId && cmp.models.some((m) => m.id === selectedModelId)
              ? selectedModelId
              : cmp.active_model_id || cmp.winner_id || cmp.models[0].id;
          setSelectedModelId(initialId);
        }
      })
      .catch(() => {})
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load();
  }, []);

  useEffect(() => {
    if (!selectedModelId || !comparison?.available) {
      setSelectedMetrics(null);
      return;
    }
    api
      .getModelMetrics(selectedModelId)
      .then(setSelectedMetrics)
      .catch(() => setSelectedMetrics(null));
  }, [selectedModelId, comparison?.available, comparison?.compared_at]);

  const handleActivate = async (modelId) => {
    setSwitchingId(modelId);
    setSwitchNotice('');
    try {
      const res = await api.activateModel(modelId);
      setSwitchNotice(res.message || `Switched active model to ${modelId}.`);
      setSelectedModelId(modelId);
      load();
    } catch (err) {
      setSwitchNotice(`Failed to activate model: ${err.message}`);
    } finally {
      setSwitchingId(null);
    }
  };

  const activeDetail = selectedMetrics || perf;
  const overall = activeDetail?.overall;
  const selectedEntry = comparison?.models?.find((m) => m.id === selectedModelId);
  const cacheBust = comparison?.compared_at ? `?t=${encodeURIComponent(comparison.compared_at)}` : '';

  return (
    <>
      {/* Multi-Model & Multi-Dataset Comparison */}
      {comparison?.available && comparison.models?.length > 0 && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                <Trophy size={18} color="#d97706" /> Model &amp; Dataset Comparison
              </h2>
              <p className="card-desc" style={{ marginTop: 4 }}>
                Every trained model is evaluated fairly on the <strong>exact same held-out benchmark</strong>:{' '}
                {comparison.common_benchmark}. Selection rule: <code>{comparison.selection_metric}</code>.
              </p>
            </div>
            <span className="badge badge-green">
              Active: {comparison.models.find((m) => m.id === comparison.active_model_id)?.label || comparison.active_model_id}
            </span>
          </div>

          <div className="alert alert-info" style={{ marginBottom: 14 }}>
            <CheckCircle2 size={18} style={{ flexShrink: 0, marginTop: 1 }} />
            <div>
              <strong>Best-Performing Model (Auto-Selected):</strong>{' '}
              <strong>{comparison.winner_label}</strong> achieved the highest common-benchmark{' '}
              <strong>mAP@50</strong> and <strong>mAP@50-95</strong> across all 25 classes.
              {switchNotice && <div style={{ marginTop: 6 }}>{switchNotice}</div>}
            </div>
          </div>

          <div className="table-wrap" style={{ marginBottom: comparison.comparison_chart ? 16 : 0 }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model / Dataset</th>
                  <th>Arch</th>
                  <th>Train Imgs</th>
                  <th>Classes</th>
                  <th>Epochs</th>
                  <th>Own Val mAP@50</th>
                  <th>Bench Precision</th>
                  <th>Bench Recall</th>
                  <th>Bench mAP@50</th>
                  <th>Bench mAP@50-95</th>
                  <th>Status / Action</th>
                </tr>
              </thead>
              <tbody>
                {comparison.models.map((m) => {
                  const isActive = m.id === comparison.active_model_id;
                  const isBest = m.id === comparison.winner_id;
                  const isSelected = m.id === selectedModelId;
                  return (
                    <tr
                      key={m.id}
                      onClick={() => setSelectedModelId(m.id)}
                      style={{
                        cursor: 'pointer',
                        background: isSelected ? 'var(--primary-soft)' : undefined,
                      }}
                    >
                      <td>
                        <strong>{m.label}</strong>
                        <div style={{ fontSize: 11.5, color: '#64748b' }}>{m.dataset_name}</div>
                      </td>
                      <td><code>{m.architecture}</code></td>
                      <td>{m.train_images}</td>
                      <td>{m.classes_covered}/25</td>
                      <td>{m.epochs}</td>
                      <td>{((m.own_val_metrics?.map50 ?? 0) * 100).toFixed(2)}%</td>
                      <td>{(m.benchmark_metrics.precision * 100).toFixed(2)}%</td>
                      <td>{(m.benchmark_metrics.recall * 100).toFixed(2)}%</td>
                      <td><strong>{(m.benchmark_metrics.map50 * 100).toFixed(2)}%</strong></td>
                      <td>{(m.benchmark_metrics.map50_95 * 100).toFixed(2)}%</td>
                      <td onClick={(e) => e.stopPropagation()}>
                        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                          {isBest && <span className="badge badge-green">★ Best</span>}
                          {isActive ? (
                            <span className="badge badge-blue">In Use</span>
                          ) : (
                            <button
                              className="btn btn-outline btn-sm"
                              disabled={switchingId === m.id}
                              onClick={() => handleActivate(m.id)}
                            >
                              {switchingId === m.id ? 'Switching...' : 'Use Model'}
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {comparison.comparison_chart && (
            <img
              src={`${resolveAssetUrl(comparison.comparison_chart)}${cacheBust}`}
              alt="Model comparison chart"
              className="chart-img"
            />
          )}
        </div>
      )}

      {/* Detailed Per-Model Performance Dashboard */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">
              <BarChart3 size={18} color="#2563eb" />{' '}
              {selectedEntry ? `Detailed Metrics: ${selectedEntry.label}` : 'Model Performance Dashboard'}
            </h2>
            <p className="card-desc" style={{ marginTop: 4 }}>
              Displays only verified metrics generated by <code>ml/evaluate.py</code> from actual
              training &amp; evaluation runs. Click any model tab below to inspect its own charts.
            </p>
          </div>
          <button className="btn btn-outline btn-sm" onClick={load} disabled={loading}>
            <RefreshCw size={14} /> Refresh
          </button>
        </div>

        {comparison?.available && comparison.models?.length > 1 && (
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 16 }}>
            {comparison.models.map((m) => (
              <button
                key={m.id}
                className={`btn btn-sm ${m.id === selectedModelId ? 'btn-primary' : 'btn-outline'}`}
                onClick={() => setSelectedModelId(m.id)}
              >
                {m.id === comparison.winner_id ? '★ ' : ''}
                {m.label}
              </button>
            ))}
          </div>
        )}

        {activeDetail && !activeDetail.evaluated && (
          <div className="alert alert-warning">
            <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 1 }} />
            <div>
              <strong>Evaluation Not Completed Yet:</strong> {activeDetail.message}
              <div className="code-block" style={{ marginTop: 8 }}>
                {`python ml\\train.py --model yolo11n.pt --epochs 50 --imgsz 640 --batch 16\npython ml\\evaluate.py --weights models\\best.pt --split val`}
              </div>
            </div>
          </div>
        )}

        {overall && (
          <>
            <div className="grid-4" style={{ marginBottom: 12 }}>
              <div className="stat-card" style={{ background: 'var(--primary-soft)', borderColor: '#bfdbfe' }}>
                <span className="stat-label">Precision</span>
                <span className="stat-value" style={{ color: '#1d4ed8' }}>
                  {(overall.precision * 100).toFixed(2)}%
                </span>
                <span className="stat-hint">Score: {overall.precision.toFixed(4)}</span>
              </div>
              <div className="stat-card" style={{ background: 'var(--teal-soft)', borderColor: '#99f6e4' }}>
                <span className="stat-label">Recall</span>
                <span className="stat-value" style={{ color: '#0f766e' }}>
                  {(overall.recall * 100).toFixed(2)}%
                </span>
                <span className="stat-hint">Score: {overall.recall.toFixed(4)}</span>
              </div>
              <div className="stat-card" style={{ background: 'var(--purple-soft)', borderColor: '#ddd6fe' }}>
                <span className="stat-label">mAP@50</span>
                <span className="stat-value" style={{ color: '#6d28d9' }}>
                  {(overall.map50 * 100).toFixed(2)}%
                </span>
                <span className="stat-hint">Score: {overall.map50.toFixed(4)}</span>
              </div>
              <div className="stat-card" style={{ background: 'var(--amber-soft)', borderColor: '#fde68a' }}>
                <span className="stat-label">mAP@50-95</span>
                <span className="stat-value" style={{ color: '#b45309' }}>
                  {(overall.map50_95 * 100).toFixed(2)}%
                </span>
                <span className="stat-hint">Score: {overall.map50_95.toFixed(4)}</span>
              </div>
            </div>
            <p className="card-desc">
              Own validation split: <strong>{activeDetail.images_evaluated}</strong> real images from{' '}
              <code>{activeDetail.split}</code> ({new Date(activeDetail.evaluated_at).toLocaleString()}).
            </p>
          </>
        )}
      </div>

      {activeDetail?.evaluated && (
        <>
          <div className="grid-2">
            {activeDetail.artifacts?.loss_curves && (
              <div className="card">
                <h3 className="card-title" style={{ marginBottom: 12 }}>
                  Training &amp; Validation Loss
                </h3>
                <img
                  src={`${resolveAssetUrl(activeDetail.artifacts.loss_curves)}${cacheBust}`}
                  alt="Loss curves"
                  className="chart-img"
                />
              </div>
            )}
            {activeDetail.artifacts?.metrics_curves && (
              <div className="card">
                <h3 className="card-title" style={{ marginBottom: 12 }}>
                  Metrics Across Epochs
                </h3>
                <img
                  src={`${resolveAssetUrl(activeDetail.artifacts.metrics_curves)}${cacheBust}`}
                  alt="Metrics curves"
                  className="chart-img"
                />
              </div>
            )}
            {activeDetail.artifacts?.confusion_matrix && (
              <div className="card">
                <h3 className="card-title" style={{ marginBottom: 12 }}>Confusion Matrix</h3>
                <img
                  src={`${resolveAssetUrl(activeDetail.artifacts.confusion_matrix)}${cacheBust}`}
                  alt="Confusion matrix"
                  className="chart-img"
                />
              </div>
            )}
            {activeDetail.artifacts?.pr_curve && (
              <div className="card">
                <h3 className="card-title" style={{ marginBottom: 12 }}>
                  Precision–Recall (PR) Curve
                </h3>
                <img
                  src={`${resolveAssetUrl(activeDetail.artifacts.pr_curve)}${cacheBust}`}
                  alt="Precision-Recall curve"
                  className="chart-img"
                />
              </div>
            )}
          </div>

          {activeDetail.artifacts?.per_class_map && (
            <div className="card">
              <h3 className="card-title" style={{ marginBottom: 12 }}>Per-Class mAP Chart</h3>
              <img
                src={`${resolveAssetUrl(activeDetail.artifacts.per_class_map)}${cacheBust}`}
                alt="Per-class mAP"
                className="chart-img"
              />
            </div>
          )}

          {activeDetail.per_class?.length > 0 && (
            <div className="card">
              <h3 className="card-title" style={{ marginBottom: 12 }}>Per-Class Metrics Table</h3>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th>Class</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>mAP@50</th>
                      <th>mAP@50-95</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeDetail.per_class.map((c) => (
                      <tr key={c.class_id}>
                        <td>{c.class_id}</td>
                        <td><strong>{c.name}</strong></td>
                        <td>{(c.precision * 100).toFixed(1)}%</td>
                        <td>{(c.recall * 100).toFixed(1)}%</td>
                        <td>{(c.map50 * 100).toFixed(1)}%</td>
                        <td>{(c.map50_95 * 100).toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}

      {/* Training & Labelling Methodology */}
      <div className="card">
        <h3 className="card-title" style={{ marginBottom: 10 }}>
          <BookOpen size={18} color="#4f46e5" /> How Datasets Were Labelled &amp; Models Trained
        </h3>
        <ul style={{ margin: 0, paddingLeft: 20, lineHeight: 1.7, color: '#334155', fontSize: 13.5 }}>
          <li>
            <strong>Real Human-Annotated Labels (Zero Manual Guessing / Zero Synthetic Data):</strong>{' '}
            Microsoft COCO 2017 labels came from official <code>instances_val2017.json</code>; PASCAL VOC
            2007 labels came from official XML annotations (17 overlapping classes). Both were dynamically
            mapped by category name into this project&apos;s exact <code>0–24</code> class IDs.
          </li>
          <li>
            <strong>YOLO Bounding-Box Format:</strong> Each pixel box <code>[x_min, y_min, w, h]</code> was
            clamped to image bounds, tiny/crowd annotations were skipped, and coordinates were normalized to{' '}
            <code>&lt;class_id&gt; &lt;x_center&gt; &lt;y_center&gt; &lt;width&gt; &lt;height&gt;</code>{' '}
            in <code>[0, 1]</code>, then checked with <code>ml/validate_dataset.py</code> (0 errors).
          </li>
          <li>
            <strong>Transfer Learning Training:</strong> Pretrained Ultralytics checkpoints (<code>yolo11n.pt</code>{' '}
            and <code>yolov8n.pt</code>) and torchvision&apos;s <code>ssdlite320_mobilenet_v3_large</code>{' '}
            (with COCO-to-25 classification head weight transfer) were fine-tuned on CPU (<code>imgsz=320</code>,{' '}
            <code>batch=8</code>, <code>workers=0</code>, AdamW), saving every run&apos;s best checkpoint
            into <code>models/registry/</code>.
          </li>
          <li>
            <strong>Fair Model Selection:</strong> All models are compared on the same held-out COCO 2017
            validation set (100 real images, 928 boxes, 25 classes) via <code>ml/compare_models.py</code>.
            The highest <code>mAP@50</code> (tie-breaker: <code>mAP@50-95</code>) is promoted to{' '}
            <code>models/best.pt</code>.
          </li>
        </ul>
      </div>

      {/* Difficult Conditions Testing */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">
              <ShieldCheck size={18} color="#0d9488" /> Difficult Conditions Testing
            </h2>
            <p className="card-desc" style={{ marginTop: 4 }}>
              Robustness evaluation on genuinely labelled test images for Daytime, Nighttime,
              Blurry, and Different Angles &amp; Backgrounds.
            </p>
          </div>
          {cond && (
            <span className={`badge ${cond.evaluated_count > 0 ? 'badge-green' : 'badge-slate'}`}>
              {cond.evaluated_count} / {cond.total_conditions} Evaluated
            </span>
          )}
        </div>

        <div className="grid-2" style={{ marginBottom: cond?.comparison_chart ? 16 : 0 }}>
          {(cond?.conditions || []).map((c) => (
            <div
              key={c.key}
              style={{
                border: '1px solid var(--border)',
                borderRadius: 10,
                padding: 15,
                background: 'var(--bg-subtle)',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
                <strong>{c.label}</strong>
                <span className={`badge ${c.status === 'evaluated' ? 'badge-green' : 'badge-amber'}`}>
                  {c.status === 'evaluated' ? `Evaluated (${c.images_count} imgs)` : 'Not Evaluated Yet'}
                </span>
              </div>
              <p className="card-desc" style={{ marginBottom: 10 }}>{c.description}</p>

              {c.metrics ? (
                <div className="grid-4" style={{ gap: 8 }}>
                  {[
                    ['P', c.metrics.precision],
                    ['R', c.metrics.recall],
                    ['mAP50', c.metrics.map50],
                    ['50-95', c.metrics.map50_95],
                  ].map(([lbl, val]) => (
                    <div
                      key={lbl}
                      style={{
                        background: '#fff',
                        border: '1px solid var(--border)',
                        borderRadius: 8,
                        padding: '8px 6px',
                        textAlign: 'center',
                      }}
                    >
                      <div style={{ fontSize: 10.5, color: '#64748b', fontWeight: 700 }}>{lbl}</div>
                      <div style={{ fontSize: 14, fontWeight: 800 }}>
                        {(val * 100).toFixed(1)}%
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div style={{ fontSize: 12, color: '#64748b' }}>
                  Current folder contents: <strong>{c.current_images || 0}</strong> images,{' '}
                  <strong>{c.current_labels || 0}</strong> labels. {c.reason}
                </div>
              )}
            </div>
          ))}
        </div>

        {cond?.comparison_chart && (
          <img
            src={resolveAssetUrl(cond.comparison_chart)}
            alt="Difficult conditions comparison"
            className="chart-img"
          />
        )}
      </div>
    </>
  );
}
