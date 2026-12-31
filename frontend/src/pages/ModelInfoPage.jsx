import React from 'react';
import { Cpu, Terminal, PlayCircle, RefreshCw, Sparkles } from 'lucide-react';

export default function ModelInfoPage({
  modelStatus,
  busy,
  onLoadPreview,
  onLoadWorld,
  onReloadCustom,
}) {
  const meta = modelStatus?.metadata;
  const architectures = modelStatus?.supported_architectures || [
    { id: 'yolo11n.pt', name: 'YOLO11 Nano', note: 'Recommended default — highest mAP@50 (44.04%) & fastest.' },
    { id: 'yolov8n.pt', name: 'YOLOv8 Nano', note: 'Classic lightweight YOLO baseline (40.38% mAP@50).' },
    { id: 'ssdlite320_mobilenet_v3_large', name: 'SSD MobileNetV3-Large', note: 'Non-YOLO single-shot detector trained on COCO25 (switchable in Performance).' },
    { id: 'yolo11s.pt', name: 'YOLO11 Small', note: 'Higher capacity, moderate compute.' },
  ];

  return (
    <>
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <Cpu size={18} color="#2563eb" /> Active Model Status
          </h2>
          <button className="btn btn-outline btn-sm" onClick={onReloadCustom} disabled={busy}>
            <RefreshCw size={14} /> Check models/best.pt
          </button>
        </div>

        <div className="grid-3">
          <div className="stat-card" style={{ background: 'var(--bg-subtle)', boxShadow: 'none' }}>
            <span className="stat-label">Mode</span>
            <span className="stat-value" style={{ fontSize: 18 }}>
              {modelStatus?.model_mode === 'custom_trained'
                ? 'Custom Trained'
                : modelStatus?.model_mode === 'yolo_world'
                  ? 'YOLO-World'
                  : modelStatus?.model_mode === 'pretrained_preview'
                    ? 'Pretrained Preview'
                    : 'Not Trained Yet'}
            </span>
            <span className="stat-hint">{modelStatus?.model_name || 'Checking backend...'}</span>
          </div>
          <div className="stat-card" style={{ background: 'var(--bg-subtle)', boxShadow: 'none' }}>
            <span className="stat-label">Compute Device</span>
            <span className="stat-value" style={{ fontSize: 18 }}>
              {modelStatus?.device || '—'}
            </span>
            <span className="stat-hint">Auto-detected by PyTorch</span>
          </div>
          <div className="stat-card" style={{ background: 'var(--bg-subtle)', boxShadow: 'none' }}>
            <span className="stat-label">Output Classes</span>
            <span className="stat-value" style={{ fontSize: 18 }}>
              {modelStatus?.num_classes || 25} Categories
            </span>
            <span className="stat-hint">
              {modelStatus?.model_mode === 'yolo_world'
                ? 'Editable open-vocabulary list'
                : 'Exact COCO 2017 subset mapping'}
            </span>
          </div>
        </div>

        {meta && (
          <div style={{ marginTop: 18 }}>
            <h3 className="card-title" style={{ marginBottom: 10, fontSize: 14 }}>
              Real Custom Training Metadata
            </h3>
            <div className="table-wrap">
              <table className="data-table">
                <tbody>
                  <tr>
                    <th>Base Checkpoint</th>
                    <td><code>{meta.base_model}</code></td>
                    <th>Epochs Requested</th>
                    <td>{meta.epochs_requested}</td>
                  </tr>
                  <tr>
                    <th>Image Size</th>
                    <td>{meta.imgsz} × {meta.imgsz}</td>
                    <th>Batch Size</th>
                    <td>{meta.batch_size}</td>
                  </tr>
                  <tr>
                    <th>Learning Rate</th>
                    <td>{meta.learning_rate}</td>
                    <th>Training Device</th>
                    <td>{meta.device_used}</td>
                  </tr>
                  <tr>
                    <th>Dataset Counts</th>
                    <td>
                      Train {meta.dataset_counts?.train} / Val {meta.dataset_counts?.val} / Test{' '}
                      {meta.dataset_counts?.test}
                    </td>
                    <th>Finished At</th>
                    <td>{new Date(meta.finished_at).toLocaleString()}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {!modelStatus?.onnx_only && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              <Sparkles size={18} color="#7c3aed" /> YOLO-World (Open-Vocabulary — No Training Needed)
            </h3>
            <button
              className="btn btn-primary btn-sm"
              disabled={busy}
              onClick={() => onLoadWorld && onLoadWorld('yolov8s-worldv2.pt')}
            >
              <Sparkles size={14} /> {busy ? 'Loading...' : 'Load YOLO-World'}
            </button>
          </div>
          <p className="card-desc">
            Standard COCO 2017 models cannot recognize objects like <strong>Helicopter</strong>,{' '}
            <strong>Aircraft</strong>, <strong>Drone</strong>, or <strong>Pen</strong>. YOLO-World
            lets you detect those and any custom comma-separated category name immediately in Image,
            Video, and Live Webcam detection.
          </p>
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Supported YOLOv8 / YOLO11 Architectures</h3>
        </div>
        <p className="card-desc" style={{ marginBottom: 12 }}>
          You can train with any of these checkpoints. If you have not trained yet, you can also
          explicitly load an official pretrained checkpoint in <strong>Preview Mode</strong> (filtered
          to your 25 classes) just to test the web UI before training completes.
        </p>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Checkpoint</th>
                <th>Architecture</th>
                <th>Notes</th>
                <th>UI Preview</th>
              </tr>
            </thead>
            <tbody>
              {architectures.map((arch) => (
                <tr key={arch.id}>
                  <td><code>{arch.id}</code></td>
                  <td><strong>{arch.name}</strong></td>
                  <td>{arch.note}</td>
                  <td>
                    <button
                      className="btn btn-outline btn-sm"
                      disabled={busy}
                      onClick={() => onLoadPreview(arch.id)}
                    >
                      <PlayCircle size={14} /> Load Preview
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">
            <Terminal size={18} color="#2563eb" /> Training & Evaluation Commands (Windows PowerShell)
          </h3>
        </div>
        <div className="code-block">
{`# 1. Validate your real 25-class YOLO dataset
python ml\\validate_dataset.py --data configs\\data.yaml

# 2. Train YOLO11n (recommended default)
python ml\\train.py --model yolo11n.pt --epochs 50 --imgsz 640 --batch 16

#    (Or train YOLOv8n)
python ml\\train.py --model yolov8n.pt --epochs 50 --imgsz 640 --batch 16

# 3. Evaluate the trained model and generate all Matplotlib graphs
python ml\\evaluate.py --weights models\\best.pt --split val

# 4. Evaluate genuinely labelled difficult conditions (day/night/blur/angles)
python ml\\evaluate_conditions.py --weights models\\best.pt`}
        </div>
      </div>
    </>
  );
}
