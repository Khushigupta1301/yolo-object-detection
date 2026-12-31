import React, { useEffect, useState } from 'react';
import { Image as ImageIcon, Video, Camera, BarChart3, ArrowRight, Layers } from 'lucide-react';
import { api } from '../api.js';

export default function OverviewPage({ classesData, onNavigate }) {
  const [overview, setOverview] = useState(null);

  useEffect(() => {
    api.getOverview().then(setOverview).catch(() => {});
  }, []);

  const colorMap = {};
  (classesData.classes || []).forEach((c) => {
    colorMap[c.name] = c.color;
  });

  const ds = overview?.dataset_summary;
  const metrics = overview?.overall_metrics;
  const hist = overview?.history_counts;

  return (
    <>
      <section className="hero-card">
        <span className="hero-badge">Academic Deep Learning Project</span>
        <h1 className="hero-title">Multi-Class Object Detection (YOLO11 / YOLOv8 / SSD MobileNetV3)</h1>
        <p className="hero-text">
          An end-to-end computer vision system trained and compared across <strong>5 real models</strong>{' '}
          (YOLO11n, YOLOv8n, and SSD MobileNetV3-Large on Microsoft COCO 2017 &amp; PASCAL VOC 2007).
          Detect objects on built-in test photos, uploaded images/videos, or live webcam streams—with
          automatic selection of the best-performing model.
        </p>
        <div className="hero-actions">
          <button className="btn btn-white" onClick={() => onNavigate('image')}>
            <ImageIcon size={16} /> Try Image Detection
          </button>
          <button className="btn btn-teal" onClick={() => onNavigate('webcam')}>
            <Camera size={16} /> Open Live Webcam
          </button>
          <button className="btn btn-outline" onClick={() => onNavigate('performance')}>
            <BarChart3 size={16} /> View Metrics
          </button>
        </div>
      </section>

      <div className="grid-4">
        <div className="stat-card">
          <span className="stat-label">Target Classes</span>
          <span className="stat-value">25</span>
          <span className="stat-hint">Derived from COCO 2017</span>
        </div>
        <div className="stat-card">
          <span className="stat-label">Dataset Images</span>
          <span className="stat-value">
            {ds ? ds.total_images.toLocaleString() : '—'}
          </span>
          <span className="stat-hint">
            {ds?.dataset_present
              ? `Train ${ds.splits.train} • Val ${ds.splits.val} • Test ${ds.splits.test}`
              : 'Add real dataset to datasets/coco25/'}
          </span>
        </div>
        <div className="stat-card">
          <span className="stat-label">Model mAP@50</span>
          <span className="stat-value">
            {metrics ? `${(metrics.map50 * 100).toFixed(1)}%` : 'N/A'}
          </span>
          <span className="stat-hint">
            {metrics ? 'From real evaluation run' : 'Run evaluate.py after training'}
          </span>
        </div>
        <div className="stat-card">
          <span className="stat-label">Saved Detections</span>
          <span className="stat-value">{hist ? hist.total : '—'}</span>
          <span className="stat-hint">
            {hist
              ? `${hist.images} images • ${hist.videos} videos • ${hist.webcams || 0} webcam`
              : 'SQLite persistent history'}
          </span>
        </div>
      </div>

      <section className="card">
        <div className="card-header">
          <h2 className="card-title">
            <Layers size={18} color="#2563eb" /> System Pipeline
          </h2>
        </div>
        <div className="pipeline">
          {[
            {
              n: '1',
              title: 'COCO 2017 Dataset',
              text: 'Filter real COCO annotations to 25 classes and convert bounding boxes to YOLO format.',
            },
            {
              n: '2',
              title: 'YOLO Training',
              text: 'Train YOLOv8 or YOLO11 with PyTorch on train/val splits and save models/best.pt.',
            },
            {
              n: '3',
              title: 'Honest Evaluation',
              text: 'Measure Precision, Recall, mAP@50, mAP@50-95, confusion matrix, PR curve & difficult conditions.',
            },
            {
              n: '4',
              title: 'Interactive Web App',
              text: 'Run real-time detection on images, videos, and webcam via FastAPI + React.js.',
            },
          ].map((step) => (
            <div key={step.n} className="pipeline-step">
              <div className="pipeline-num">{step.n}</div>
              <strong style={{ fontSize: 13.5 }}>{step.title}</strong>
              <p className="card-desc">{step.text}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Supported 25 Object Categories</h2>
          <button className="btn btn-outline btn-sm" onClick={() => onNavigate('dataset')}>
            Explore Dataset <ArrowRight size={14} />
          </button>
        </div>
        <div className="grid-2">
          {Object.entries(classesData.categories || {}).map(([groupName, names]) => (
            <div
              key={groupName}
              style={{
                border: '1px solid var(--border)',
                borderRadius: 10,
                padding: 14,
                background: 'var(--bg-subtle)',
              }}
            >
              <div style={{ fontSize: 12.5, fontWeight: 700, marginBottom: 10, color: '#334155' }}>
                {groupName} ({names.length})
              </div>
              <div className="class-grid">
                {names.map((name) => (
                  <span key={name} className="class-chip" style={{ background: '#fff' }}>
                    <span className="class-dot" style={{ background: colorMap[name] || '#2563eb' }} />
                    {name}
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
      </section>

      <div className="grid-3">
        <div className="card" style={{ cursor: 'pointer' }} onClick={() => onNavigate('image')}>
          <div className="card-title" style={{ marginBottom: 8 }}>
            <ImageIcon size={18} color="#2563eb" /> Image Detection
          </div>
          <p className="card-desc">
            Upload JPG, PNG, or WebP images to draw bounding boxes, confidence scores, and count
            objects per class.
          </p>
        </div>
        <div className="card" style={{ cursor: 'pointer' }} onClick={() => onNavigate('video')}>
          <div className="card-title" style={{ marginBottom: 8 }}>
            <Video size={18} color="#0d9488" /> Video Detection
          </div>
          <p className="card-desc">
            Upload video clips for frame-by-frame detection and download an H.264 annotated MP4
            video.
          </p>
        </div>
        <div className="card" style={{ cursor: 'pointer' }} onClick={() => onNavigate('webcam')}>
          <div className="card-title" style={{ marginBottom: 8 }}>
            <Camera size={18} color="#7c3aed" /> Live Webcam
          </div>
          <p className="card-desc">
            Stream your webcam directly in the browser with real-time bounding boxes, FPS, and live
            object counters.
          </p>
        </div>
      </div>
    </>
  );
}
