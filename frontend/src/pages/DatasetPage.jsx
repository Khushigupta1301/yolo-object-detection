import React, { useEffect, useState } from 'react';
import { Database, AlertTriangle, CheckCircle2, RefreshCw } from 'lucide-react';
import { api, resolveAssetUrl } from '../api.js';

export default function DatasetPage({ classesData }) {
  const [info, setInfo] = useState(null);
  const [loading, setLoading] = useState(true);

  const load = () => {
    setLoading(true);
    api
      .getDatasetInfo()
      .then(setInfo)
      .catch(() => {})
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load();
  }, []);

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">
              <Database size={18} color="#2563eb" /> Custom 25-Class COCO 2017 Dataset
            </h2>
            <p className="card-desc" style={{ marginTop: 4 }}>
              All counts below are read live from your local disk (<code>datasets/coco25/</code>).
              No fake images or synthetic labels are used anywhere in this project.
            </p>
          </div>
          <button className="btn btn-outline btn-sm" onClick={load} disabled={loading}>
            <RefreshCw size={14} /> Refresh
          </button>
        </div>

        {info && (
          <>
            <div className="grid-3" style={{ marginBottom: 16 }}>
              {['train', 'val', 'test'].map((split) => {
                const s = info.splits[split];
                return (
                  <div
                    key={split}
                    className="stat-card"
                    style={{ background: 'var(--bg-subtle)', boxShadow: 'none' }}
                  >
                    <span className="stat-label">{split} Split</span>
                    <span className="stat-value">{s.images.toLocaleString()}</span>
                    <span className="stat-hint">{s.labels.toLocaleString()} label files (.txt)</span>
                  </div>
                );
              })}
            </div>

            {!info.dataset_present ? (
              <div className="alert alert-warning" style={{ marginBottom: 14 }}>
                <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 1 }} />
                <div>
                  <strong>Real dataset images not added yet.</strong> Place your YOLO-format
                  25-class dataset inside <code>datasets/coco25/</code>, or convert raw COCO 2017
                  files using:
                  <div className="code-block" style={{ marginTop: 8 }}>
                    {`python ml\\prepare_coco_subset.py --coco-dir datasets\\raw_coco --output-dir datasets\\coco25\npython ml\\validate_dataset.py --data configs\\data.yaml`}
                  </div>
                </div>
              </div>
            ) : (
              <div className="alert alert-info">
                <CheckCircle2 size={18} style={{ flexShrink: 0, marginTop: 1 }} />
                <div>
                  Found <strong>{info.total_images.toLocaleString()}</strong> real images and{' '}
                  <strong>{info.total_labels.toLocaleString()}</strong> label files. Config file:{' '}
                  <code>{info.data_yaml}</code>
                </div>
              </div>
            )}
          </>
        )}
      </div>

      {info?.class_distribution_chart && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Real Class Distribution Chart</h3>
          </div>
          <img
            src={resolveAssetUrl(info.class_distribution_chart)}
            alt="Real 25-class dataset distribution"
            className="chart-img"
          />
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Class ID Mapping (0–24 vs Official COCO 2017 ID)</h3>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Project ID</th>
                <th>Class Name</th>
                <th>COCO 2017 Category ID</th>
                <th>Box Color</th>
              </tr>
            </thead>
            <tbody>
              {(classesData.classes || []).map((c) => (
                <tr key={c.id}>
                  <td>
                    <code>{c.id}</code>
                  </td>
                  <td>
                    <strong>{c.name}</strong>
                  </td>
                  <td>{c.coco_id}</td>
                  <td>
                    <span className="class-chip" style={{ padding: '3px 9px' }}>
                      <span className="class-dot" style={{ background: c.color }} />
                      <code>{c.color}</code>
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Difficult Conditions Test Folders</h3>
        </div>
        <p className="card-desc" style={{ marginBottom: 12 }}>
          <strong>Important:</strong> Microsoft COCO 2017 does <em>not</em> include verified
          daytime, nighttime, blurry, or angle labels. Curate genuinely labelled images in the
          folders below before running <code>python ml\evaluate_conditions.py</code>.
        </p>
        <div className="grid-2">
          {(info?.difficult_conditions_folders || []).map((c) => (
            <div
              key={c.key}
              style={{
                border: '1px solid var(--border)',
                borderRadius: 10,
                padding: 14,
                background: 'var(--bg-subtle)',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
                <strong>{c.label}</strong>
                <span className={`badge ${c.images > 0 ? 'badge-green' : 'badge-slate'}`}>
                  {c.images} images • {c.labels} labels
                </span>
              </div>
              <p className="card-desc">{c.description}</p>
              <div style={{ marginTop: 6, fontSize: 12, color: '#64748b' }}>
                Folder: <code>datasets/difficult_conditions/{c.key}/</code>
              </div>
            </div>
          ))}
        </div>
      </div>
    </>
  );
}
