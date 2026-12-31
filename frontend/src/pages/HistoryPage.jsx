import React, { useEffect, useState } from 'react';
import { History, Trash2, Eye, Download, X, AlertCircle } from 'lucide-react';
import { api, resolveAssetUrl } from '../api.js';

export default function HistoryPage() {
  const [records, setRecords] = useState([]);
  const [filter, setFilter] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [selected, setSelected] = useState(null);

  const load = (typeFilter = filter) => {
    setLoading(true);
    setError('');
    api
      .getHistory(typeFilter)
      .then((res) => setRecords(res.records || []))
      .catch((err) => setError(`Failed to load history: ${err.message}`))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load(filter);
  }, [filter]);

  const handleDelete = async (id) => {
    try {
      await api.deleteHistoryItem(id);
      load(filter);
      if (selected?.id === id) setSelected(null);
    } catch (err) {
      setError(`Failed to delete record: ${err.message}`);
    }
  };

  const handleClear = async () => {
    if (!window.confirm('Delete all detection history records and saved output files?')) return;
    try {
      await api.clearHistory();
      load(filter);
      setSelected(null);
    } catch (err) {
      setError(`Failed to clear history: ${err.message}`);
    }
  };

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">
              <History size={18} color="#2563eb" /> Detection History
            </h2>
            <p className="card-desc" style={{ marginTop: 4 }}>
              Persistent SQLite log of all image, video, and webcam snapshot detections.
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <div className="tabs">
              {[
                ['', 'All'],
                ['image', 'Images'],
                ['video', 'Videos'],
                ['webcam', 'Webcam'],
              ].map(([val, lbl]) => (
                <button
                  key={lbl}
                  className={`tab-btn ${filter === val ? 'active' : ''}`}
                  onClick={() => setFilter(val)}
                >
                  {lbl}
                </button>
              ))}
            </div>
            {records.length > 0 && (
              <button className="btn btn-danger btn-sm" onClick={handleClear}>
                <Trash2 size={14} /> Clear All
              </button>
            )}
          </div>
        </div>

        {error && (
          <div className="alert alert-error" style={{ marginBottom: 14 }}>
            <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 1 }} />
            <div>{error}</div>
          </div>
        )}

        {loading ? (
          <div className="empty-state">
            <span className="spinner spinner-dark" />
            <span>Loading history...</span>
          </div>
        ) : records.length === 0 ? (
          <div className="empty-state">
            <History size={34} style={{ opacity: 0.4 }} />
            <strong>No detection history yet</strong>
            <span>Run Image Detection, Video Detection, or save a Webcam snapshot to see records here.</span>
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Preview</th>
                  <th>File</th>
                  <th>Type</th>
                  <th>Objects</th>
                  <th>Classes Found</th>
                  <th>Model Mode</th>
                  <th>Time</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {records.map((rec) => (
                  <tr key={rec.id}>
                    <td>
                      {rec.thumbnail_url ? (
                        <img
                          src={resolveAssetUrl(rec.thumbnail_url)}
                          alt={rec.filename}
                          className="history-thumb"
                        />
                      ) : (
                        <div className="history-thumb" />
                      )}
                    </td>
                    <td>
                      <strong>{rec.filename}</strong>
                      <div style={{ fontSize: 11.5, color: '#64748b' }}>
                        {new Date(rec.created_at).toLocaleString()}
                      </div>
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          rec.detection_type === 'image'
                            ? 'badge-blue'
                            : rec.detection_type === 'video'
                              ? 'badge-purple'
                              : 'badge-green'
                        }`}
                      >
                        {rec.detection_type.toUpperCase()}
                      </span>
                    </td>
                    <td>
                      <strong>{rec.total_objects}</strong>
                      {rec.detection_type === 'video' && (
                        <div style={{ fontSize: 11, color: '#64748b' }}>peak/frame</div>
                      )}
                    </td>
                    <td style={{ maxWidth: 240 }}>
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                        {Object.entries(rec.class_counts || {})
                          .slice(0, 4)
                          .map(([name, cnt]) => (
                            <span key={name} className="badge badge-slate">
                              {name}: {cnt}
                            </span>
                          ))}
                        {Object.keys(rec.class_counts || {}).length > 4 && (
                          <span className="badge badge-slate">
                            +{Object.keys(rec.class_counts).length - 4} more
                          </span>
                        )}
                      </div>
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          rec.model_mode === 'custom_trained'
                            ? 'badge-green'
                            : rec.model_mode === 'yolo_world'
                              ? 'badge-purple'
                              : 'badge-amber'
                        }`}
                      >
                        {rec.model_mode === 'custom_trained'
                          ? 'Custom'
                          : rec.model_mode === 'yolo_world'
                            ? 'YOLO-World'
                            : 'Preview'}
                      </span>
                    </td>
                    <td>{(rec.inference_time_ms / (rec.detection_type === 'video' ? 1000 : 1)).toFixed(1)}{rec.detection_type === 'video' ? 's' : 'ms'}</td>
                    <td>
                      <div style={{ display: 'flex', gap: 6 }}>
                        <button
                          className="btn btn-outline btn-sm"
                          onClick={() => setSelected(rec)}
                          title="View"
                        >
                          <Eye size={14} />
                        </button>
                        <button
                          className="btn btn-danger btn-sm"
                          onClick={() => handleDelete(rec.id)}
                          title="Delete"
                        >
                          <Trash2 size={14} />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {selected && (
        <div className="modal-backdrop" onClick={() => setSelected(null)}>
          <div className="modal-box" onClick={(e) => e.stopPropagation()}>
            <div className="card-header">
              <h3 className="card-title">{selected.filename}</h3>
              <button className="btn btn-outline btn-sm" onClick={() => setSelected(null)}>
                <X size={16} /> Close
              </button>
            </div>
            {selected.detection_type === 'video' ? (
              <video src={resolveAssetUrl(selected.output_url)} controls className="media-frame" />
            ) : (
              <img src={resolveAssetUrl(selected.output_url)} alt={selected.filename} className="media-frame" />
            )}
            <div style={{ marginTop: 14, display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10 }}>
              <div className="class-grid">
                {Object.entries(selected.class_counts || {}).map(([name, cnt]) => (
                  <span key={name} className="class-chip">
                    <strong>{name}</strong>
                    <span className="badge badge-blue">{cnt}</span>
                  </span>
                ))}
              </div>
              <a
                href={resolveAssetUrl(selected.output_url)}
                download={`detected_${selected.filename}`}
                className="btn btn-primary btn-sm"
              >
                <Download size={14} /> Download Output
              </a>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
