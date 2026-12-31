import React, { useState, useRef, useEffect } from 'react';
import { Upload, Download, AlertCircle, Image as ImageIcon, Sparkles, Grid } from 'lucide-react';
import { api, resolveAssetUrl } from '../api.js';

export default function ImageDetectPage({ modelStatus, onModelReady }) {
  const [file, setFile] = useState(null);
  const [selectedSample, setSelectedSample] = useState(null);
  const [samples, setSamples] = useState([]);
  const [previewUrl, setPreviewUrl] = useState('');
  const [conf, setConf] = useState(0.35);
  const [drag, setDrag] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  const inputRef = useRef(null);

  useEffect(() => {
    api
      .getSampleImages()
      .then((res) => setSamples(res?.images || []))
      .catch(() => setSamples([]));
  }, []);

  const selectFile = (f) => {
    if (!f) return;
    setFile(f);
    setSelectedSample(null);
    setResult(null);
    setError('');
    setPreviewUrl(URL.createObjectURL(f));
  };

  const selectSample = (sample) => {
    setSelectedSample(sample);
    setFile(null);
    setResult(null);
    setError('');
    setPreviewUrl(resolveAssetUrl(sample.url));
  };

  const runDetection = async (allowPreview = false) => {
    if (!file && !selectedSample) return;
    setLoading(true);
    setError('');
    try {
      const data = selectedSample
        ? await api.detectSample(selectedSample.filename, conf, allowPreview)
        : await api.detectImage(file, conf, allowPreview);
      setResult(data);
      if (allowPreview) onModelReady();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const hasSelection = Boolean(file || selectedSample);
  const activeName = selectedSample ? selectedSample.filename : file?.name || 'image.jpg';

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">
              <ImageIcon size={18} color="#2563eb" /> Upload or Pick a Test Image
            </h2>
            <p className="card-desc" style={{ marginTop: 4 }}>
              Upload your own photo <strong>or</strong> pick one of the built-in held-out test
              photos below to detect any of the 25 supported classes instantly.
            </p>
          </div>
        </div>

        <div
          className={`dropzone ${drag ? 'drag' : ''}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDrag(false);
            selectFile(e.dataTransfer.files?.[0]);
          }}
          onClick={() => inputRef.current?.click()}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".jpg,.jpeg,.png,.bmp,.webp"
            hidden
            onChange={(e) => selectFile(e.target.files?.[0])}
          />
          <Upload size={28} color="#2563eb" />
          <div style={{ fontWeight: 600, fontSize: 14 }}>
            {file
              ? file.name
              : selectedSample
                ? `Selected sample: ${selectedSample.title} (${selectedSample.filename})`
                : 'Click to choose an image or drag and drop here'}
          </div>
          <div style={{ fontSize: 12, color: '#64748b' }}>
            Supports JPG, JPEG, PNG, BMP, WebP (up to 20 MB)
          </div>
        </div>

        <div className="control-row" style={{ marginTop: 16 }}>
          <div className="slider-group">
            <label htmlFor="img-conf">Confidence Threshold:</label>
            <input
              id="img-conf"
              type="range"
              min="0.1"
              max="0.9"
              step="0.05"
              value={conf}
              onChange={(e) => setConf(parseFloat(e.target.value))}
            />
            <span className="badge badge-blue">{Math.round(conf * 100)}%</span>
          </div>

          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button
              className="btn btn-primary"
              disabled={!hasSelection || loading}
              onClick={() => runDetection(false)}
            >
              {loading ? <span className="spinner" /> : <Sparkles size={16} />}
              {loading ? 'Detecting...' : 'Detect Objects'}
            </button>
            {modelStatus?.model_mode === 'not_trained' && (
              <button
                className="btn btn-amber"
                disabled={!hasSelection || loading}
                onClick={() => runDetection(true)}
              >
                Run in YOLO11n Preview Mode
              </button>
            )}
          </div>
        </div>

        {error && (
          <div className="alert alert-error" style={{ marginTop: 14 }}>
            <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 1 }} />
            <div>{error}</div>
          </div>
        )}
      </div>

      {samples.length > 0 && (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">
                <Grid size={17} color="#0d9488" /> Built-In Test Photos ({samples.length} Real Held-Out Images)
              </h3>
              <p className="card-desc" style={{ marginTop: 4 }}>
                Click any photo below (taken from the held-out COCO 2017 <code>test</code> split,
                covering all 25 classes) and click <strong>Detect Objects</strong> — no download needed.
              </p>
            </div>
            {selectedSample && (
              <span className="badge badge-green">Selected: {selectedSample.filename}</span>
            )}
          </div>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fill, minmax(128px, 1fr))',
              gap: 10,
            }}
          >
            {samples.map((s) => {
              const isSelected = selectedSample?.filename === s.filename;
              return (
                <button
                  key={s.filename}
                  type="button"
                  onClick={() => selectSample(s)}
                  style={{
                    padding: 0,
                    border: isSelected ? '2px solid #2563eb' : '1px solid var(--border)',
                    borderRadius: 10,
                    overflow: 'hidden',
                    background: isSelected ? 'var(--primary-soft)' : '#fff',
                    cursor: 'pointer',
                    textAlign: 'left',
                    transition: 'border-color 0.15s, transform 0.15s',
                  }}
                >
                  <img
                    src={resolveAssetUrl(s.url)}
                    alt={s.title}
                    loading="lazy"
                    style={{
                      width: '100%',
                      height: 88,
                      objectFit: 'cover',
                      display: 'block',
                    }}
                  />
                  <div
                    style={{
                      padding: '5px 7px',
                      fontSize: 11,
                      fontWeight: 600,
                      color: '#1e293b',
                      whiteSpace: 'nowrap',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                    }}
                    title={`${s.title} (${s.total_objects} GT objects)`}
                  >
                    {s.title}
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {(previewUrl || result) && (
        <div className="grid-2">
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">
                Original Image
                {selectedSample && (
                  <span className="badge badge-slate" style={{ marginLeft: 8, fontWeight: 500 }}>
                    Sample
                  </span>
                )}
              </h3>
              {result && (
                <span className="badge badge-slate">
                  {result.image_width} × {result.image_height}px
                </span>
              )}
            </div>
            <img src={previewUrl} alt="Original upload" className="media-frame" />
            {selectedSample?.ground_truth_counts && (
              <div style={{ marginTop: 10, fontSize: 12, color: '#475569' }}>
                <strong>Ground-Truth Labels:</strong>{' '}
                {Object.entries(selectedSample.ground_truth_counts)
                  .map(([k, v]) => `${k} (${v})`)
                  .join(', ')}
              </div>
            )}
          </div>

          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Annotated Detection Output</h3>
              {result && (
                <a
                  href={resolveAssetUrl(result.output_url)}
                  download={`detected_${activeName}`}
                  className="btn btn-outline btn-sm"
                >
                  <Download size={14} /> Download
                </a>
              )}
            </div>
            {result ? (
              <img
                src={resolveAssetUrl(result.output_url)}
                alt="Annotated detection result"
                className="media-frame"
              />
            ) : (
              <div className="empty-state" style={{ minHeight: 240, justifyContent: 'center' }}>
                <p>Click &ldquo;Detect Objects&rdquo; to run inference.</p>
              </div>
            )}
          </div>
        </div>
      )}

      {result && (
        <>
          <div className="grid-3">
            <div className="stat-card">
              <span className="stat-label">Total Objects Detected</span>
              <span className="stat-value">{result.total_objects}</span>
              <span className="stat-hint">Above {Math.round(result.confidence_threshold * 100)}% confidence</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Unique Classes</span>
              <span className="stat-value">{Object.keys(result.class_counts).length}</span>
              <span className="stat-hint">Saved to detection history #{result.history_id}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Inference Time</span>
              <span className="stat-value">{result.inference_time_ms.toFixed(1)} ms</span>
              <span className="stat-hint">
                {result.model_mode === 'custom_trained'
                  ? result.model_name
                  : result.model_mode === 'yolo_world'
                    ? 'YOLO-World Open-Vocab'
                    : 'Pretrained Preview'}
              </span>
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Class Counts Breakdown</h3>
            </div>
            {Object.keys(result.class_counts).length === 0 ? (
              <p className="card-desc">
                No objects detected above the selected confidence threshold. Try lowering it.
              </p>
            ) : (
              <div className="class-grid" style={{ marginBottom: 18 }}>
                {Object.entries(result.class_counts).map(([name, count]) => (
                  <span key={name} className="class-chip" style={{ background: '#fff' }}>
                    <strong>{name}</strong>
                    <span className="badge badge-blue">{count}</span>
                  </span>
                ))}
              </div>
            )}

            {result.detections.length > 0 && (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Class</th>
                      <th>Confidence</th>
                      <th>Bounding Box (x1, y1, x2, y2)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.detections.map((d, idx) => (
                      <tr key={idx}>
                        <td>{idx + 1}</td>
                        <td>
                          <span className="class-chip" style={{ padding: '2px 9px' }}>
                            <span className="class-dot" style={{ background: d.color }} />
                            <strong>{d.class_name}</strong>
                          </span>
                        </td>
                        <td>{(d.confidence * 100).toFixed(1)}%</td>
                        <td>
                          <code>
                            [{Math.round(d.bbox.x1)}, {Math.round(d.bbox.y1)},{' '}
                            {Math.round(d.bbox.x2)}, {Math.round(d.bbox.y2)}]
                          </code>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}
    </>
  );
}
