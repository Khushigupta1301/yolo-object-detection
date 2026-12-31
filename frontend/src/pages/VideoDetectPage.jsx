import React, { useState, useRef } from 'react';
import { Upload, Video, Download, AlertCircle, Sparkles } from 'lucide-react';
import { api, resolveAssetUrl } from '../api.js';

export default function VideoDetectPage({ modelStatus, onModelReady }) {
  const [file, setFile] = useState(null);
  const [conf, setConf] = useState(0.35);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  const inputRef = useRef(null);

  const runVideoDetection = async (allowPreview = false) => {
    if (!file) return;
    setLoading(true);
    setError('');
    setResult(null);
    try {
      const data = await api.detectVideo(file, conf, allowPreview);
      setResult(data);
      if (allowPreview) onModelReady();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">
              <Video size={18} color="#0d9488" /> Video Object Detection
            </h2>
            <p className="card-desc" style={{ marginTop: 4 }}>
              Upload a video clip to run frame-by-frame YOLO detection and generate a playable,
              downloadable H.264 annotated MP4 output.
            </p>
          </div>
        </div>

        <div className="dropzone" onClick={() => inputRef.current?.click()}>
          <input
            ref={inputRef}
            type="file"
            accept=".mp4,.avi,.mov,.mkv,.webm,.wmv"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) {
                setFile(f);
                setResult(null);
                setError('');
              }
            }}
          />
          <Upload size={28} color="#0d9488" />
          <div style={{ fontWeight: 600, fontSize: 14 }}>
            {file ? `${file.name} (${(file.size / (1024 * 1024)).toFixed(1)} MB)` : 'Click to select a video file'}
          </div>
          <div style={{ fontSize: 12, color: '#64748b' }}>
            Supports MP4, AVI, MOV, MKV, WebM (up to 150 MB • max 1,800 frames processed)
          </div>
        </div>

        <div className="control-row" style={{ marginTop: 16 }}>
          <div className="slider-group">
            <label htmlFor="vid-conf">Confidence Threshold:</label>
            <input
              id="vid-conf"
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
              className="btn btn-teal"
              disabled={!file || loading}
              onClick={() => runVideoDetection(false)}
            >
              {loading ? <span className="spinner" /> : <Sparkles size={16} />}
              {loading ? 'Processing frames...' : 'Process Video'}
            </button>
            {modelStatus?.model_mode === 'not_trained' && (
              <button
                className="btn btn-amber"
                disabled={!file || loading}
                onClick={() => runVideoDetection(true)}
              >
                Process in Preview Mode
              </button>
            )}
          </div>
        </div>

        {loading && (
          <div className="alert alert-info" style={{ marginTop: 14 }}>
            <span className="spinner spinner-dark" style={{ flexShrink: 0, marginTop: 2 }} />
            <div>
              Detecting objects frame by frame and encoding output MP4. On CPU, longer videos may
              take a minute or two — please keep this tab open.
            </div>
          </div>
        )}

        {error && (
          <div className="alert alert-error" style={{ marginTop: 14 }}>
            <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 1 }} />
            <div>{error}</div>
          </div>
        )}
      </div>

      {result && (
        <>
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Annotated Video Output</h3>
              <a
                href={resolveAssetUrl(result.output_url)}
                download={`detected_${file?.name || 'video.mp4'}`}
                className="btn btn-outline btn-sm"
              >
                <Download size={14} /> Download MP4
              </a>
            </div>
            <video src={resolveAssetUrl(result.output_url)} controls className="media-frame" />
            {!result.transcoded_h264 && (
              <div className="alert alert-warning" style={{ marginTop: 12 }}>
                <AlertCircle size={16} />
                <span>
                  ffmpeg was not detected, so the video uses OpenCV&apos;s raw mp4v codec. Download
                  it to play in VLC, or verify <code>imageio-ffmpeg</code> is installed for in-browser
                  H.264 playback.
                </span>
              </div>
            )}
          </div>

          <div className="grid-4">
            <div className="stat-card">
              <span className="stat-label">Frames Processed</span>
              <span className="stat-value">{result.frames_processed}</span>
              <span className="stat-hint">{result.duration_seconds}s at {result.fps} FPS</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Peak Objects / Frame</span>
              <span className="stat-value">{result.peak_objects_in_frame}</span>
              <span className="stat-hint">Highest simultaneous count</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Unique Classes</span>
              <span className="stat-value">{result.unique_classes_detected}</span>
              <span className="stat-hint">{result.total_detections_sum.toLocaleString()} total box-frames</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Processing Time</span>
              <span className="stat-value">{(result.inference_time_ms / 1000).toFixed(1)}s</span>
              <span className="stat-hint">Saved to history #{result.history_id}</span>
            </div>
          </div>

          <div className="card">
            <h3 className="card-title" style={{ marginBottom: 12 }}>
              Detected Classes (Cumulative Frame Appearances)
            </h3>
            <div className="class-grid">
              {Object.entries(result.class_counts).map(([name, count]) => (
                <span key={name} className="class-chip" style={{ background: '#fff' }}>
                  <strong>{name}</strong>
                  <span className="badge badge-blue">{count.toLocaleString()}</span>
                </span>
              ))}
            </div>
          </div>
        </>
      )}
    </>
  );
}
