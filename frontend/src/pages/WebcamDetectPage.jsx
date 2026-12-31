import React, { useEffect, useRef, useState } from 'react';
import { Camera, Square, AlertCircle, Save, CheckCircle2, FlipHorizontal, Sparkles, RefreshCw } from 'lucide-react';
import { api } from '../api.js';

export default function WebcamDetectPage({ modelStatus, onModelReady, onLoadPreview, onReloadCustom, busy }) {
  const videoRef = useRef(null);
  const overlayRef = useRef(null);
  const captureRef = useRef(document.createElement('canvas'));
  const streamRef = useRef(null);
  const runningRef = useRef(false);
  const inFlightRef = useRef(false);
  const timerRef = useRef(null);
  const confRef = useRef(0.35);
  const mirrorRef = useRef(true);
  const lastFrameRef = useRef(null);
  const consecutiveErrRef = useRef(0);
  const notifiedReadyRef = useRef(false);

  const [running, setRunning] = useState(false);
  const [conf, setConf] = useState(0.35);
  const [mirrored, setMirrored] = useState(true);
  const [error, setError] = useState('');
  const [fps, setFps] = useState(0);
  const [latency, setLatency] = useState(0);
  const [counts, setCounts] = useState({});
  const [totalObjects, setTotalObjects] = useState(0);
  const [saving, setSaving] = useState(false);
  const [savedNotice, setSavedNotice] = useState('');

  useEffect(() => {
    confRef.current = conf;
  }, [conf]);

  useEffect(() => {
    mirrorRef.current = mirrored;
    if (lastFrameRef.current) {
      drawBoxes(
        lastFrameRef.current.detections,
        lastFrameRef.current.frameW,
        lastFrameRef.current.frameH
      );
    }
  }, [mirrored]);

  const clearOverlay = () => {
    const canvas = overlayRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
    lastFrameRef.current = null;
  };

  const stopWebcam = () => {
    runningRef.current = false;
    setRunning(false);
    if (timerRef.current) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    clearOverlay();
    setFps(0);
    setTotalObjects(0);
    setCounts({});
    consecutiveErrRef.current = 0;
  };

  const drawBoxes = (detections, frameW, frameH) => {
    const canvas = overlayRef.current;
    const video = videoRef.current;
    if (!canvas || !video || !frameW || !frameH) return;

    const rect = video.getBoundingClientRect();
    const displayW = Math.max(1, Math.round(rect.width || video.clientWidth));
    const displayH = Math.max(1, Math.round(rect.height || video.clientHeight));
    if (canvas.width !== displayW || canvas.height !== displayH) {
      canvas.width = displayW;
      canvas.height = displayH;
    }
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, displayW, displayH);

    // Exact object-fit: contain letterboxing offsets
    const scale = Math.min(displayW / frameW, displayH / frameH);
    const drawW = frameW * scale;
    const drawH = frameH * scale;
    const offsetX = (displayW - drawW) / 2;
    const offsetY = (displayH - drawH) / 2;
    const flip = mirrorRef.current;

    detections.forEach((d) => {
      const boxW = (d.bbox.x2 - d.bbox.x1) * scale;
      const boxH = (d.bbox.y2 - d.bbox.y1) * scale;
      const rawX1 = offsetX + d.bbox.x1 * scale;
      const rawX2 = offsetX + d.bbox.x2 * scale;
      const x1 = flip ? displayW - rawX2 : rawX1;
      const y1 = offsetY + d.bbox.y1 * scale;

      ctx.strokeStyle = d.color;
      ctx.lineWidth = 2.5;
      ctx.strokeRect(x1, y1, boxW, boxH);

      const label = `${d.class_name} ${Math.round(d.confidence * 100)}%`;
      ctx.font = '600 13px Inter, sans-serif';
      const tw = ctx.measureText(label).width;
      const labelW = tw + 10;
      const labelX = Math.max(0, Math.min(displayW - labelW, x1));
      const ly = Math.max(20, y1);
      ctx.fillStyle = d.color;
      ctx.fillRect(labelX, ly - 20, labelW, 20);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(label, labelX + 5, ly - 5);
    });
  };

  useEffect(() => {
    const onResize = () => {
      if (lastFrameRef.current && runningRef.current) {
        drawBoxes(
          lastFrameRef.current.detections,
          lastFrameRef.current.frameW,
          lastFrameRef.current.frameH
        );
      }
    };
    window.addEventListener('resize', onResize);
    return () => {
      window.removeEventListener('resize', onResize);
      stopWebcam();
    };
  }, []);

  const processLoop = (allowPreview) => {
    if (!runningRef.current) return;
    const video = videoRef.current;
    if (!video || video.readyState < 2 || video.videoWidth === 0 || inFlightRef.current) {
      timerRef.current = setTimeout(() => processLoop(allowPreview), 60);
      return;
    }

    const capCanvas = captureRef.current;
    const targetW = Math.min(640, video.videoWidth);
    const targetH = Math.round((video.videoHeight / video.videoWidth) * targetW);
    capCanvas.width = targetW;
    capCanvas.height = targetH;
    const ctx = capCanvas.getContext('2d');
    ctx.drawImage(video, 0, 0, targetW, targetH);

    inFlightRef.current = true;
    const tStart = performance.now();

    capCanvas.toBlob(
      async (blob) => {
        if (!blob || !runningRef.current) {
          inFlightRef.current = false;
          return;
        }
        try {
          const data = await api.detectFrame(blob, confRef.current, allowPreview);
          if (runningRef.current) {
            consecutiveErrRef.current = 0;
            if (error) setError('');
            lastFrameRef.current = {
              detections: data.detections,
              frameW: data.frame_width,
              frameH: data.frame_height,
            };
            drawBoxes(data.detections, data.frame_width, data.frame_height);
            setCounts(data.class_counts);
            setTotalObjects(data.total_objects);
            setLatency(data.inference_time_ms);
            const roundTrip = performance.now() - tStart;
            setFps(roundTrip > 0 ? Math.min(60, 1000 / roundTrip) : 0);
            if (allowPreview && !notifiedReadyRef.current) {
              notifiedReadyRef.current = true;
              onModelReady();
            }
          }
        } catch (err) {
          if (err.status === 409) {
            setError(err.message);
            stopWebcam();
            return;
          }
          consecutiveErrRef.current += 1;
          if (consecutiveErrRef.current >= 3) {
            setError(`Frame detection issue: ${err.message} (retrying...)`);
          }
        } finally {
          inFlightRef.current = false;
          if (runningRef.current) {
            timerRef.current = setTimeout(() => processLoop(false), 40);
          }
        }
      },
      'image/jpeg',
      0.85
    );
  };

  const saveSnapshot = () => {
    const video = videoRef.current;
    if (!video || video.readyState < 2 || video.videoWidth === 0) return;
    setSaving(true);
    setError('');
    setSavedNotice('');

    const capCanvas = document.createElement('canvas');
    const targetW = Math.min(1280, video.videoWidth);
    const targetH = Math.round((video.videoHeight / video.videoWidth) * targetW);
    capCanvas.width = targetW;
    capCanvas.height = targetH;
    capCanvas.getContext('2d').drawImage(video, 0, 0, targetW, targetH);

    capCanvas.toBlob(
      async (blob) => {
        if (!blob) {
          setSaving(false);
          setError('Could not capture webcam snapshot.');
          return;
        }
        try {
          const data = await api.detectWebcamSnapshot(blob, confRef.current, false);
          setSavedNotice(
            `Saved snapshot #${data.history_id} (${data.total_objects} objects detected) to History.`
          );
        } catch (err) {
          setError(err.message);
        } finally {
          setSaving(false);
        }
      },
      'image/jpeg',
      0.92
    );
  };

  const startWebcam = async (allowPreview = false) => {
    setError('');
    setSavedNotice('');
    consecutiveErrRef.current = 0;
    notifiedReadyRef.current = false;
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Your browser does not support webcam capture (getUserMedia).');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
        audio: false,
      });
      streamRef.current = stream;
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      runningRef.current = true;
      setRunning(true);
      processLoop(allowPreview);
    } catch (err) {
      setError(`Could not access webcam: ${err.message}. Check browser camera permissions.`);
    }
  };

  const isPreview = modelStatus?.model_mode === 'pretrained_preview';
  const isCustom = modelStatus?.model_mode === 'custom_trained';

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">
              <Camera size={18} color="#7c3aed" /> Live Webcam Object Detection
            </h2>
            <p className="card-desc" style={{ marginTop: 4 }}>
              Captures frames in your browser and overlays real-time bounding boxes. For best
              everyday accuracy (Person, Cell Phone, Bottle, Book, Laptop, Chair), use{' '}
              <strong>High-Accuracy 640px Mode</strong>.
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            {!running ? (
              <>
                <button className="btn btn-primary" onClick={() => startWebcam(false)}>
                  <Camera size={16} /> Start Webcam
                </button>
                {modelStatus?.model_mode === 'not_trained' && (
                  <button className="btn btn-amber" onClick={() => startWebcam(true)}>
                    Start in High-Accuracy Mode
                  </button>
                )}
              </>
            ) : (
              <>
                <button className="btn btn-teal" onClick={saveSnapshot} disabled={saving}>
                  <Save size={16} /> {saving ? 'Saving...' : 'Save Snapshot'}
                </button>
                <button className="btn btn-danger" onClick={stopWebcam}>
                  <Square size={16} /> Stop Webcam
                </button>
              </>
            )}
          </div>
        </div>

        <div className="alert alert-info" style={{ marginBottom: 14, justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
          <div style={{ fontSize: 12.5 }}>
            <strong>Active Webcam Model:</strong>{' '}
            {isPreview
              ? 'YOLO11n Pretrained 640px (25-class filter — best live accuracy)'
              : isCustom
                ? `${modelStatus?.model_name} (320px custom fine-tuned)`
                : modelStatus?.model_name || 'Not loaded'}
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            {!isPreview && onLoadPreview && (
              <button
                className="btn btn-primary btn-sm"
                disabled={busy}
                onClick={() => onLoadPreview('yolo11n.pt')}
              >
                <Sparkles size={13} /> Use High-Accuracy 640px
              </button>
            )}
            {isPreview && onReloadCustom && (
              <button
                className="btn btn-outline btn-sm"
                disabled={busy}
                onClick={onReloadCustom}
              >
                <RefreshCw size={13} /> Use Custom Model
              </button>
            )}
          </div>
        </div>

        <div className="control-row" style={{ marginBottom: 14 }}>
          <div className="slider-group">
            <label htmlFor="cam-conf">Confidence Threshold:</label>
            <input
              id="cam-conf"
              type="range"
              min="0.1"
              max="0.9"
              step="0.05"
              value={conf}
              onChange={(e) => setConf(parseFloat(e.target.value))}
            />
            <span className="badge badge-blue">{Math.round(conf * 100)}%</span>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
            <button
              type="button"
              className={`btn btn-sm ${mirrored ? 'btn-primary' : 'btn-outline'}`}
              onClick={() => setMirrored((m) => !m)}
              title="Mirror webcam view while keeping text labels readable"
            >
              <FlipHorizontal size={14} /> Mirror {mirrored ? 'On' : 'Off'}
            </button>
            <span className="badge badge-slate">FPS: {fps.toFixed(1)}</span>
            <span className="badge badge-slate">Inference: {latency.toFixed(0)} ms</span>
            <span className="badge badge-green">Objects: {totalObjects}</span>
          </div>
        </div>

        {savedNotice && (
          <div className="alert alert-info" style={{ marginBottom: 14 }}>
            <CheckCircle2 size={18} style={{ flexShrink: 0, marginTop: 1 }} />
            <div>{savedNotice}</div>
          </div>
        )}

        {error && (
          <div className="alert alert-error" style={{ marginBottom: 14 }}>
            <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 1 }} />
            <div>{error}</div>
          </div>
        )}

        <div className="webcam-stage">
          <video
            ref={videoRef}
            className="webcam-video"
            style={{ transform: mirrored ? 'scaleX(-1)' : 'none' }}
            muted
            playsInline
          />
          <canvas ref={overlayRef} className="webcam-canvas" />
          {!running && (
            <div style={{ color: '#94a3b8', textAlign: 'center', zIndex: 1, padding: 20 }}>
              <Camera size={40} style={{ opacity: 0.6, marginBottom: 8 }} />
              <div style={{ fontSize: 14, fontWeight: 600 }}>Webcam is stopped</div>
              <div style={{ fontSize: 12, marginTop: 4 }}>
                Click &ldquo;Start Webcam&rdquo; to begin real-time detection
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="card">
        <h3 className="card-title" style={{ marginBottom: 12 }}>
          Live Detected Objects ({totalObjects})
        </h3>
        {Object.keys(counts).length === 0 ? (
          <p className="card-desc">
            {running ? 'Scanning frame for the 25 supported classes...' : 'Start the webcam to see live counts.'}
          </p>
        ) : (
          <div className="class-grid">
            {Object.entries(counts).map(([name, cnt]) => (
              <span key={name} className="class-chip" style={{ background: '#fff' }}>
                <strong>{name}</strong>
                <span className="badge badge-blue">{cnt}</span>
              </span>
            ))}
          </div>
        )}
      </div>
    </>
  );
}
