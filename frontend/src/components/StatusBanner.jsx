import React, { useEffect, useState } from 'react';
import { CheckCircle2, AlertTriangle, Info, RefreshCw, PlayCircle, Sparkles } from 'lucide-react';

export default function StatusBanner({
  modelStatus,
  busy,
  onLoadPreview,
  onLoadWorld,
  onUpdateWorldClasses,
  onReloadCustom,
}) {
  const [vocabText, setVocabText] = useState('');

  useEffect(() => {
    if (Array.isArray(modelStatus?.custom_classes)) {
      setVocabText(modelStatus.custom_classes.join(', '));
    }
  }, [modelStatus?.custom_classes]);

  if (!modelStatus) return null;

  const submitWorldClasses = (e) => {
    e.preventDefault();
    const list = vocabText
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    if (list.length > 0 && onUpdateWorldClasses) {
      onUpdateWorldClasses(list);
    }
  };

  if (modelStatus.model_mode === 'custom_trained') {
    return (
      <div className="status-banner trained">
        <div className="status-banner-left">
          <CheckCircle2 size={18} style={{ flexShrink: 0, marginTop: 1 }} />
          <div>
            <strong>Custom-Trained Model Active:</strong> {modelStatus.model_name} • Device:{' '}
            {modelStatus.device}
          </div>
        </div>
        <div className="status-banner-actions">
          {!modelStatus.onnx_only && (
            <button className="btn btn-outline btn-sm" onClick={onLoadWorld} disabled={busy}>
              <Sparkles size={14} /> Switch to YOLO-World
            </button>
          )}
          <button className="btn btn-outline btn-sm" onClick={onLoadPreview} disabled={busy}>
            <PlayCircle size={14} /> High-Accuracy 640px
          </button>
          <button className="btn btn-outline btn-sm" onClick={onReloadCustom} disabled={busy}>
            <RefreshCw size={14} /> Reload
          </button>
        </div>
      </div>
    );
  }

  if (modelStatus.model_mode === 'yolo_world') {
    return (
      <div
        className="status-banner preview"
        style={{ flexDirection: 'column', alignItems: 'stretch', gap: 10 }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap', alignItems: 'center' }}>
          <div className="status-banner-left">
            <Sparkles size={18} style={{ flexShrink: 0, marginTop: 1 }} />
            <div>
              <strong>YOLO-World Open-Vocabulary Active:</strong> Using{' '}
              <code>{modelStatus.active_weights}</code> to detect{' '}
              <strong>{modelStatus.num_classes}</strong> custom classes (including{' '}
              <em>Helicopter</em>, <em>Aircraft</em>, <em>Drone</em>, <em>Pen</em>, and your 25
              project classes).
            </div>
          </div>
          <div className="status-banner-actions">
            <button className="btn btn-outline btn-sm" onClick={onLoadPreview} disabled={busy}>
              <PlayCircle size={14} /> Switch to YOLO11n
            </button>
            <button className="btn btn-outline btn-sm" onClick={onReloadCustom} disabled={busy}>
              <RefreshCw size={14} /> Check for best.pt
            </button>
          </div>
        </div>
        <form
          onSubmit={submitWorldClasses}
          style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}
        >
          <input
            type="text"
            value={vocabText}
            onChange={(e) => setVocabText(e.target.value)}
            placeholder="Comma-separated labels, e.g. Person, Airplane, Helicopter, Aircraft, Pen"
            style={{
              flex: '1 1 320px',
              padding: '7px 10px',
              borderRadius: 8,
              border: '1px solid #cbd5e1',
              fontSize: 12.5,
              background: '#fff',
            }}
          />
          <button type="submit" className="btn btn-primary btn-sm" disabled={busy}>
            {busy ? 'Updating...' : 'Update Classes'}
          </button>
        </form>
      </div>
    );
  }

  if (modelStatus.model_mode === 'pretrained_preview') {
    return (
      <div className="status-banner preview">
        <div className="status-banner-left">
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 1 }} />
          <div>
            <strong>High-Accuracy 640px Mode Active (Pretrained COCO):</strong> Using official{' '}
            <code>{modelStatus.active_weights}</code> filtered strictly to your 25 project classes.
            {!modelStatus.onnx_only && (
              <>
                {' '}Need <em>Helicopter</em>, <em>Aircraft</em>, or <em>Pen</em>? Switch to{' '}
                <strong>YOLO-World</strong>.
              </>
            )}
          </div>
        </div>
        <div className="status-banner-actions">
          {!modelStatus.onnx_only && (
            <button className="btn btn-primary btn-sm" onClick={onLoadWorld} disabled={busy}>
              <Sparkles size={14} /> {busy ? 'Loading...' : 'Load YOLO-World'}
            </button>
          )}
          <button className="btn btn-outline btn-sm" onClick={onReloadCustom} disabled={busy}>
            <RefreshCw size={14} /> Use Custom Model
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="status-banner untrained">
      <div className="status-banner-left">
        <Info size={18} style={{ flexShrink: 0, marginTop: 1 }} />
        <div>
          <strong>Custom Model Not Trained Yet:</strong> <code>models/best.pt</code> was not found.
          Load <strong>YOLO-World</strong> to detect <em>Helicopter</em>, <em>Aircraft</em>,{' '}
          <em>Pen</em> &amp; custom objects immediately, or load <strong>YOLO11n Preview</strong>{' '}
          for the 25 COCO classes.
        </div>
      </div>
      <div className="status-banner-actions">
        <button className="btn btn-primary btn-sm" onClick={onLoadWorld} disabled={busy}>
          <Sparkles size={14} /> {busy ? 'Loading...' : 'Load YOLO-World'}
        </button>
        <button className="btn btn-outline btn-sm" onClick={onLoadPreview} disabled={busy}>
          <PlayCircle size={14} /> YOLO11n Preview
        </button>
        <button className="btn btn-outline btn-sm" onClick={onReloadCustom} disabled={busy}>
          <RefreshCw size={14} /> Recheck
        </button>
      </div>
    </div>
  );
}
