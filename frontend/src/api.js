const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '');

export function resolveAssetUrl(url) {
  if (!url) return url;
  if (/^https?:\/\//i.test(url)) return url;
  return `${API_BASE}${url}`;
}

async function request(url, options = {}) {
  const res = await fetch(`${API_BASE}${url}`, options);
  const contentType = res.headers.get('content-type') || '';
  const data = contentType.includes('application/json') ? await res.json() : await res.text();
  if (!res.ok) {
    const message =
      typeof data === 'object' && data?.detail
        ? data.detail
        : typeof data === 'string' && data.length > 0
          ? data
          : `Request failed (${res.status})`;
    const err = new Error(message);
    err.status = res.status;
    throw err;
  }
  return data;
}

export const api = {
  getOverview: () => request('/api/overview'),
  getClasses: () => request('/api/classes'),
  getDatasetInfo: () => request('/api/dataset-info'),
  getModelInfo: () => request('/api/model-info'),
  loadPreviewModel: (checkpoint = 'yolo11n.pt') =>
    request('/api/model/load-preview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ checkpoint }),
    }),
  loadWorldModel: (checkpoint = 'yolov8s-worldv2.pt', classes = null) =>
    request('/api/model/load-world', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ checkpoint, classes }),
    }),
  updateWorldClasses: (classes) =>
    request('/api/model/world-classes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ classes }),
    }),
  reloadCustomModel: () => request('/api/model/reload', { method: 'POST' }),
  detectImage: (file, conf, allowPreview = false) => {
    const form = new FormData();
    form.append('file', file);
    form.append('conf', String(conf));
    form.append('allow_preview', String(allowPreview));
    return request('/api/detect/image', { method: 'POST', body: form });
  },
  getSampleImages: () => request('/api/sample-images'),
  detectSample: (filename, conf, allowPreview = false) =>
    request('/api/detect/sample', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filename, conf, allow_preview: allowPreview }),
    }),
  detectVideo: (file, conf, allowPreview = false) => {
    const form = new FormData();
    form.append('file', file);
    form.append('conf', String(conf));
    form.append('allow_preview', String(allowPreview));
    return request('/api/detect/video', { method: 'POST', body: form });
  },
  detectFrame: (blob, conf, allowPreview = false) => {
    const form = new FormData();
    form.append('file', blob, 'frame.jpg');
    form.append('conf', String(conf));
    form.append('allow_preview', String(allowPreview));
    return request('/api/detect/frame', { method: 'POST', body: form });
  },
  detectWebcamSnapshot: (blob, conf, allowPreview = false) => {
    const form = new FormData();
    form.append('file', blob, 'snapshot.jpg');
    form.append('conf', String(conf));
    form.append('allow_preview', String(allowPreview));
    return request('/api/detect/webcam-snapshot', { method: 'POST', body: form });
  },
  getPerformance: () => request('/api/performance'),
  getModelComparison: () => request('/api/models/comparison'),
  getModelMetrics: (modelId) => request(`/api/models/${encodeURIComponent(modelId)}/metrics`),
  activateModel: (modelId) =>
    request(`/api/models/activate/${encodeURIComponent(modelId)}`, { method: 'POST' }),
  getDifficultConditions: () => request('/api/difficult-conditions'),
  getHistory: (type = '') => request(`/api/history${type ? `?type=${encodeURIComponent(type)}` : ''}`),
  deleteHistoryItem: (id) => request(`/api/history/${id}`, { method: 'DELETE' }),
  clearHistory: () => request('/api/history', { method: 'DELETE' }),
};
