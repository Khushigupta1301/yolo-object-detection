import React, { useEffect, useState, useCallback } from 'react';
import { Menu, AlertCircle } from 'lucide-react';
import Sidebar, { NAV_ITEMS } from './components/Sidebar.jsx';
import StatusBanner from './components/StatusBanner.jsx';
import { api } from './api.js';

import OverviewPage from './pages/OverviewPage.jsx';
import DatasetPage from './pages/DatasetPage.jsx';
import ModelInfoPage from './pages/ModelInfoPage.jsx';
import ImageDetectPage from './pages/ImageDetectPage.jsx';
import VideoDetectPage from './pages/VideoDetectPage.jsx';
import WebcamDetectPage from './pages/WebcamDetectPage.jsx';
import PerformancePage from './pages/PerformancePage.jsx';
import HistoryPage from './pages/HistoryPage.jsx';

export default function App() {
  const [activePage, setActivePage] = useState('overview');
  const [mobileOpen, setMobileOpen] = useState(false);
  const [modelStatus, setModelStatus] = useState(null);
  const [classesData, setClassesData] = useState({ classes: [], categories: {} });
  const [backendError, setBackendError] = useState('');
  const [modelBusy, setModelBusy] = useState(false);

  const refreshModelStatus = useCallback(async () => {
    try {
      const info = await api.getModelInfo();
      setModelStatus(info);
      setBackendError('');
    } catch (err) {
      setBackendError(
        `Cannot connect to FastAPI backend (${err.message}). Make sure the backend server is running.`
      );
    }
  }, []);

  useEffect(() => {
    refreshModelStatus();
    api
      .getClasses()
      .then(setClassesData)
      .catch(() => {});
  }, [refreshModelStatus]);

  const handleLoadPreview = async (checkpoint = 'yolo11n.pt') => {
    setModelBusy(true);
    try {
      const res = await api.loadPreviewModel(typeof checkpoint === 'string' ? checkpoint : 'yolo11n.pt');
      setModelStatus({ ...res.model, supported_architectures: modelStatus?.supported_architectures });
      setBackendError('');
    } catch (err) {
      setBackendError(`Failed to load preview model: ${err.message}`);
    } finally {
      setModelBusy(false);
    }
  };

  const handleLoadWorld = async (checkpoint = 'yolov8s-worldv2.pt', classes = null) => {
    setModelBusy(true);
    try {
      const res = await api.loadWorldModel(checkpoint, classes);
      setModelStatus({ ...res.model, supported_architectures: modelStatus?.supported_architectures });
      setBackendError('');
    } catch (err) {
      setBackendError(`Failed to load YOLO-World: ${err.message}`);
    } finally {
      setModelBusy(false);
    }
  };

  const handleUpdateWorldClasses = async (classes) => {
    setModelBusy(true);
    try {
      const res = await api.updateWorldClasses(classes);
      setModelStatus({ ...res.model, supported_architectures: modelStatus?.supported_architectures });
      setBackendError('');
    } catch (err) {
      setBackendError(`Failed to update custom classes: ${err.message}`);
    } finally {
      setModelBusy(false);
    }
  };

  const handleReloadCustom = async () => {
    setModelBusy(true);
    try {
      const res = await api.reloadCustomModel();
      setModelStatus({ ...res.model, supported_architectures: modelStatus?.supported_architectures });
      setBackendError('');
    } catch (err) {
      setBackendError(`Reload failed: ${err.message}`);
    } finally {
      setModelBusy(false);
    }
  };

  const activeNav = NAV_ITEMS.find((i) => i.id === activePage) || NAV_ITEMS[0];

  return (
    <div className="app-shell">
      <Sidebar
        activePage={activePage}
        onSelect={setActivePage}
        mobileOpen={mobileOpen}
        onClose={() => setMobileOpen(false)}
      />

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="mobile-menu-btn"
              onClick={() => setMobileOpen(true)}
              aria-label="Open menu"
            >
              <Menu size={20} />
            </button>
            <div>
              <div className="topbar-title">{activeNav.label}</div>
              <div className="topbar-subtitle">
                Multi-Class Object Detection Using YOLOv8 / YOLO11
              </div>
            </div>
          </div>
          {modelStatus && (
            <span
              className={`badge ${
                modelStatus.model_mode === 'custom_trained'
                  ? 'badge-green'
                  : modelStatus.model_mode === 'yolo_world'
                    ? 'badge-purple'
                    : modelStatus.model_mode === 'pretrained_preview'
                      ? 'badge-amber'
                      : 'badge-blue'
              }`}
            >
              {modelStatus.model_mode === 'custom_trained'
                ? 'Custom Model Ready'
                : modelStatus.model_mode === 'yolo_world'
                  ? `YOLO-World (${modelStatus.num_classes} classes)`
                  : modelStatus.model_mode === 'pretrained_preview'
                    ? 'Preview Mode (Pretrained)'
                    : 'Not Trained Yet'}
            </span>
          )}
        </header>

        <main className="content">
          {backendError && (
            <div className="alert alert-error">
              <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 1 }} />
              <div>{backendError}</div>
            </div>
          )}

          <StatusBanner
            modelStatus={modelStatus}
            busy={modelBusy}
            onLoadPreview={() => handleLoadPreview('yolo11n.pt')}
            onLoadWorld={() => handleLoadWorld('yolov8s-worldv2.pt')}
            onUpdateWorldClasses={handleUpdateWorldClasses}
            onReloadCustom={handleReloadCustom}
          />

          {activePage === 'overview' && (
            <OverviewPage classesData={classesData} onNavigate={setActivePage} />
          )}
          {activePage === 'dataset' && <DatasetPage classesData={classesData} />}
          {activePage === 'model' && (
            <ModelInfoPage
              modelStatus={modelStatus}
              busy={modelBusy}
              onLoadPreview={handleLoadPreview}
              onLoadWorld={handleLoadWorld}
              onUpdateWorldClasses={handleUpdateWorldClasses}
              onReloadCustom={handleReloadCustom}
            />
          )}
          {activePage === 'image' && (
            <ImageDetectPage
              modelStatus={modelStatus}
              onModelReady={refreshModelStatus}
            />
          )}
          {activePage === 'video' && (
            <VideoDetectPage
              modelStatus={modelStatus}
              onModelReady={refreshModelStatus}
            />
          )}
          {activePage === 'webcam' && (
            <WebcamDetectPage
              modelStatus={modelStatus}
              onModelReady={refreshModelStatus}
              onLoadPreview={handleLoadPreview}
              onReloadCustom={handleReloadCustom}
              busy={modelBusy}
            />
          )}
          {activePage === 'performance' && <PerformancePage />}
          {activePage === 'history' && <HistoryPage />}
        </main>
      </div>
    </div>
  );
}
