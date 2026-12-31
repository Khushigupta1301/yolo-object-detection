import React from 'react';
import {
  LayoutDashboard,
  Database,
  Cpu,
  Image as ImageIcon,
  Video,
  Camera,
  BarChart3,
  History,
  ScanEye,
} from 'lucide-react';

export const NAV_ITEMS = [
  { id: 'overview', label: 'Project Overview', icon: LayoutDashboard, group: 'Project' },
  { id: 'dataset', label: 'Dataset Info', icon: Database, group: 'Project' },
  { id: 'model', label: 'Model Info', icon: Cpu, group: 'Project' },
  { id: 'image', label: 'Image Detection', icon: ImageIcon, group: 'Detection' },
  { id: 'video', label: 'Video Detection', icon: Video, group: 'Detection' },
  { id: 'webcam', label: 'Live Webcam', icon: Camera, group: 'Detection' },
  { id: 'performance', label: 'Performance', icon: BarChart3, group: 'Evaluation' },
  { id: 'history', label: 'Detection History', icon: History, group: 'Evaluation' },
];

export default function Sidebar({ activePage, onSelect, mobileOpen, onClose }) {
  const groups = ['Project', 'Detection', 'Evaluation'];

  return (
    <>
      <div className={`sidebar-overlay ${mobileOpen ? 'open' : ''}`} onClick={onClose} />
      <aside className={`sidebar ${mobileOpen ? 'open' : ''}`}>
        <div className="sidebar-brand">
          <div className="brand-icon">
            <ScanEye size={20} />
          </div>
          <div>
            <div className="brand-title">YOLO Vision Lab</div>
            <div className="brand-subtitle">25-Class Object Detection</div>
          </div>
        </div>

        <nav className="sidebar-nav">
          {groups.map((group) => (
            <React.Fragment key={group}>
              <div className="nav-section-label">{group}</div>
              {NAV_ITEMS.filter((i) => i.group === group).map((item) => {
                const Icon = item.icon;
                return (
                  <button
                    key={item.id}
                    className={`nav-item ${activePage === item.id ? 'active' : ''}`}
                    onClick={() => {
                      onSelect(item.id);
                      onClose();
                    }}
                  >
                    <Icon size={17} />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </React.Fragment>
          ))}
        </nav>

        <div className="sidebar-footer">
          <strong>YOLOv8 / YOLO11</strong>
          <div>PyTorch • OpenCV • FastAPI • React</div>
          <div style={{ marginTop: 4, opacity: 0.8 }}>COCO 2017 (25-Class Subset)</div>
        </div>
      </aside>
    </>
  );
}
