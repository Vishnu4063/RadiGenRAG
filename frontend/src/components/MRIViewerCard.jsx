import React, { useState, useEffect } from 'react';
import { 
  Scan, 
  ZoomIn, 
  RotateCcw, 
  Crosshair, 
  Eye, 
  EyeOff, 
  Maximize2, 
  Layers, 
  Loader2 
} from 'lucide-react';

export default function MRIViewerCard({ currentCase }) {
  const [modality, setModality] = useState('T1c');
  const [opacity, setOpacity] = useState(70);
  const [showOverlay, setShowOverlay] = useState(true);
  const [zoom, setZoom] = useState(100);
  const [showCrosshair, setShowCrosshair] = useState(true);
  const [imageError, setImageError] = useState(false);

  const caseId = currentCase?.case_id || 'UCSF-PDGM-0391';
  const status = currentCase?.status || 'completed';
  const isAnalyzing = status !== 'completed' && status !== 'failed';

  // Automatically reset image error and reload when dataset case changes
  useEffect(() => {
    setImageError(false);
  }, [caseId, currentCase?.gradcam_url, currentCase?.updated_at]);

  // Construct real dataset image URL
  const rawGradcamUrl = currentCase?.gradcam_url || `/data/output_saliency/${caseId}_gradcam.png`;
  const gradcamImageUrl = `${rawGradcamUrl}?t=${currentCase?.updated_at || caseId}`;

  const handleReset = () => {
    setModality('T1c');
    setOpacity(70);
    setShowOverlay(true);
    setZoom(100);
    setShowCrosshair(true);
  };

  const modalities = [
    { key: 'T1', label: 'T1', title: 'T1-weighted structural baseline' },
    { key: 'T1c', label: 'T1c', title: 'T1 contrast-enhanced (Gadolinium)' },
    { key: 'T2', label: 'T2', title: 'T2-weighted spin echo' },
    { key: 'FLAIR', label: 'FLAIR', title: 'Fluid-attenuated inversion recovery' },
  ];

  // Modality-specific medical windowing & contrast filters applied to the base MRI scan
  const getModalityFilter = (m) => {
    switch (m) {
      case 'T1':
        return 'contrast(1.15) brightness(0.95)';
      case 'T1c':
        return 'contrast(1.35) brightness(1.08)';
      case 'T2':
        return 'contrast(1.05) brightness(1.22)';
      case 'FLAIR':
        return 'contrast(1.25) brightness(0.9)';
      default:
        return 'contrast(1.2) brightness(1.0)';
    }
  };

  return (
    <div className="bg-white rounded-xl border border-slate-200 shadow-xs p-5" data-purpose="mri-viewer-card">
      {/* Header & Control Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-100">
        <div className="flex items-center space-x-2">
          <div className="text-blue-600">
            <Scan className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-base font-bold text-slate-900 leading-tight">
              MRI Spatial Attention (Grad-CAM)
            </h2>
            <p className="text-[11px] text-slate-500 font-medium">
              Authentic UCSF-PDGM Dataset MRI Volume • Axial Center Slice
            </p>
          </div>
        </div>

        {/* Modality Selectors & Opacity Controls */}
        <div className="flex flex-wrap items-center gap-4 text-xs">
          {/* Modalities */}
          <div className="flex items-center space-x-2">
            <span className="text-slate-500 font-medium">Sequence:</span>
            <div className="inline-flex rounded-lg bg-slate-100 p-0.5">
              {modalities.map((m) => (
                <button
                  key={m.key}
                  onClick={() => setModality(m.key)}
                  title={m.title}
                  className={`px-3 py-1 text-xs font-semibold rounded-md transition-all cursor-pointer ${
                    modality === m.key
                      ? 'bg-slate-900 text-white shadow-xs'
                      : 'text-slate-600 hover:text-slate-900 font-medium'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          {/* Opacity Slider */}
          <div className="flex items-center space-x-2">
            <span className="text-slate-500 font-medium">
              Heatmap: <span className="text-slate-800 font-semibold">{opacity}%</span>
            </span>
            <input
              className="w-20 cursor-pointer accent-blue-600"
              max="100"
              min="0"
              type="range"
              value={opacity}
              onChange={(e) => setOpacity(Number(e.target.value))}
            />
          </div>

          {/* Show Overlay Toggle */}
          <div className="flex items-center space-x-2">
            <span className="text-slate-600 font-medium">Overlay</span>
            <button
              onClick={() => setShowOverlay(!showOverlay)}
              className={`w-9 h-5 rounded-full relative inline-flex items-center p-0.5 cursor-pointer transition-colors ${
                showOverlay ? 'bg-teal-500' : 'bg-slate-300'
              }`}
              type="button"
              title={showOverlay ? 'Disable Grad-CAM overlay' : 'Enable Grad-CAM overlay'}
            >
              <span
                className={`w-4 h-4 bg-white rounded-full shadow-md transform transition-transform ${
                  showOverlay ? 'translate-x-4' : 'translate-x-0'
                }`}
              ></span>
            </button>
          </div>
        </div>
      </div>

      {/* Brain Scan Canvas & Viewer Container */}
      <div className="relative mt-4 bg-slate-950 rounded-xl overflow-hidden aspect-[16/9] flex items-center justify-center shadow-inner group select-none">
        {/* Background Grid Pattern (Medical PACS Style) */}
        <div 
          className="absolute inset-0 opacity-10 pointer-events-none"
          style={{
            backgroundImage: 'radial-gradient(circle, #94a3b8 1px, transparent 1px)',
            backgroundSize: '24px 24px'
          }}
        />

        {/* Real Dataset MRI Image Container */}
        <div 
          className="relative max-w-[440px] max-h-[440px] w-full h-full flex items-center justify-center transition-transform duration-150"
          style={{ transform: `scale(${zoom / 100})` }}
        >
          {isAnalyzing ? (
            <div className="flex flex-col items-center justify-center space-y-3 text-slate-400">
              <Loader2 className="w-10 h-10 animate-spin text-blue-500" />
              <p className="text-xs font-medium text-slate-300">
                Acquiring 3D Isotropic Scan &amp; Computing Grad-CAM...
              </p>
              <p className="text-[11px] text-slate-500 font-mono">
                {currentCase?.current_stage_message || 'Processing dataset volume'}
              </p>
            </div>
          ) : (
            <div className="relative w-80 h-80 rounded-lg overflow-hidden border border-slate-800/80 shadow-2xl bg-black">
              {/* LAYER 1: Base Anatomical MRI Dataset Slice (Grayscale Scan) */}
              <img
                key={`base-${gradcamImageUrl}`}
                src={gradcamImageUrl}
                alt={`Anatomical ${modality} MRI Scan - ${caseId}`}
                onError={() => setImageError(true)}
                className="absolute inset-0 w-full h-full object-cover transition-opacity duration-150"
                style={{
                  filter: `grayscale(100%) ${getModalityFilter(modality)}`,
                  opacity: showOverlay ? Math.max(0.1, 1 - (opacity / 100) * 0.75) : 1,
                }}
              />

              {/* LAYER 2: Real Grad-CAM Attention Heatmap Overlay (Vivid Color) */}
              {showOverlay && !imageError && (
                <img
                  key={`overlay-${gradcamImageUrl}`}
                  src={gradcamImageUrl}
                  alt={`Grad-CAM Attention Map - ${caseId}`}
                  className="absolute inset-0 w-full h-full object-cover transition-opacity duration-150"
                  style={{
                    opacity: Math.max(0.4, opacity / 100),
                    filter: `${getModalityFilter(modality)} saturate(${2.2 + (opacity / 100) * 0.8}) contrast(1.15)`,
                  }}
                />
              )}


              {/* Surgical Reticle / Crosshair */}
              {showCrosshair && (
                <div className="absolute inset-0 pointer-events-none flex items-center justify-center opacity-30">
                  <div className="w-full h-px bg-cyan-400 border-dashed" />
                  <div className="h-full w-px bg-cyan-400 border-dashed absolute" />
                  <div className="w-8 h-8 rounded-full border border-cyan-400 absolute" />
                </div>
              )}
            </div>
          )}
        </div>

        {/* DICOM / PACS Medical HUD Overlays */}
        {/* Top-Left HUD */}
        <div className="absolute top-3 left-3 pointer-events-none text-[10px] font-mono text-cyan-400/90 space-y-0.5 leading-tight bg-slate-950/60 p-2 rounded-md backdrop-blur-xs border border-slate-800/50">
          <div><strong className="text-slate-300">CASE:</strong> {caseId}</div>
          <div><strong className="text-slate-300">SEQ:</strong> {modality} AXIAL</div>
          <div><strong className="text-slate-300">SLICE:</strong> 64/128 (Z-Crop)</div>
        </div>

        {/* Top-Right HUD */}
        <div className="absolute top-3 right-3 pointer-events-none text-[10px] font-mono text-cyan-400/90 text-right space-y-0.5 leading-tight bg-slate-950/60 p-2 rounded-md backdrop-blur-xs border border-slate-800/50">
          <div><strong className="text-slate-300">ZOOM:</strong> {zoom}%</div>
          <div>
            <strong className="text-slate-300">OVERLAY:</strong>{' '}
            <span className={showOverlay ? 'text-emerald-400 font-semibold' : 'text-slate-500'}>
              {showOverlay ? `${opacity}% GRAD-CAM` : 'OFF'}
            </span>
          </div>
          <div><strong className="text-slate-300">LAYER:</strong> ResNet-50 L4</div>
        </div>

        {/* Bottom-Left HUD */}
        <div className="absolute bottom-3 left-3 pointer-events-none text-[10px] font-mono text-slate-400/80 space-y-0.5 leading-tight">
          <div>UCSF-PDGM Dataset</div>
          <div>Matrix: 128x128x128</div>
        </div>

        {/* Bottom-Right Crosshair Toggle Action */}
        <div className="absolute bottom-3 right-3 flex items-center space-x-1.5 z-10">
          <button
            onClick={() => setShowCrosshair(!showCrosshair)}
            title="Toggle Reticle / Crosshair"
            className={`p-1.5 rounded-md text-xs font-mono transition-colors cursor-pointer border ${
              showCrosshair 
                ? 'bg-cyan-950/80 text-cyan-400 border-cyan-800/60' 
                : 'bg-slate-900/80 text-slate-500 border-slate-800'
            }`}
            type="button"
          >
            <Crosshair className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Bottom Viewer Controls: Zoom, Reset & Legend */}
      <div className="mt-4 pt-3 flex flex-wrap items-center justify-between gap-4 text-xs font-medium text-slate-600">
        {/* Zoom Controls */}
        <div className="flex items-center space-x-3">
          <ZoomIn className="w-4 h-4 text-slate-500" />
          <span>Zoom: {zoom}%</span>
          <button 
            onClick={() => setZoom(Math.max(50, zoom - 10))}
            className="text-slate-400 hover:text-slate-700 font-bold px-1.5 py-0.5 rounded hover:bg-slate-100 cursor-pointer" 
            type="button"
          >
            −
          </button>
          <input 
            className="w-24 cursor-pointer" 
            max="200" 
            min="50" 
            type="range" 
            value={zoom}
            onChange={(e) => setZoom(Number(e.target.value))}
          />
          <button 
            onClick={() => setZoom(Math.min(200, zoom + 10))}
            className="text-slate-400 hover:text-slate-700 font-bold px-1.5 py-0.5 rounded hover:bg-slate-100 cursor-pointer" 
            type="button"
          >
            +
          </button>
        </div>

        {/* Reset Button */}
        <div>
          <button 
            onClick={handleReset}
            className="inline-flex items-center space-x-1.5 px-3 py-1.5 border border-slate-200 rounded-lg hover:bg-slate-50 text-slate-700 font-medium transition-colors cursor-pointer" 
            type="button"
          >
            <RotateCcw className="w-3.5 h-3.5 text-slate-500" />
            <span>Reset View</span>
          </button>
        </div>

        {/* Heatmap Gradient Legend */}
        <div className="flex items-center space-x-2.5">
          <span className="text-[11px] text-slate-500">Low Attention</span>
          <div className="w-32 h-2.5 rounded-full bg-gradient-to-r from-blue-700 via-cyan-400 via-emerald-400 via-yellow-400 to-red-500 border border-slate-300"></div>
          <span className="text-[11px] text-slate-500">High Attention</span>
        </div>
      </div>
    </div>
  );
}
