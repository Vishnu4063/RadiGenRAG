import React from 'react';
import { 
  FileText, 
  CheckCircle, 
  Calendar, 
  Play, 
  RotateCw, 
  Bell, 
  User, 
  FolderUp, 
  Loader2, 
  AlertTriangle 
} from 'lucide-react';

export default function TopHeader({ 
  currentCase, 
  isAnalyzing, 
  onRunAnalysis, 
  onRefresh, 
  onOpenUpload,
  onOpenCaseSelector 
}) {
  const caseId = currentCase?.case_id || 'UCSF-PDGM-0391';
  const status = currentCase?.status || 'completed';
  const progressPercent = currentCase?.progress_percent ?? 100;
  const stageMessage = currentCase?.current_stage_message || 'Analysis complete';

  const isComplete = status === 'completed';
  const isFailed = status === 'failed';

  return (
    <header className="bg-white border-b border-slate-200 px-6 py-3.5 flex items-center justify-between sticky top-0 z-30 shadow-xs" data-purpose="app-header">
      <div className="flex items-center space-x-8">
        {/* App Logo & Branding */}
        <div className="w-64 h-full flex items-center space-x-3 px-6 py-3.5 -my-3.5 -ml-6 border-r border-slate-200 shrink-0">
          <div className="w-9 h-9 text-blue-600 flex items-center justify-center">
            <svg className="w-8 h-8" fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" viewBox="0 0 24 24">
              <path d="M9.5 2A2.5 2.5 0 0 1 12 4.5v15a2.5 2.5 0 0 1-4.96.44 2.5 2.5 0 0 1-2.96-3.08 3 3 0 0 1-.34-5.58 2.5 2.5 0 0 1 1.32-4.24 2.5 2.5 0 0 1 4.44-2.04"></path>
              <path d="M14.5 2A2.5 2.5 0 0 0 12 4.5v15a2.5 2.5 0 0 0 4.96.44 2.5 2.5 0 0 0 2.96-3.08 3 3 0 0 0 .34-5.58 2.5 2.5 0 0 0-1.32-4.24 2.5 2.5 0 0 0-4.44-2.04"></path>
            </svg>
          </div>
          <span className="text-xl font-bold tracking-tight text-slate-900">RadGenRAG-Oncology</span>
        </div>

        {/* Case Meta Details */}
        <div>
          <h1 className="text-lg font-bold text-slate-900 leading-tight">MRI Analysis &amp; Molecular Prediction</h1>
          <div className="flex items-center space-x-4 mt-0.5 text-xs text-slate-500 font-medium">
            <button 
              onClick={onOpenCaseSelector}
              className="flex items-center space-x-1 hover:text-blue-600 transition-colors cursor-pointer group"
              title="Click to switch or select another case"
            >
              <FileText className="w-3.5 h-3.5 text-slate-400 group-hover:text-blue-500" />
              <span>Case: <strong className="text-slate-700 font-semibold group-hover:text-blue-600 underline decoration-dotted">{caseId}</strong></span>
            </button>

            {/* Dynamic Status Badge */}
            {isComplete ? (
              <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-medium bg-emerald-50 text-emerald-700 border border-emerald-200/60">
                <CheckCircle className="w-3 h-3 text-emerald-600" />
                Analysis complete
              </span>
            ) : isFailed ? (
              <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-medium bg-red-50 text-red-700 border border-red-200/60">
                <AlertTriangle className="w-3 h-3 text-red-600" />
                Pipeline Error
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-medium bg-blue-50 text-blue-700 border border-blue-200/60 animate-pulse">
                <Loader2 className="w-3 h-3 text-blue-600 animate-spin" />
                Processing ({progressPercent}%)
              </span>
            )}

            <div className="flex items-center space-x-1 text-slate-400">
              <Calendar className="w-3.5 h-3.5" />
              <span>Updated: Oct 9, 2026, 12:00</span>
            </div>
          </div>
        </div>
      </div>

      {/* Header Actions */}
      <div className="flex items-center space-x-3">
        {/* Upload Folder Button */}
        <button
          onClick={onOpenUpload}
          className="inline-flex items-center px-3 py-2 bg-slate-100 hover:bg-slate-200 text-slate-700 text-sm font-semibold rounded-lg border border-slate-200 transition-all gap-1.5 cursor-pointer"
          type="button"
          title="Upload patient MRI scan folder containing NIfTI sequences"
        >
          <FolderUp className="w-4 h-4 text-slate-600" />
          <span>Upload Folder</span>
        </button>

        {/* Run Analysis Button */}
        <button 
          onClick={onRunAnalysis}
          disabled={isAnalyzing}
          className={`inline-flex items-center px-4 py-2 ${
            isAnalyzing ? 'bg-blue-400 cursor-not-allowed' : 'bg-blue-600 hover:bg-blue-700 cursor-pointer'
          } text-white text-sm font-semibold rounded-lg shadow-sm transition-all gap-2`}
          type="button"
        >
          {isAnalyzing ? (
            <Loader2 className="w-4 h-4 animate-spin text-white" />
          ) : (
            <Play className="w-4 h-4 fill-current" />
          )}
          <span>{isAnalyzing ? `Running (${progressPercent}%)` : 'Run Analysis'}</span>
        </button>

        <div className="flex items-center space-x-2 pl-2">
          <button 
            onClick={onRefresh}
            className="p-2 text-slate-500 hover:text-slate-700 hover:bg-slate-100 rounded-lg border border-slate-200 transition-colors cursor-pointer" 
            title="Refresh Case and Status" 
            type="button"
          >
            <RotateCw className={`w-4 h-4 ${isAnalyzing ? 'animate-spin' : ''}`} />
          </button>
          <button 
            className="p-2 text-slate-500 hover:text-slate-700 hover:bg-slate-100 rounded-lg border border-slate-200 transition-colors cursor-pointer" 
            title="System Notifications" 
            type="button"
          >
            <Bell className="w-4 h-4" />
          </button>
          <button 
            className="p-2 text-slate-500 hover:text-slate-700 hover:bg-slate-100 rounded-lg border border-slate-200 transition-colors cursor-pointer" 
            title="User Profile" 
            type="button"
          >
            <User className="w-4 h-4" />
          </button>
        </div>
      </div>
    </header>
  );
}
