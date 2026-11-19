import React from 'react';
import { Loader2, CheckCircle2, AlertCircle } from 'lucide-react';

export default function PipelineProgressBar({ currentCase }) {
  if (!currentCase) return null;

  const status = currentCase.status;
  const isComplete = status === 'completed';
  const isFailed = status === 'failed';

  if (isComplete) return null;

  const progressPercent = currentCase.progress_percent ?? 10;
  const message = currentCase.current_stage_message || 'Processing case...';

  const stages = [
    { label: 'Upload', target: 5 },
    { label: 'Alignment', target: 10 },
    { label: 'PyRadiomics', target: 35 },
    { label: 'Grad-CAM', target: 60 },
    { label: 'RAG Synthesis', target: 85 },
    { label: 'Complete', target: 100 },
  ];

  return (
    <div className="bg-white rounded-xl border border-blue-200/80 shadow-xs p-4 mb-5 animate-in fade-in slide-in-from-top-2 duration-200">
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center space-x-2">
          {isFailed ? (
            <AlertCircle className="w-4 h-4 text-red-600" />
          ) : (
            <Loader2 className="w-4 h-4 text-blue-600 animate-spin" />
          )}
          <span className="text-xs font-bold text-slate-900">
            {isFailed ? 'Pipeline Execution Failed' : 'Real-Time Pipeline Execution'}
          </span>
          <span className="text-xs text-slate-500 font-medium">
            (Case: <strong className="text-slate-800">{currentCase.case_id}</strong>)
          </span>
        </div>
        <span className={`text-xs font-bold ${isFailed ? 'text-red-600' : 'text-blue-600'}`}>
          {progressPercent}%
        </span>
      </div>

      {/* Progress Bar Track */}
      <div className="w-full bg-slate-100 h-2 rounded-full overflow-hidden mb-2.5">
        <div 
          className={`h-2 rounded-full transition-all duration-500 ${
            isFailed ? 'bg-red-500' : 'bg-blue-600'
          }`}
          style={{ width: `${progressPercent}%` }}
        />
      </div>

      {/* Stage indicators */}
      <div className="flex justify-between items-center text-[10px] text-slate-500 font-medium pt-1">
        {stages.map((stage, idx) => {
          const isPassed = progressPercent >= stage.target;
          return (
            <div key={idx} className="flex flex-col items-center">
              <span className={`w-1.5 h-1.5 rounded-full mb-1 ${
                isPassed ? 'bg-blue-600' : 'bg-slate-300'
              }`} />
              <span className={isPassed ? 'text-slate-800 font-semibold' : 'text-slate-400'}>
                {stage.label}
              </span>
            </div>
          );
        })}
      </div>

      <div className="mt-2 text-xs text-slate-600 font-medium bg-slate-50 p-2 rounded-md border border-slate-100 flex items-center justify-between">
        <span className="truncate">{message}</span>
        <span className="text-[10px] text-slate-400 shrink-0 ml-2">Polling /api/cases/{currentCase.case_id}/status</span>
      </div>
    </div>
  );
}
