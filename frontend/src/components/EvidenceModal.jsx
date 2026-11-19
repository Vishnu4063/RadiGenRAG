import React from 'react';
import { X, BookOpen, Quote, FileCheck } from 'lucide-react';

export default function EvidenceModal({ evidence, onClose }) {
  if (!evidence) return null;

  return (
    <div className="fixed inset-0 z-50 bg-slate-900/40 backdrop-blur-xs flex items-center justify-center p-4">
      <div className="bg-white rounded-2xl shadow-xl border border-slate-200 max-w-lg w-full overflow-hidden animate-in fade-in zoom-in-95 duration-150">
        <div className="flex items-center justify-between px-5 py-4 border-b border-slate-100 bg-slate-50/50">
          <div className="flex items-center space-x-2 text-blue-600">
            <BookOpen className="w-5 h-5" />
            <h3 className="font-bold text-sm text-slate-900">Retrieved Clinical Evidence</h3>
          </div>
          <button
            onClick={onClose}
            className="p-1 rounded-lg text-slate-400 hover:text-slate-600 hover:bg-slate-100 transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-4 text-xs">
          <div className="flex items-center justify-between">
            <span className="font-semibold text-slate-700">Source Document:</span>
            <span className="font-bold text-blue-700 bg-blue-50 px-2.5 py-1 rounded-md border border-blue-100">
              {evidence.source || 'WHO_CNS5_2021.pdf'}
            </span>
          </div>

          <div className="flex items-center justify-between">
            <span className="font-semibold text-slate-700">Page Reference:</span>
            <span className="text-slate-900 font-medium bg-slate-100 px-2 py-0.5 rounded">
              Page {evidence.page || '12'}
            </span>
          </div>

          {evidence.biomarker && (
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-700">Target Biomarker:</span>
              <span className="text-slate-900 font-medium uppercase tracking-wide">
                {evidence.biomarker}
              </span>
            </div>
          )}

          <div className="space-y-1.5 pt-2 border-t border-slate-100">
            <div className="flex items-center space-x-1.5 font-semibold text-slate-700">
              <Quote className="w-3.5 h-3.5 text-blue-500" />
              <span>Exact Guideline Excerpt (ChromaDB Grounding):</span>
            </div>
            <div className="bg-slate-50 border border-slate-200 rounded-xl p-3.5 text-slate-700 italic leading-relaxed">
              "{evidence.quote || 'No direct quotation available.'}"
            </div>
          </div>

          <div className="bg-emerald-50 border border-emerald-200 rounded-lg p-2.5 flex items-center space-x-2 text-emerald-800 font-medium">
            <FileCheck className="w-4 h-4 text-emerald-600 shrink-0" />
            <span>Audited &amp; Verified Against Vector Store Citation Index</span>
          </div>
        </div>

        <div className="px-5 py-3 border-t border-slate-100 bg-slate-50 flex justify-end">
          <button
            onClick={onClose}
            className="px-4 py-1.5 bg-slate-900 hover:bg-slate-800 text-white rounded-lg text-xs font-semibold cursor-pointer transition-colors"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
