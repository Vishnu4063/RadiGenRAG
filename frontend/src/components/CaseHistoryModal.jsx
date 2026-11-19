import React, { useEffect, useState } from 'react';
import { X, FileText, CheckCircle, Clock, AlertTriangle, ArrowRight, Loader2, Sparkles } from 'lucide-react';
import { fetchCases, fetchDemoCase } from '../api/client';

export default function CaseHistoryModal({ isOpen, onClose, onSelectCase, activeCaseId }) {
  const [cases, setCases] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (!isOpen) return;
    let isMounted = true;
    async function load() {
      setLoading(true);
      const res = await fetchCases();
      if (isMounted) {
        setCases(res.cases || []);
        setLoading(false);
      }
    }
    load();
    return () => {
      isMounted = false;
    };
  }, [isOpen]);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 bg-slate-900/40 backdrop-blur-xs flex items-center justify-center p-4">
      <div className="bg-white rounded-2xl shadow-xl border border-slate-200 max-w-2xl w-full overflow-hidden animate-in fade-in zoom-in-95 duration-150">
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-100 bg-slate-50/50">
          <div className="flex items-center space-x-2 text-blue-600">
            <FileText className="w-5 h-5" />
            <h3 className="font-bold text-sm text-slate-900">Patient Case Repository</h3>
          </div>
          <button
            onClick={onClose}
            className="p-1 rounded-lg text-slate-400 hover:text-slate-600 hover:bg-slate-100 transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Instant Demo Case Fast-Track */}
        <div className="px-6 py-3 bg-blue-50/60 border-b border-blue-100 flex items-center justify-between">
          <div className="flex items-center space-x-2">
            <Sparkles className="w-4 h-4 text-blue-600" />
            <span className="text-xs text-blue-900 font-semibold">
              Benchmark Demo Case: UCSF-PDGM-0391 (Pre-seeded with Full Saliency &amp; RAG)
            </span>
          </div>
          <button
            onClick={() => {
              onSelectCase('UCSF-PDGM-0391');
              onClose();
            }}
            className="px-3 py-1 bg-blue-600 hover:bg-blue-700 text-white rounded-lg text-xs font-semibold shadow-xs cursor-pointer transition-colors"
          >
            Load Demo Case
          </button>
        </div>

        <div className="p-6 max-h-[400px] overflow-y-auto">
          {loading ? (
            <div className="py-12 flex flex-col items-center justify-center text-slate-400 space-y-2">
              <Loader2 className="w-6 h-6 animate-spin text-blue-600" />
              <span className="text-xs">Fetching cases from SQLite database...</span>
            </div>
          ) : cases.length === 0 ? (
            <div className="py-8 text-center text-slate-500 text-xs">
              No patient cases found in database.
            </div>
          ) : (
            <div className="space-y-2.5">
              {cases.map((c) => {
                const isActive = c.case_id === activeCaseId;
                const isCompleted = c.status === 'completed';
                return (
                  <div
                    key={c.case_id}
                    onClick={() => {
                      onSelectCase(c.case_id);
                      onClose();
                    }}
                    className={`p-3.5 rounded-xl border transition-all cursor-pointer flex items-center justify-between ${
                      isActive 
                        ? 'bg-blue-50/50 border-blue-300 ring-1 ring-blue-300' 
                        : 'bg-white hover:bg-slate-50 border-slate-200'
                    }`}
                  >
                    <div className="space-y-1">
                      <div className="flex items-center space-x-2">
                        <span className="font-bold text-xs text-slate-900">{c.case_id}</span>
                        {isActive && (
                          <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold bg-blue-100 text-blue-700">
                            Active
                          </span>
                        )}
                        <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                          isCompleted 
                            ? 'bg-emerald-100 text-emerald-700' 
                            : 'bg-amber-100 text-amber-700'
                        }`}>
                          {c.status}
                        </span>
                      </div>
                      <div className="flex items-center space-x-3 text-[11px] text-slate-500">
                        <span>WHO: <strong className="text-slate-700">{c.who_grade || 'Grade 4'}</strong></span>
                        <span>•</span>
                        <span>IDH: <strong className="text-slate-700">{c.idh_status || 'wildtype'}</strong></span>
                        <span>•</span>
                        <span>MGMT: <strong className="text-slate-700">{c.mgmt_status || 'methylated'}</strong></span>
                      </div>
                    </div>

                    <ArrowRight className="w-4 h-4 text-slate-400" />
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="px-6 py-3 border-t border-slate-100 bg-slate-50 flex justify-end">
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
