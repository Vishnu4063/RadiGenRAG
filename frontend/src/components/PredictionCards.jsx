import React from 'react';
import { Brain, Dna, ShieldCheck, GitMerge } from 'lucide-react';

export default function PredictionCards({ predictions }) {
  // Extract or fallback to demo defaults
  const who = predictions?.who_grade || {
    prediction: 'Grade 4',
    confidence: 0.96,
    risk_level: 'high',
  };

  const idh = predictions?.idh_status || {
    prediction: 'Wildtype',
    confidence: 0.92,
    risk_level: 'high',
  };

  const mgmt = predictions?.mgmt_methylation || {
    prediction: 'Methylated',
    confidence: 0.88,
    risk_level: 'moderate',
  };

  const codeletion = predictions?.codeletion_1p19q || {
    prediction: 'Intact',
    confidence: 0.84,
    risk_level: 'low',
  };

  const formatConfidence = (val) => {
    if (typeof val !== 'number') return '90%';
    const pct = val > 1 ? val : Math.round(val * 100);
    return `${pct}%`;
  };

  const whoPct = formatConfidence(who.confidence);
  const idhPct = formatConfidence(idh.confidence);
  const mgmtPct = formatConfidence(mgmt.confidence);
  const codeletPct = formatConfidence(codeletion.confidence);

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4" data-purpose="biomarker-prediction-cards">
      {/* WHO Grade Card */}
      <div className="bg-white rounded-xl p-4 border border-slate-200 shadow-xs flex flex-col justify-between">
        <div className="flex items-start justify-between">
          <div className="flex items-center space-x-2">
            <div className="w-7 h-7 rounded-lg bg-blue-50 text-blue-600 flex items-center justify-center">
              <Brain className="w-4 h-4" />
            </div>
            <span className="font-bold text-xs text-slate-800">WHO Grade</span>
          </div>
          <span className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${
            who.prediction?.includes('4') || who.prediction?.includes('3')
              ? 'bg-red-50 text-red-600 border border-red-100'
              : 'bg-emerald-50 text-emerald-600 border border-emerald-100'
          }`}>
            {who.prediction?.includes('4') ? 'High Grade' : who.prediction || 'Grade 4'}
          </span>
        </div>
        <div className="my-3">
          <div className="text-xl font-bold text-slate-900">{who.prediction || 'Grade 4'}</div>
        </div>
        <div>
          <div className="flex justify-between text-[11px] text-slate-500 mb-1 font-medium">
            <span>Confidence</span>
            <span className="font-semibold text-slate-700">{whoPct}</span>
          </div>
          <div className="w-full bg-slate-100 h-1.5 rounded-full overflow-hidden">
            <div className="bg-blue-600 h-1.5 rounded-full transition-all duration-500" style={{ width: whoPct }}></div>
          </div>
        </div>
      </div>

      {/* IDH Status Card */}
      <div className="bg-white rounded-xl p-4 border border-slate-200 shadow-xs flex flex-col justify-between">
        <div className="flex items-start justify-between">
          <div className="flex items-center space-x-2">
            <div className="w-7 h-7 rounded-lg bg-teal-50 text-teal-600 flex items-center justify-center">
              <Dna className="w-4 h-4" />
            </div>
            <span className="font-bold text-xs text-slate-800">IDH Status</span>
          </div>
          <span className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${
            idh.prediction?.toLowerCase().includes('wildtype')
              ? 'bg-red-50 text-red-600 border border-red-100'
              : 'bg-emerald-50 text-emerald-700 border border-emerald-100'
          }`}>
            {idh.prediction?.toLowerCase().includes('wildtype') ? 'Wildtype' : 'Mutant'}
          </span>
        </div>
        <div className="my-3">
          <div className="text-xl font-bold text-slate-900 capitalize">{idh.prediction || 'Wildtype'}</div>
        </div>
        <div>
          <div className="flex justify-between text-[11px] text-slate-500 mb-1 font-medium">
            <span>Confidence</span>
            <span className="font-semibold text-slate-700">{idhPct}</span>
          </div>
          <div className="w-full bg-slate-100 h-1.5 rounded-full overflow-hidden">
            <div className="bg-emerald-600 h-1.5 rounded-full transition-all duration-500" style={{ width: idhPct }}></div>
          </div>
        </div>
      </div>

      {/* MGMT Promoter Card */}
      <div className="bg-white rounded-xl p-4 border border-slate-200 shadow-xs flex flex-col justify-between">
        <div className="flex items-start justify-between">
          <div className="flex items-center space-x-2">
            <div className="w-7 h-7 rounded-lg bg-blue-50 text-blue-600 flex items-center justify-center">
              <ShieldCheck className="w-4 h-4" />
            </div>
            <span className="font-bold text-xs text-slate-800">MGMT Promoter</span>
          </div>
          <span className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${
            mgmt.prediction?.toLowerCase().includes('methylated') && !mgmt.prediction?.toLowerCase().includes('unmethylated')
              ? 'bg-emerald-50 text-emerald-700 border border-emerald-100'
              : 'bg-amber-50 text-amber-700 border border-amber-100'
          }`}>
            {mgmt.prediction?.toLowerCase().includes('unmethylated') ? 'Unmethylated' : 'Methylated'}
          </span>
        </div>
        <div className="my-3">
          <div className="text-xl font-bold text-slate-900 capitalize">{mgmt.prediction || 'Methylated'}</div>
        </div>
        <div>
          <div className="flex justify-between text-[11px] text-slate-500 mb-1 font-medium">
            <span>Confidence</span>
            <span className="font-semibold text-slate-700">{mgmtPct}</span>
          </div>
          <div className="w-full bg-slate-100 h-1.5 rounded-full overflow-hidden">
            <div className="bg-blue-600 h-1.5 rounded-full transition-all duration-500" style={{ width: mgmtPct }}></div>
          </div>
        </div>
      </div>

      {/* 1p/19q Card */}
      <div className="bg-white rounded-xl p-4 border border-slate-200 shadow-xs flex flex-col justify-between">
        <div className="flex items-start justify-between">
          <div className="flex items-center space-x-2">
            <div className="w-7 h-7 rounded-lg bg-purple-50 text-purple-600 flex items-center justify-center">
              <GitMerge className="w-4 h-4" />
            </div>
            <span className="font-bold text-xs text-slate-800">1p/19q</span>
          </div>
          <span className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${
            codeletion.prediction?.toLowerCase().includes('intact')
              ? 'bg-indigo-50 text-indigo-700 border border-indigo-100'
              : 'bg-teal-50 text-teal-700 border border-teal-100'
          }`}>
            {codeletion.prediction?.toLowerCase().includes('intact') ? 'Intact' : 'Codeleted'}
          </span>
        </div>
        <div className="my-3">
          <div className="text-xl font-bold text-slate-900 capitalize">{codeletion.prediction || 'Intact'}</div>
        </div>
        <div>
          <div className="flex justify-between text-[11px] text-slate-500 mb-1 font-medium">
            <span>Confidence</span>
            <span className="font-semibold text-slate-700">{codeletPct}</span>
          </div>
          <div className="w-full bg-slate-100 h-1.5 rounded-full overflow-hidden">
            <div className="bg-indigo-600 h-1.5 rounded-full transition-all duration-500" style={{ width: codeletPct }}></div>
          </div>
        </div>
      </div>
    </div>
  );
}
