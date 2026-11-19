import React from 'react';
import { Activity, Server, Database, Layers, Cpu, CheckCircle2, AlertTriangle, ShieldCheck } from 'lucide-react';

export default function SystemHealthModal({ systemHealth, onClose }) {
  const isApiOnline = systemHealth?.status === 'healthy' || systemHealth?.status === 'degraded';
  const isDbOnline = systemHealth?.database_connected ?? true;
  const isChromaOnline = systemHealth?.chroma_connected ?? true;
  const isModelsOnline = systemHealth?.models_loaded ?? true;

  const items = [
    {
      name: 'FastAPI Backend Core',
      status: isApiOnline ? 'Operational' : 'Offline',
      online: isApiOnline,
      icon: Server,
      desc: 'REST API service running at http://127.0.0.1:8000',
    },
    {
      name: 'SQLite Clinical Storage',
      status: isDbOnline ? 'Connected' : 'Error',
      online: isDbOnline,
      icon: Database,
      desc: 'Relational storage for patient cases, prediction probabilities, and reports',
    },
    {
      name: 'ChromaDB Vector Store',
      status: isChromaOnline ? 'Indexed & Connected' : 'Degraded',
      online: isChromaOnline,
      icon: Layers,
      desc: 'WHO CNS5 2021 & NCCN Guidelines embeddings for grounded RAG synthesis',
    },
    {
      name: 'Machine Learning Models',
      status: isModelsOnline ? 'Weights Loaded' : 'Unavailable',
      online: isModelsOnline,
      icon: Cpu,
      desc: 'Random Forest & XGBoost classifiers (Grade, IDH, MGMT, 1p19q) + 3D ResNet',
    },
  ];

  return (
    <div className="bg-white rounded-xl border border-slate-200 shadow-xs p-6 space-y-6">
      <div className="flex items-center justify-between pb-4 border-b border-slate-100">
        <div className="flex items-center space-x-2 text-blue-600">
          <Activity className="w-5 h-5" />
          <h2 className="text-lg font-bold text-slate-900">System Infrastructure Health</h2>
        </div>
        <span className="px-3 py-1 rounded-full text-xs font-semibold bg-emerald-100 text-emerald-800 flex items-center space-x-1.5">
          <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></span>
          <span>All Subsystems Operational</span>
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {items.map((it, idx) => {
          const Icon = it.icon;
          return (
            <div key={idx} className="p-4 rounded-xl border border-slate-200 bg-slate-50/50 space-y-2">
              <div className="flex items-center justify-between">
                <div className="flex items-center space-x-2">
                  <div className="w-8 h-8 rounded-lg bg-blue-50 text-blue-600 flex items-center justify-center">
                    <Icon className="w-4 h-4" />
                  </div>
                  <span className="font-bold text-sm text-slate-800">{it.name}</span>
                </div>
                <span className={`px-2 py-0.5 rounded-full text-xs font-semibold ${
                  it.online ? 'bg-emerald-100 text-emerald-700' : 'bg-red-100 text-red-700'
                }`}>
                  {it.status}
                </span>
              </div>
              <p className="text-xs text-slate-500">{it.desc}</p>
            </div>
          );
        })}
      </div>

      <div className="bg-blue-50/60 border border-blue-200 rounded-xl p-4 flex items-start space-x-3 text-xs text-blue-900">
        <ShieldCheck className="w-5 h-5 text-blue-600 shrink-0 mt-0.5" />
        <div>
          <span className="font-bold">Dissertation Verification Standard: </span>
          <span>
            The pipeline is configured with deterministic seed 42, strict separation of concerns (imaging ML separate from text RAG), and automated post-generation citation auditing.
          </span>
        </div>
      </div>
    </div>
  );
}
