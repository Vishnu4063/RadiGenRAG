import React from 'react';
import { 
  LayoutDashboard, 
  Users, 
  FileClock, 
  Activity, 
  Server, 
  Database, 
  Layers, 
  Cpu 
} from 'lucide-react';

export default function LeftSidebar({ 
  currentTab, 
  setCurrentTab, 
  systemHealth, 
  onOpenCaseHistory 
}) {
  const isApiOnline = systemHealth?.status === 'healthy' || systemHealth?.status === 'degraded';
  const isDbOnline = systemHealth?.database_connected ?? true;
  const isChromaOnline = systemHealth?.chroma_connected ?? true;
  const isModelsOnline = systemHealth?.models_loaded ?? true;

  const isAllHealthy = isApiOnline && isDbOnline && isChromaOnline && isModelsOnline;

  return (
    <aside className="w-64 bg-white border-r border-slate-200 flex flex-col justify-between shrink-0 p-4" data-purpose="primary-sidebar">
      {/* Main Nav Links */}
      <nav className="space-y-1.5 font-medium text-sm">
        <button
          onClick={() => setCurrentTab('dashboard')}
          className={`w-full flex items-center px-3.5 py-2.5 rounded-lg gap-3 transition-colors text-left cursor-pointer ${
            currentTab === 'dashboard'
              ? 'bg-blue-50 text-blue-700 font-semibold border border-blue-100/50'
              : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900'
          }`}
        >
          <LayoutDashboard className={`w-5 h-5 ${currentTab === 'dashboard' ? 'text-blue-600' : 'text-slate-400'}`} />
          <span>Dashboard</span>
        </button>

        <button
          onClick={() => setCurrentTab('cohort')}
          className={`w-full flex items-center px-3.5 py-2.5 rounded-lg gap-3 transition-colors text-left cursor-pointer ${
            currentTab === 'cohort'
              ? 'bg-blue-50 text-blue-700 font-semibold border border-blue-100/50'
              : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900'
          }`}
        >
          <Users className={`w-5 h-5 ${currentTab === 'cohort' ? 'text-blue-600' : 'text-slate-400'}`} />
          <span>Cohort Exploration</span>
        </button>

        <button
          onClick={onOpenCaseHistory}
          className="w-full flex items-center px-3.5 py-2.5 rounded-lg text-slate-600 hover:bg-slate-50 hover:text-slate-900 gap-3 transition-colors text-left cursor-pointer"
        >
          <FileClock className="w-5 h-5 text-slate-400" />
          <span>Case History</span>
        </button>

        <button
          onClick={() => setCurrentTab('health')}
          className={`w-full flex items-center px-3.5 py-2.5 rounded-lg gap-3 transition-colors text-left cursor-pointer ${
            currentTab === 'health'
              ? 'bg-blue-50 text-blue-700 font-semibold border border-blue-100/50'
              : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900'
          }`}
        >
          <Activity className={`w-5 h-5 ${currentTab === 'health' ? 'text-blue-600' : 'text-slate-400'}`} />
          <span>System Health</span>
        </button>
      </nav>

      {/* Bottom Status & System Info */}
      <div className="space-y-4 pt-4">
        <div className="bg-slate-50/80 rounded-xl p-3.5 border border-slate-200/80 text-xs">
          <div className="flex items-center space-x-2 font-semibold text-slate-800 mb-2.5">
            <span className={`w-2 h-2 rounded-full ${isAllHealthy ? 'bg-emerald-500 animate-pulse' : 'bg-amber-500'}`}></span>
            <span>System Status</span>
          </div>

          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <div className="flex items-center text-slate-600 space-x-2">
                <Server className="w-3.5 h-3.5 text-slate-400" />
                <span>API</span>
              </div>
              <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                isApiOnline ? 'bg-emerald-100/80 text-emerald-700' : 'bg-red-100 text-red-700'
              }`}>
                {isApiOnline ? 'Online' : 'Offline'}
              </span>
            </div>

            <div className="flex items-center justify-between">
              <div className="flex items-center text-slate-600 space-x-2">
                <Database className="w-3.5 h-3.5 text-slate-400" />
                <span>Database</span>
              </div>
              <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                isDbOnline ? 'bg-emerald-100/80 text-emerald-700' : 'bg-red-100 text-red-700'
              }`}>
                {isDbOnline ? 'Online' : 'Offline'}
              </span>
            </div>

            <div className="flex items-center justify-between">
              <div className="flex items-center text-slate-600 space-x-2">
                <Layers className="w-3.5 h-3.5 text-slate-400" />
                <span>ChromaDB</span>
              </div>
              <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                isChromaOnline ? 'bg-emerald-100/80 text-emerald-700' : 'bg-amber-100 text-amber-700'
              }`}>
                {isChromaOnline ? 'Online' : 'Degraded'}
              </span>
            </div>

            <div className="flex items-center justify-between">
              <div className="flex items-center text-slate-600 space-x-2">
                <Cpu className="w-3.5 h-3.5 text-slate-400" />
                <span>Models</span>
              </div>
              <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                isModelsOnline ? 'bg-emerald-100/80 text-emerald-700' : 'bg-amber-100 text-amber-700'
              }`}>
                {isModelsOnline ? 'Online' : 'Loading'}
              </span>
            </div>
          </div>
        </div>

        <div className="text-[11px] text-slate-400 font-medium px-1 flex items-center justify-between">
          <span>RadGenRAG-Oncology v1.0</span>
          <span className="w-1.5 h-1.5 rounded-full bg-emerald-500"></span>
        </div>
      </div>
    </aside>
  );
}
