import React, { useEffect, useState } from 'react';
import { 
  ScatterChart, 
  Scatter, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  ResponsiveContainer, 
  Cell, 
  ZAxis 
} from 'recharts';
import { fetchClusters } from '../api/client';
import { Users, Info, Sparkles, Filter, Loader2 } from 'lucide-react';

export default function CohortExploration({ currentCaseId, onSelectCase }) {
  const [data, setData] = useState([]);
  const [loading, setLoading] = useState(true);
  const [filterGrade, setFilterGrade] = useState('ALL');

  useEffect(() => {
    let isMounted = true;
    async function loadData() {
      setLoading(true);
      const res = await fetchClusters(currentCaseId);
      if (isMounted) {
        setData(res.clusters || []);
        setLoading(false);
      }
    }
    loadData();
    return () => {
      isMounted = false;
    };
  }, [currentCaseId]);

  const filteredData = data.filter((pt) => {
    if (filterGrade === 'ALL') return true;
    return pt.who_grade === filterGrade;
  });

  const getPointColor = (pt) => {
    if (pt.is_current_case) return '#2563eb'; // Bright Blue for active case
    if (pt.who_grade === 'Grade 4') return '#ef4444'; // Red for Grade 4
    if (pt.who_grade === 'Grade 3') return '#f59e0b'; // Amber for Grade 3
    return '#10b981'; // Green for Grade 2
  };

  const CustomTooltip = ({ active, payload }) => {
    if (active && payload && payload.length) {
      const pt = payload[0].payload;
      return (
        <div className="bg-white p-3 rounded-xl border border-slate-200 shadow-md text-xs space-y-1">
          <div className="font-bold text-slate-900 flex items-center justify-between gap-3">
            <span>{pt.case_id}</span>
            {pt.is_current_case && (
              <span className="px-1.5 py-0.5 rounded text-[10px] bg-blue-100 text-blue-700 font-semibold">
                Current Case
              </span>
            )}
          </div>
          <div className="text-slate-600">
            <span>WHO Grade: </span>
            <strong className="text-slate-800">{pt.who_grade}</strong>
          </div>
          <div className="text-slate-600">
            <span>IDH Status: </span>
            <strong className="text-slate-800">{pt.idh_status}</strong>
          </div>
          <div className="text-slate-600">
            <span>MGMT: </span>
            <strong className="text-slate-800">{pt.mgmt_status}</strong>
          </div>
          <div className="text-slate-400 text-[10px] pt-1 border-t border-slate-100">
            t-SNE / PCA: ({pt.x.toFixed(2)}, {pt.y.toFixed(2)})
          </div>
        </div>
      );
    }
    return null;
  };

  return (
    <div className="bg-white rounded-xl border border-slate-200 shadow-xs p-6 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-100">
        <div>
          <div className="flex items-center space-x-2 text-blue-600">
            <Users className="w-5 h-5" />
            <h2 className="text-lg font-bold text-slate-900">2D Cohort Cluster Analysis (PCA / t-SNE)</h2>
          </div>
          <p className="text-xs text-slate-500 mt-1">
            Visualizing the multidimensional radiomic feature space across 330 patient profiles.
          </p>
        </div>

        {/* Filter Controls */}
        <div className="flex items-center space-x-3 text-xs">
          <div className="flex items-center space-x-1.5 text-slate-500 font-medium">
            <Filter className="w-3.5 h-3.5" />
            <span>Filter Grade:</span>
          </div>
          <div className="inline-flex rounded-lg bg-slate-100 p-0.5">
            {['ALL', 'Grade 4', 'Grade 3', 'Grade 2'].map((g) => (
              <button
                key={g}
                onClick={() => setFilterGrade(g)}
                className={`px-3 py-1 text-xs font-semibold rounded-md transition-all cursor-pointer ${
                  filterGrade === g
                    ? 'bg-slate-900 text-white shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {g}
              </button>
            ))}
          </div>
        </div>
      </div>

      {loading ? (
        <div className="h-[480px] flex flex-col items-center justify-center space-y-2 text-slate-400">
          <Loader2 className="w-8 h-8 animate-spin text-blue-600" />
          <span className="text-xs font-medium">Computing 2D PCA Projections from /api/clusters...</span>
        </div>
      ) : (
        <div className="h-[480px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
              <XAxis 
                type="number" 
                dataKey="x" 
                name="Component 1" 
                tick={{ fontSize: 11, fill: '#94a3b8' }}
                stroke="#cbd5e1" 
              />
              <YAxis 
                type="number" 
                dataKey="y" 
                name="Component 2" 
                tick={{ fontSize: 11, fill: '#94a3b8' }}
                stroke="#cbd5e1" 
              />
              <ZAxis range={[50, 200]} />
              <Tooltip content={<CustomTooltip />} />
              <Scatter 
                data={filteredData} 
                onClick={(node) => {
                  const targetId = node?.case_id || node?.payload?.case_id;
                  if (targetId && onSelectCase) onSelectCase(targetId);
                }}
                className="cursor-pointer"
              >
                {filteredData.map((entry, index) => (
                  <Cell 
                    key={`cell-${index}`} 
                    fill={getPointColor(entry)} 
                    stroke={entry.is_current_case ? '#1d4ed8' : '#ffffff'}
                    strokeWidth={entry.is_current_case ? 3 : 1}
                  />
                ))}
              </Scatter>
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Cohort Legend */}
      <div className="flex flex-wrap items-center justify-between gap-4 pt-3 border-t border-slate-100 text-xs">
        <div className="flex items-center space-x-5">
          <div className="flex items-center space-x-2">
            <span className="w-3 h-3 rounded-full bg-blue-600 ring-2 ring-blue-300"></span>
            <span className="font-semibold text-slate-800">Active Case ({currentCaseId})</span>
          </div>
          <div className="flex items-center space-x-2">
            <span className="w-3 h-3 rounded-full bg-red-500"></span>
            <span className="text-slate-600">WHO Grade 4 (GBM)</span>
          </div>
          <div className="flex items-center space-x-2">
            <span className="w-3 h-3 rounded-full bg-amber-500"></span>
            <span className="text-slate-600">WHO Grade 3</span>
          </div>
          <div className="flex items-center space-x-2">
            <span className="w-3 h-3 rounded-full bg-emerald-500"></span>
            <span className="text-slate-600">WHO Grade 2</span>
          </div>
        </div>

        <div className="text-[11px] text-slate-400">
          Showing {filteredData.length} of {data.length} cohort patient points. Click any node to inspect.
        </div>
      </div>
    </div>
  );
}
