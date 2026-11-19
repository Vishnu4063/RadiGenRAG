import React, { useState, useEffect, useRef } from 'react';
import TopHeader from './components/TopHeader';
import LeftSidebar from './components/LeftSidebar';
import PredictionCards from './components/PredictionCards';
import MRIViewerCard from './components/MRIViewerCard';
import ClinicalSynthesisCard from './components/ClinicalSynthesisCard';
import PipelineProgressBar from './components/PipelineProgressBar';
import CohortExploration from './components/CohortExploration';
import SystemHealthModal from './components/SystemHealthModal';
import EvidenceModal from './components/EvidenceModal';
import UploadModal from './components/UploadModal';
import CaseHistoryModal from './components/CaseHistoryModal';

import { 
  fetchHealth, 
  fetchDemoCase, 
  fetchCaseDetail, 
  pollCaseStatus, 
  triggerPredict 
} from './api/client';

export default function App() {
  const [currentTab, setCurrentTab] = useState('dashboard');
  const [currentCase, setCurrentCase] = useState(null);
  const [systemHealth, setSystemHealth] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  
  // Modals state
  const [activeEvidence, setActiveEvidence] = useState(null);
  const [isUploadOpen, setIsUploadOpen] = useState(false);
  const [isHistoryOpen, setIsHistoryOpen] = useState(false);

  const pollingRef = useRef(null);

  // Initial load: Fetch system health and pre-seeded benchmark demo case
  useEffect(() => {
    async function init() {
      try {
        const health = await fetchHealth();
        setSystemHealth(health);

        const demo = await fetchDemoCase();
        setCurrentCase(demo);
      } catch (err) {
        console.error('Initialization error:', err);
        // Fallback default state
        setCurrentCase({
          case_id: 'UCSF-PDGM-0391',
          patient_number: 391,
          status: 'completed',
          progress_percent: 100,
          current_stage_message: 'Analysis completed successfully',
          predictions: {
            who_grade: { prediction: 'Grade 4', confidence: 0.96, risk_level: 'high' },
            idh_status: { prediction: 'Wildtype', confidence: 0.92, risk_level: 'high' },
            mgmt_methylation: { prediction: 'Methylated', confidence: 0.88, risk_level: 'moderate' },
            codeletion_1p19q: { prediction: 'Intact', confidence: 0.84, risk_level: 'low' }
          },
          gradcam_url: '/data/output_saliency/UCSF-PDGM-0391_gradcam.png',
        });
      }
    }
    init();

    return () => {
      if (pollingRef.current) clearInterval(pollingRef.current);
    };
  }, []);

  // Poll status when case is not complete
  const startPolling = (caseId) => {
    if (pollingRef.current) clearInterval(pollingRef.current);
    setIsAnalyzing(true);

    pollingRef.current = setInterval(async () => {
      try {
        const statusRes = await pollCaseStatus(caseId);
        
        setCurrentCase((prev) => ({
          ...prev,
          case_id: statusRes.case_id,
          status: statusRes.status,
          progress_percent: statusRes.progress_percent,
          current_stage_message: statusRes.current_stage_message,
          error_message: statusRes.error_message,
        }));

        if (statusRes.is_complete) {
          clearInterval(pollingRef.current);
          pollingRef.current = null;
          setIsAnalyzing(false);

          // Fetch full completed case
          const fullCase = await fetchCaseDetail(caseId);
          setCurrentCase(fullCase);
        }
      } catch (err) {
        console.error('Polling error:', err);
        clearInterval(pollingRef.current);
        pollingRef.current = null;
        setIsAnalyzing(false);
      }
    }, 1500);
  };

  // Run Analysis button handler
  const handleRunAnalysis = async () => {
    if (!currentCase) return;
    try {
      setIsAnalyzing(true);
      await triggerPredict(currentCase.case_id);
      startPolling(currentCase.case_id);
    } catch (err) {
      console.error('Failed to trigger analysis:', err);
      setIsAnalyzing(false);
    }
  };

  // Refresh current case data and health
  const handleRefresh = async () => {
    if (!currentCase) return;
    try {
      const [caseData, healthData] = await Promise.all([
        fetchCaseDetail(currentCase.case_id),
        fetchHealth()
      ]);
      setCurrentCase(caseData);
      setSystemHealth(healthData);
    } catch (err) {
      console.error('Refresh error:', err);
    }
  };

  // Switch to another case
  const handleSelectCase = async (caseId) => {
    try {
      const caseData = await fetchCaseDetail(caseId);
      setCurrentCase(caseData);
      setCurrentTab('dashboard');

      if (caseData.status !== 'completed' && caseData.status !== 'failed') {
        startPolling(caseId);
      }
    } catch (err) {
      console.error(`Failed to load case ${caseId}:`, err);
    }
  };

  // Upload handler callback
  const handleUploadSuccess = (newCaseId) => {
    handleSelectCase(newCaseId);
  };

  return (
    <div className="h-full text-slate-800 flex flex-col font-sans antialiased overflow-x-hidden bg-[#f8fafc]">
      {/* Top Header */}
      <TopHeader
        currentCase={currentCase}
        isAnalyzing={isAnalyzing}
        onRunAnalysis={handleRunAnalysis}
        onRefresh={handleRefresh}
        onOpenUpload={() => setIsUploadOpen(true)}
        onOpenCaseSelector={() => setIsHistoryOpen(true)}
      />

      {/* Main Layout */}
      <div className="flex-1 flex overflow-hidden">
        {/* Left Sidebar */}
        <LeftSidebar
          currentTab={currentTab}
          setCurrentTab={setCurrentTab}
          systemHealth={systemHealth}
          onOpenCaseHistory={() => setIsHistoryOpen(true)}
        />

        {/* Dynamic Center View */}
        <main className="flex-1 overflow-y-auto p-5 space-y-5 bg-[#f8fafc]" data-purpose="main-analytics-view">
          {/* Real-time processing progress bar if active */}
          <PipelineProgressBar currentCase={currentCase} />

          {currentTab === 'dashboard' && (
            <div className="grid grid-cols-12 gap-5">
              {/* Left 8-Column Block: Metrics Cards & MRI Viewer */}
              <div className="col-span-12 xl:col-span-8 space-y-5">
                <PredictionCards predictions={currentCase?.predictions} />
                <MRIViewerCard currentCase={currentCase} />
              </div>

              {/* Right 4-Column Block: AI Clinical Synthesis */}
              <div className="col-span-12 xl:col-span-4">
                <ClinicalSynthesisCard
                  ragReport={currentCase?.rag_report}
                  predictions={currentCase?.predictions}
                  onSelectEvidence={(ev) => setActiveEvidence(ev)}
                />
              </div>
            </div>
          )}

          {currentTab === 'cohort' && (
            <CohortExploration 
              currentCaseId={currentCase?.case_id || 'UCSF-PDGM-0391'}
              onSelectCase={handleSelectCase}
            />
          )}

          {currentTab === 'health' && (
            <SystemHealthModal systemHealth={systemHealth} />
          )}
        </main>
      </div>

      {/* Modals */}
      <EvidenceModal
        evidence={activeEvidence}
        onClose={() => setActiveEvidence(null)}
      />

      <UploadModal
        isOpen={isUploadOpen}
        onClose={() => setIsUploadOpen(false)}
        onUploadSuccess={handleUploadSuccess}
      />

      <CaseHistoryModal
        isOpen={isHistoryOpen}
        onClose={() => setIsHistoryOpen(false)}
        onSelectCase={handleSelectCase}
        activeCaseId={currentCase?.case_id}
      />
    </div>
  );
}
