import React, { useState, useRef } from 'react';
import { 
  X, 
  FolderUp, 
  Folder, 
  FileCode, 
  AlertCircle, 
  Loader2, 
  CheckCircle2, 
  Layers, 
  FileCheck 
} from 'lucide-react';
import JSZip from 'jszip';
import { uploadScan } from '../api/client';

export default function UploadModal({ isOpen, onClose, onUploadSuccess }) {
  const [folderName, setFolderName] = useState('');
  const [filesList, setFilesList] = useState([]);
  const [isPackaging, setIsPackaging] = useState(false);
  const [packageProgress, setPackageProgress] = useState(0);
  const [packagingStatus, setPackagingStatus] = useState('');
  const [error, setError] = useState(null);

  const folderInputRef = useRef(null);

  if (!isOpen) return null;

  // Classify NIfTI sequence types for clinical badge preview
  const getSequenceBadge = (filename) => {
    const fn = filename.toUpperCase();
    if (fn.includes('T1C') || fn.includes('T1_CONTRAST') || fn.includes('T1-CE')) {
      return { label: 'T1c', color: 'bg-cyan-100 text-cyan-800 border-cyan-200' };
    }
    if (fn.includes('FLAIR')) {
      return { label: 'FLAIR', color: 'bg-purple-100 text-purple-800 border-purple-200' };
    }
    if (fn.includes('T2')) {
      return { label: 'T2', color: 'bg-teal-100 text-teal-800 border-teal-200' };
    }
    if (fn.includes('T1')) {
      return { label: 'T1', color: 'bg-blue-100 text-blue-800 border-blue-200' };
    }
    if (fn.includes('SEG') || fn.includes('TUMOR') || fn.includes('MASK')) {
      return { label: 'Tumor Mask', color: 'bg-amber-100 text-amber-800 border-amber-200' };
    }
    return { label: 'NIfTI', color: 'bg-slate-100 text-slate-700 border-slate-200' };
  };

  const handleFolderChange = (e) => {
    const rawFiles = Array.from(e.target.files || []);
    if (!rawFiles.length) return;

    processFiles(rawFiles);
  };

  const processFiles = (rawFiles) => {
    // Filter to relevant medical files or scan files
    const relevantFiles = rawFiles.filter(f => 
      f.name.endsWith('.nii') || 
      f.name.endsWith('.nii.gz') || 
      f.name.endsWith('.dcm') ||
      f.name.endsWith('.json') ||
      f.name.endsWith('.txt')
    );

    const targetFiles = relevantFiles.length > 0 ? relevantFiles : rawFiles;

    if (!targetFiles.length) {
      setError('No scan files found in selected folder. Expected .nii or .nii.gz sequences.');
      return;
    }

    // Determine folder name
    let detectedFolder = 'Patient_MRI_Folder';
    const firstPath = targetFiles[0]?.webkitRelativePath;
    if (firstPath && firstPath.includes('/')) {
      detectedFolder = firstPath.split('/')[0];
    } else if (targetFiles[0]?.name) {
      // Derive from file prefix e.g. UCSF-PDGM-0391_T1.nii -> UCSF-PDGM-0391_nifti
      const prefix = targetFiles[0].name.split('_')[0];
      detectedFolder = `${prefix}_nifti`;
    }

    setFolderName(detectedFolder);
    setFilesList(targetFiles);
    setError(null);
  };

  // Drag and drop handler
  const handleDragOver = (e) => {
    e.preventDefault();
  };

  const handleDrop = async (e) => {
    e.preventDefault();
    const items = e.dataTransfer.items;
    
    if (items && items.length > 0) {
      const allFiles = [];
      let rootFolderName = '';

      const traverseFileTree = (item, path = '') => {
        return new Promise((resolve) => {
          if (item.isFile) {
            item.file((file) => {
              allFiles.push(file);
              resolve();
            });
          } else if (item.isDirectory) {
            if (!rootFolderName) rootFolderName = item.name;
            const dirReader = item.createReader();
            dirReader.readEntries(async (entries) => {
              for (const entry of entries) {
                await traverseFileTree(entry, `${path}${item.name}/`);
              }
              resolve();
            });
          } else {
            resolve();
          }
        });
      };

      for (let i = 0; i < items.length; i++) {
        const item = items[i].webkitGetAsEntry ? items[i].webkitGetAsEntry() : null;
        if (item) {
          await traverseFileTree(item);
        }
      }

      if (allFiles.length > 0) {
        if (rootFolderName) setFolderName(rootFolderName);
        processFiles(allFiles);
        return;
      }
    }

    // Fallback to standard dataTransfer.files
    const droppedFiles = Array.from(e.dataTransfer.files || []);
    if (droppedFiles.length > 0) {
      processFiles(droppedFiles);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!filesList.length) {
      setError('Please select a folder containing patient MRI scans');
      return;
    }

    try {
      setIsPackaging(true);
      setError(null);
      setPackagingStatus('Packaging scan files into medical archive...');
      setPackageProgress(20);

      // Create JSZip archive containing all files from folder
      const zip = new JSZip();
      const folderInZip = zip.folder(folderName) || zip;

      filesList.forEach((file) => {
        folderInZip.file(file.name, file);
      });

      setPackageProgress(50);
      setPackagingStatus(`Compressing ${filesList.length} files into ${folderName}.zip...`);

      const zipBlob = await zip.generateAsync(
        { type: 'blob', compression: 'DEFLATE', compressionOptions: { level: 6 } },
        (metadata) => {
          setPackageProgress(50 + Math.round(metadata.percent * 0.3));
        }
      );

      setPackagingStatus('Uploading archive to backend processing pipeline...');
      setPackageProgress(85);

      // Create File from Blob
      const zipFile = new File([zipBlob], `${folderName}.zip`, { type: 'application/zip' });

      // Call API upload
      const res = await uploadScan(zipFile);

      setPackageProgress(100);
      setPackagingStatus('Folder uploaded successfully!');

      setTimeout(() => {
        onUploadSuccess(res.case_id);
        onClose();
      }, 500);

    } catch (err) {
      console.error('Packaging/Upload failed:', err);
      setError(err.message || 'Failed to package and upload folder');
    } finally {
      setIsPackaging(false);
    }
  };

  const totalSizeMB = (
    filesList.reduce((acc, f) => acc + (f.size || 0), 0) / (1024 * 1024)
  ).toFixed(2);

  return (
    <div className="fixed inset-0 z-50 bg-slate-900/40 backdrop-blur-xs flex items-center justify-center p-4">
      <div className="bg-white rounded-2xl shadow-xl border border-slate-200 max-w-xl w-full overflow-hidden animate-in fade-in zoom-in-95 duration-150">
        {/* Header */}
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-100 bg-slate-50/50">
          <div className="flex items-center space-x-2.5 text-blue-600">
            <FolderUp className="w-5 h-5" />
            <div>
              <h3 className="font-bold text-sm text-slate-900">Upload Patient Scan Folder</h3>
              <p className="text-[11px] text-slate-500 font-normal">
                Upload entire directory containing multiparametric NIfTI scans (T1, T1c, T2, FLAIR, Mask)
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            disabled={isPackaging}
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-600 hover:bg-slate-100 transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="p-6 space-y-4 text-xs">
          {error && (
            <div className="bg-red-50 border border-red-200 text-red-700 p-3 rounded-xl flex items-start space-x-2">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          {/* Folder Select Dropzone */}
          <div
            onClick={() => folderInputRef.current?.click()}
            onDragOver={handleDragOver}
            onDrop={handleDrop}
            className={`border-2 border-dashed rounded-xl p-6 text-center cursor-pointer transition-all ${
              filesList.length > 0 
                ? 'border-blue-400 bg-blue-50/30' 
                : 'border-slate-300 hover:border-blue-500 bg-slate-50/50 hover:bg-blue-50/20'
            }`}
          >
            {/* Native directory input with webkitdirectory attribute */}
            <input
              type="file"
              ref={folderInputRef}
              onChange={handleFolderChange}
              webkitdirectory=""
              directory=""
              multiple
              className="hidden"
            />

            <FolderUp className="w-10 h-10 text-blue-600 mx-auto mb-2" />
            <p className="font-bold text-sm text-slate-800 mb-1">
              {folderName ? `Folder: ${folderName}` : 'Click to select patient folder or drag & drop directory'}
            </p>
            <p className="text-[11px] text-slate-500">
              Selects entire directory (e.g. <span className="font-mono text-slate-700">UCSF-PDGM-0391_nifti</span>) with all 6+ MRI files
            </p>
          </div>

          {/* Files List Preview */}
          {filesList.length > 0 && (
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs font-semibold text-slate-800">
                <span className="flex items-center space-x-1.5">
                  <Folder className="w-4 h-4 text-blue-600" />
                  <span>{folderName}</span>
                  <span className="text-slate-400 font-normal">({filesList.length} files detected)</span>
                </span>
                <span className="text-slate-500 font-medium">Total: {totalSizeMB} MB</span>
              </div>

              <div className="max-h-44 overflow-y-auto border border-slate-200 rounded-xl divide-y divide-slate-100 bg-slate-50/40">
                {filesList.map((file, idx) => {
                  const badge = getSequenceBadge(file.name);
                  return (
                    <div key={idx} className="px-3.5 py-2 flex items-center justify-between text-[11px] hover:bg-white transition-colors">
                      <div className="flex items-center space-x-2.5 truncate pr-2">
                        <FileCode className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                        <span className="font-medium text-slate-700 truncate">{file.name}</span>
                      </div>
                      <div className="flex items-center space-x-2 shrink-0">
                        <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold border ${badge.color}`}>
                          {badge.label}
                        </span>
                        <span className="text-slate-400 text-[10px]">
                          {(file.size / (1024 * 1024)).toFixed(1)} MB
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Packaging / Uploading Progress */}
          {isPackaging && (
            <div className="bg-blue-50 border border-blue-200/80 rounded-xl p-3.5 space-y-2 animate-in fade-in">
              <div className="flex items-center justify-between text-xs font-semibold text-blue-900">
                <div className="flex items-center space-x-2">
                  <Loader2 className="w-3.5 h-3.5 animate-spin text-blue-600" />
                  <span>{packagingStatus}</span>
                </div>
                <span>{packageProgress}%</span>
              </div>
              <div className="w-full bg-blue-200/60 h-1.5 rounded-full overflow-hidden">
                <div 
                  className="bg-blue-600 h-1.5 rounded-full transition-all duration-300"
                  style={{ width: `${packageProgress}%` }}
                />
              </div>
            </div>
          )}

          {/* Pipeline Note */}
          <div className="bg-slate-50 p-3 rounded-xl border border-slate-200/60 text-slate-600 space-y-1">
            <div className="flex items-center space-x-1.5 font-semibold text-slate-800">
              <FileCheck className="w-3.5 h-3.5 text-emerald-600" />
              <span>Automated Sequence Matching</span>
            </div>
            <p className="text-[11px] text-slate-500">
              The backend will extract the patient ID prefix, register isotropic T1/T1c/T2/FLAIR volumes, compute radiomics texture features, and run Grad-CAM 3D inference.
            </p>
          </div>

          {/* Action Buttons */}
          <div className="pt-2 flex items-center justify-end space-x-2.5">
            <button
              type="button"
              onClick={onClose}
              disabled={isPackaging}
              className="px-4 py-2 border border-slate-200 text-slate-700 hover:bg-slate-50 rounded-lg font-medium cursor-pointer transition-colors"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={isPackaging || filesList.length === 0}
              className="inline-flex items-center space-x-1.5 px-5 py-2 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-400 text-white rounded-lg font-semibold shadow-xs cursor-pointer transition-all"
            >
              {isPackaging ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  <span>Processing Folder...</span>
                </>
              ) : (
                <>
                  <FolderUp className="w-4 h-4" />
                  <span>Upload Folder &amp; Start Analysis</span>
                </>
              )}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
