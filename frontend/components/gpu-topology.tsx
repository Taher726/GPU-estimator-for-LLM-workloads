'use client';

import React from 'react';
import { EstimateResponse } from '@/lib/types';

interface GPUTopologyProps {
  result: EstimateResponse;
  gpuName: string;
  gpuImageUrl?: string;
}

interface GPUBlock {
  id: number;
  replicaGroup: number;
  tpGroup: number;
}

export default function GPUTopology({ result, gpuName, gpuImageUrl }: GPUTopologyProps) {
  if (!result.memory) return null;

  const { n_gpus, tp, replicas, memory } = result;

  // Generate GPU blocks with replica and TP group assignments
  const gpuBlocks: GPUBlock[] = [];
  for (let i = 0; i < n_gpus; i++) {
    gpuBlocks.push({
      id: i,
      replicaGroup: Math.floor(i / tp),
      tpGroup: i % tp
    });
  }

  // Group GPUs by replica
  const replicaGroups: GPUBlock[][] = [];
  for (let r = 0; r < replicas; r++) {
    replicaGroups.push(gpuBlocks.filter(gpu => gpu.replicaGroup === r));
  }

  // Calculate memory percentages
  const { usable_gb, weights_gb, kv_gb, overhead_gb, free_gb } = memory;
  const weightsPercent = (weights_gb / usable_gb) * 100;
  const kvPercent = (kv_gb / usable_gb) * 100;
  const overheadPercent = (overhead_gb / usable_gb) * 100;
  const freePercent = Math.max(0, (free_gb / usable_gb) * 100);
  
  const utilizationPercent = Math.min(100, weightsPercent + kvPercent + overheadPercent);

  return (
    <div className="bg-white dark:bg-[#1e293b] border border-gray-200 dark:border-[#334155] rounded-lg p-6 space-y-6">
      {/* Header */}
      <div className="flex items-center gap-3">
        <svg className="w-6 h-6 text-blue-600 dark:text-blue-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
          <path strokeLinecap="round" strokeLinejoin="round" d="M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m18-6h-2m2 6h-2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2zM9 9h6v6H9V9z" />
        </svg>
        <h3 className="text-lg font-semibold text-gray-900 dark:text-[#e2e8f0]">GPU Topology</h3>
      </div>

      {/* Topology Visualization */}
      <div className="space-y-8">
        {replicaGroups.map((group, replicaIdx) => {
          // Determine grid layout based on GPU count
          const gpuCount = group.length;
          let cols = 1;
          let rows = 1;
          
          if (gpuCount === 1) {
            cols = 1; rows = 1;
          } else if (gpuCount === 2) {
            cols = 2; rows = 1;
          } else if (gpuCount <= 4) {
            cols = 2; rows = 2;
          } else if (gpuCount <= 8) {
            cols = 4; rows = 2;
          } else {
            cols = 4; rows = Math.ceil(gpuCount / 4);
          }

          return (
            <div key={replicaIdx} className="space-y-4">
              {/* Replica label for multi-replica setups */}
              {replicas > 1 && (
                <div className="text-sm text-gray-600 dark:text-gray-400 font-medium">
                  Replica {replicaIdx}
                </div>
              )}

              {/* GPU Grid with connection lines */}
              <div className="relative flex flex-col items-center gap-6">
                {Array.from({ length: rows }).map((_, rowIdx) => {
                  const startIdx = rowIdx * cols;
                  const endIdx = Math.min(startIdx + cols, gpuCount);
                  const rowGPUs = group.slice(startIdx, endIdx);

                  return (
                    <div key={rowIdx} className="relative">
                      {/* Row of GPUs */}
                      <div className="flex items-center gap-6">
                        {rowGPUs.map((gpu, colIdx) => (
                          <React.Fragment key={gpu.id}>
                            {/* GPU Block */}
                            <div className="border-2 border-gray-300 dark:border-[#334155] rounded-lg bg-white dark:bg-[#1e293b] overflow-hidden" style={{ width: '280px' }}>
                              {/* GPU Icon and Info */}
                              <div className="flex items-start gap-3 p-3 border-b border-gray-200 dark:border-[#334155]">
                                {/* GPU Image/Icon */}
                                <div className="flex-shrink-0">
                                  {gpuImageUrl ? (
                                    <img 
                                      src={gpuImageUrl} 
                                      alt={gpuName}
                                      className="w-14 h-14 object-contain"
                                    />
                                  ) : (
                                    <svg className="w-14 h-14 text-gray-700 dark:text-[#94a3b8]" viewBox="0 0 64 64" fill="none" stroke="currentColor" strokeWidth={2}>
                                      <rect x="8" y="20" width="48" height="28" rx="2" />
                                      <rect x="12" y="24" width="12" height="8" rx="1" />
                                      <rect x="12" y="36" width="12" height="8" rx="1" />
                                      <rect x="28" y="24" width="12" height="8" rx="1" />
                                      <rect x="28" y="36" width="12" height="8" rx="1" />
                                      <rect x="44" y="24" width="8" height="20" rx="1" />
                                      <line x1="4" y1="32" x2="8" y2="32" />
                                      <line x1="4" y1="36" x2="8" y2="36" />
                                    </svg>
                                  )}
                                </div>

                                {/* GPU Details */}
                                <div className="flex-1 min-w-0">
                                  <div className="font-semibold text-gray-900 dark:text-[#e2e8f0] text-base">GPU {gpu.id}</div>
                                  <div className="text-xs text-gray-600 dark:text-[#94a3b8] mt-0.5">{gpuName}</div>
                                  <div className="text-xs text-gray-500 dark:text-[#94a3b8] mt-0.5">{usable_gb.toFixed(1)} GB</div>
                                </div>
                              </div>

                              {/* Memory Bar and Stats */}
                              <div className="p-3 space-y-2">
                                <div>
                                  <div className="flex justify-between items-baseline mb-1.5">
                                    <span className="text-xs font-medium text-gray-900 dark:text-[#e2e8f0]">
                                      {(usable_gb - free_gb).toFixed(1)} / {usable_gb.toFixed(1)} GB
                                    </span>
                                    <span className="text-xs text-gray-600 dark:text-[#94a3b8]">
                                      {utilizationPercent.toFixed(1)}%
                                    </span>
                                  </div>

                                  {/* Memory Bar */}
                                  <div className="h-5 w-full border border-gray-300 dark:border-[#334155] flex overflow-hidden rounded">
                                    <div className="bg-blue-500 h-full" style={{ width: `${weightsPercent}%` }} title={`Weights: ${weights_gb.toFixed(1)} GB`} />
                                    <div className="bg-purple-500 h-full" style={{ width: `${kvPercent}%` }} title={`KV Cache: ${kv_gb.toFixed(1)} GB`} />
                                    <div className="bg-orange-500 h-full" style={{ width: `${overheadPercent}%` }} title={`Overhead: ${overhead_gb.toFixed(1)} GB`} />
                                    <div className="bg-gray-200 dark:bg-gray-600 h-full" style={{ width: `${freePercent}%` }} title={`Free: ${free_gb.toFixed(1)} GB`} />
                                  </div>
                                </div>

                                {/* Legend - Compact */}
                                <div className="grid grid-cols-2 gap-x-2 gap-y-1 text-xs">
                                  <div className="flex items-center gap-1">
                                    <div className="w-2.5 h-2.5 bg-blue-500 rounded-sm"></div>
                                    <span className="text-gray-700 dark:text-[#94a3b8] text-[10px]">W {weights_gb.toFixed(1)}GB</span>
                                  </div>
                                  <div className="flex items-center gap-1">
                                    <div className="w-2.5 h-2.5 bg-purple-500 rounded-sm"></div>
                                    <span className="text-gray-700 dark:text-[#94a3b8] text-[10px]">KV {kv_gb.toFixed(1)}GB</span>
                                  </div>
                                  <div className="flex items-center gap-1">
                                    <div className="w-2.5 h-2.5 bg-orange-500 rounded-sm"></div>
                                    <span className="text-gray-700 dark:text-[#94a3b8] text-[10px]">OH {overhead_gb.toFixed(1)}GB</span>
                                  </div>
                                  <div className="flex items-center gap-1">
                                    <div className="w-2.5 h-2.5 bg-gray-200 dark:bg-gray-600 rounded-sm border border-gray-300 dark:border-[#334155]"></div>
                                    <span className="text-gray-700 dark:text-[#94a3b8] text-[10px]">Free {free_gb.toFixed(1)}GB</span>
                                  </div>
                                </div>
                              </div>
                            </div>

                            {/* Horizontal connection line (if not last in row) */}
                            {colIdx < rowGPUs.length - 1 && (
                              <div className="h-0.5 w-8 bg-blue-500 dark:bg-blue-400"></div>
                            )}
                          </React.Fragment>
                        ))}
                      </div>

                      {/* Vertical connection lines to next row */}
                      {rowIdx < rows - 1 && (
                        <div className="absolute left-1/2 -translate-x-1/2 top-full">
                          <div className="w-0.5 h-6 bg-blue-500 dark:bg-blue-400"></div>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
