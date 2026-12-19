'use client';

import { useState } from 'react';
import { DeploymentOption, GPU } from '@/lib/types';
import GPUTopology from './gpu-topology';
import DeploymentSummary from './deployment-summary';
import PerformanceMetrics from './performance-metrics';
import StatusMessages from './status-messages';

interface DeploymentOptionsProps {
  options: DeploymentOption[];
  gpus: GPU[];
  modelName: string;
}

export default function DeploymentOptions({ options, gpus, modelName }: DeploymentOptionsProps) {
  const [selectedOptionIndex, setSelectedOptionIndex] = useState(0);

  if (options.length === 0) {
    return (
      <div className="bg-white dark:bg-[#1e293b] border border-gray-200 dark:border-[#334155] rounded-lg p-6">
        <div className="text-center text-gray-600 dark:text-[#94a3b8]">
          No viable deployment options found with your GPU inventory.
        </div>
      </div>
    );
  }

  const selectedOption = options[selectedOptionIndex];
  const gpu = gpus.find(g => g.id === selectedOption.gpu_id);

  return (
    <div className="space-y-6">
      {/* Options Selector */}
      <div className="bg-white dark:bg-[#1e293b] border border-gray-200 dark:border-[#334155] rounded-lg p-6">
        <div className="flex items-center gap-3 mb-4">
          <svg className="w-6 h-6 text-blue-600 dark:text-blue-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2m-3 7h3m-3 4h3m-6-4h.01M9 16h.01" />
          </svg>
          <h3 className="text-lg font-semibold text-gray-900 dark:text-[#e2e8f0]">
            Deployment Options ({options.length} found)
          </h3>
        </div>

        <div className="space-y-2">
          {options.map((option, index) => (
            <button
              key={index}
              onClick={() => setSelectedOptionIndex(index)}
              className={`w-full text-left p-4 rounded-lg border-2 transition-all ${
                selectedOptionIndex === index
                  ? 'border-blue-500 dark:border-blue-400 bg-blue-50 dark:bg-blue-900/20'
                  : 'border-gray-200 dark:border-[#334155] hover:border-gray-300 dark:hover:border-[#475569]'
              }`}
            >
              <div className="flex items-start justify-between gap-4">
                <div className="flex-1">
                  <div className="flex items-center gap-2 mb-1">
                    <span className="inline-flex items-center justify-center w-6 h-6 rounded-full bg-blue-600 dark:bg-blue-500 text-white text-xs font-bold">
                      {option.rank}
                    </span>
                    <span className="font-semibold text-gray-900 dark:text-[#e2e8f0]">
                      {option.n_gpus}× {option.gpu_name}
                    </span>
                    {option.tp > 1 && (
                      <span className="px-2 py-0.5 text-xs rounded bg-purple-100 dark:bg-purple-900/30 text-purple-700 dark:text-purple-300">
                        TP={option.tp}
                      </span>
                    )}
                  </div>
                  <div className="text-sm text-gray-600 dark:text-[#94a3b8] mb-2">
                    {option.reason}
                  </div>
                  <div className="flex flex-wrap gap-3 text-xs">
                    {option.estimate.throughput_tok_s && (
                      <div className="text-gray-700 dark:text-[#94a3b8]">
                        <span className="font-medium">Throughput:</span> {option.estimate.throughput_tok_s.toFixed(0)} tok/s
                      </div>
                    )}
                    {option.estimate.memory && (
                      <div className="text-gray-700 dark:text-[#94a3b8]">
                        <span className="font-medium">Free Memory:</span> {option.estimate.memory.free_gb.toFixed(1)} GB
                      </div>
                    )}
                    {option.estimate.meets_slo && (
                      <span className="px-2 py-0.5 rounded bg-green-100 dark:bg-green-900/30 text-green-700 dark:text-green-300 font-medium">
                        Meets SLO
                      </span>
                    )}
                  </div>
                </div>
                
                <div className="text-right flex-shrink-0">
                  <div className="text-xs text-gray-500 dark:text-[#94a3b8] mb-1">Score</div>
                  <div className="text-lg font-bold text-blue-600 dark:text-blue-400">
                    {option.performance_score.toFixed(0)}
                  </div>
                </div>
              </div>
            </button>
          ))}
        </div>
      </div>

      {/* Selected Option Details */}
      <div className="space-y-6">
        <div className="text-sm text-gray-600 dark:text-[#94a3b8]">
          Showing details for Option {selectedOption.rank}
        </div>

        {/* Status Messages */}
        <StatusMessages result={selectedOption.estimate} />

        {/* GPU Topology */}
        <GPUTopology 
          result={selectedOption.estimate} 
          gpuName={selectedOption.gpu_name}
          gpuImageUrl={gpu?.image_url}
        />

        {/* Deployment Summary - Full Width */}
        <DeploymentSummary 
          result={selectedOption.estimate}
          modelName={modelName}
          gpuName={selectedOption.gpu_name}
        />

        {/* Performance Metrics - Full Width */}
        <PerformanceMetrics result={selectedOption.estimate} />
      </div>
    </div>
  );
}
