'use client';

import { EstimateResponse } from '@/lib/types';

interface DeploymentSummaryProps {
  result: EstimateResponse;
}

export default function DeploymentSummary({ result }: DeploymentSummaryProps) {
  return (
    <div className="bg-white dark:bg-[#1e293b] border border-gray-200 dark:border-[#334155] rounded-lg px-6 py-4">
      <div className="flex items-center gap-4">
        {/* Icon */}
        <div className="flex items-center gap-3">
          <svg className="w-6 h-6 text-gray-700 dark:text-[#94a3b8]" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m18-6h-2m2 6h-2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2zM9 9h6v6H9V9z" />
          </svg>
          <span className="font-semibold text-gray-900 dark:text-[#e2e8f0]">Deployment</span>
        </div>

        <div className="h-6 w-px bg-gray-200 dark:bg-[#334155]"></div>

        {/* GPUs */}
        <div>
          <span className="text-gray-900 dark:text-[#e2e8f0] font-medium">{result.n_gpus} GPU{result.n_gpus > 1 ? 's' : ''}</span>
        </div>

        <div className="h-6 w-px bg-gray-200 dark:bg-[#334155]"></div>

        {/* TP */}
        <div>
          <span className="text-gray-900 dark:text-[#e2e8f0] font-medium">TP = {result.tp}</span>
        </div>

        <div className="h-6 w-px bg-gray-200 dark:bg-[#334155]"></div>

        {/* Replicas */}
        <div>
          <span className="text-gray-900 dark:text-[#e2e8f0] font-medium">Replicas = {result.replicas}</span>
        </div>

        <div className="flex-1"></div>

        {/* Status badges */}
        <div className="flex items-center gap-3">
          {/* Memory Fit Status */}
          {result.fits ? (
            <div className="flex items-center gap-2 px-3 py-1.5 bg-blue-50 dark:bg-blue-500/10 border border-blue-200 dark:border-blue-500/30 rounded-md">
              <svg className="w-4 h-4 text-blue-600 dark:text-blue-400" fill="currentColor" viewBox="0 0 20 20">
                <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clipRule="evenodd" />
              </svg>
              <span className="text-sm font-medium text-blue-700 dark:text-blue-300">Fits</span>
            </div>
          ) : (
            <div className="flex items-center gap-2 px-3 py-1.5 bg-red-50 dark:bg-red-500/10 border border-red-200 dark:border-red-500/30 rounded-md">
              <svg className="w-4 h-4 text-red-600 dark:text-red-400" fill="currentColor" viewBox="0 0 20 20">
                <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z" clipRule="evenodd" />
              </svg>
              <span className="text-sm font-medium text-red-700 dark:text-red-300">No Fit</span>
            </div>
          )}

          {/* SLO Status */}
          {result.meets_slo ? (
            <div className="flex items-center gap-2 px-3 py-1.5 bg-blue-50 dark:bg-blue-500/10 border border-blue-200 dark:border-blue-500/30 rounded-md">
              <svg className="w-4 h-4 text-blue-600 dark:text-blue-400" fill="currentColor" viewBox="0 0 20 20">
                <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clipRule="evenodd" />
              </svg>
              <span className="text-sm font-medium text-blue-700 dark:text-blue-300">Meets SLO</span>
            </div>
          ) : (
            <div className="flex items-center gap-2 px-3 py-1.5 bg-orange-50 dark:bg-orange-500/10 border border-orange-200 dark:border-orange-500/30 rounded-md">
              <svg className="w-4 h-4 text-orange-600 dark:text-orange-400" fill="currentColor" viewBox="0 0 20 20">
                <path fillRule="evenodd" d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z" clipRule="evenodd" />
              </svg>
              <span className="text-sm font-medium text-orange-700 dark:text-orange-300">Misses SLO</span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
