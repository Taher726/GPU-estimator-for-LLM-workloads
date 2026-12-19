'use client';

import { EstimateResponse } from '@/lib/types';

interface VerdictCardProps {
  result: EstimateResponse;
}

export default function VerdictCard({ result }: VerdictCardProps) {
  const getVerdictStyle = () => {
    if (!result.valid) {
      return 'bg-red-50 border-red-200 dark:bg-red-900/20 dark:border-red-800';
    }
    if (!result.fits) {
      return 'bg-red-50 border-red-200 dark:bg-red-900/20 dark:border-red-800';
    }
    if (!result.meets_slo) {
      return 'bg-orange-50 border-orange-200 dark:bg-orange-900/20 dark:border-orange-800';
    }
    return 'bg-green-50 border-green-200 dark:bg-green-900/20 dark:border-green-800';
  };

  const getVerdictIcon = () => {
    if (result.ok) {
      return (
        <svg className="w-8 h-8 text-green-600 dark:text-green-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
        </svg>
      );
    }
    return (
      <svg className="w-8 h-8 text-red-600 dark:text-red-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 14l2-2m0 0l2-2m-2 2l-2-2m2 2l2 2m7-2a9 9 0 11-18 0 9 9 0 0118 0z" />
      </svg>
    );
  };

  const getVerdictText = () => {
    if (!result.valid) {
      return 'Invalid Configuration';
    }
    if (!result.fits) {
      return 'Does Not Fit in Memory';
    }
    if (!result.meets_slo) {
      return 'Fits but Misses Performance Targets';
    }
    return 'Fits and Meets Targets';
  };

  const getVerdictDescription = () => {
    if (!result.valid) {
      return 'The configuration has validation errors. Please fix them before proceeding.';
    }
    if (!result.fits) {
      return 'The model is too large for the available GPU memory. Try using more GPUs, higher TP, or quantization.';
    }
    if (!result.meets_slo) {
      return 'The configuration fits in memory but does not meet your performance targets.';
    }
    return 'Your configuration should work well for the specified workload.';
  };

  return (
    <div className={`border-2 rounded-lg p-6 ${getVerdictStyle()}`}>
      <div className="flex items-start gap-4">
        <div className="flex-shrink-0">
          {getVerdictIcon()}
        </div>
        <div className="flex-1 min-w-0">
          <h2 className="text-2xl font-bold text-gray-900 dark:text-white mb-2">
            {getVerdictText()}
          </h2>
          <p className="text-gray-700 dark:text-gray-300 mb-4">
            {getVerdictDescription()}
          </p>
          
          {/* Configuration summary */}
          <div className="text-sm text-gray-600 dark:text-gray-400 space-y-1">
            <p>
              <span className="font-medium">GPUs:</span> {result.n_gpus} 
              {result.tp > 1 && <span> (TP={result.tp}, {result.replicas} replica{result.replicas !== 1 ? 's' : ''})</span>}
            </p>
            {result.valid && result.fits && (
              <>
                <p>
                  <span className="font-medium">Max concurrent requests:</span> {result.max_concurrent_seqs}
                  <span className="text-xs ml-1">(estimated)</span>
                </p>
                <p>
                  <span className="font-medium">Expected batch size:</span> {result.batch}
                </p>
              </>
            )}
          </div>

          {/* First error if exists */}
          {result.errors.length > 0 && (
            <div className="mt-4 p-3 bg-white dark:bg-gray-800 rounded border border-red-300 dark:border-red-700">
              <p className="text-sm font-medium text-red-800 dark:text-red-300">
                {result.errors[0]}
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
