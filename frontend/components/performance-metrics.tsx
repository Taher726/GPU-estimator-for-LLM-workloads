'use client';

import { EstimateResponse } from '@/lib/types';

interface PerformanceMetricsProps {
  result: EstimateResponse;
  ttftTarget?: number;
  tpotTarget?: number;
}

export default function PerformanceMetrics({ result, ttftTarget, tpotTarget }: PerformanceMetricsProps) {
  if (!result.fits || result.ttft_s === null) {
    return null;
  }

  const formatMs = (seconds: number) => (seconds * 1000).toFixed(2);

  return (
    <div className="bg-white dark:bg-[#1e293b] border border-gray-200 dark:border-[#334155] rounded-lg p-6 space-y-6">
      {/* Header */}
      <div className="flex items-center gap-3">
        <svg className="w-6 h-6 text-blue-600 dark:text-blue-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
          <path strokeLinecap="round" strokeLinejoin="round" d="M13 7h8m0 0v8m0-8l-8 8-4-4-6 6" />
        </svg>
        <h3 className="text-lg font-semibold text-gray-900 dark:text-[#e2e8f0]">Performance Estimate</h3>
      </div>

      {/* Main Metrics Grid */}
      <div className="grid grid-cols-4 gap-6">
        {/* TTFT */}
        <div>
          <div className="text-sm text-gray-600 dark:text-[#94a3b8] mb-1">TTFT</div>
          <div className="text-3xl font-semibold text-gray-900 dark:text-[#e2e8f0]">{(result.ttft_s).toFixed(2)} <span className="text-lg text-gray-600 dark:text-[#94a3b8]">s</span></div>
          {ttftTarget !== undefined && (
            <div className="text-xs text-gray-500 dark:text-[#94a3b8] mt-1">Target: {ttftTarget.toFixed(2)} s</div>
          )}
        </div>

        {/* TPOT */}
        <div>
          <div className="text-sm text-gray-600 dark:text-[#94a3b8] mb-1">TPOT</div>
          <div className="text-3xl font-semibold text-gray-900 dark:text-[#e2e8f0]">{formatMs(result.tpot_s)} <span className="text-lg text-gray-600 dark:text-[#94a3b8]">ms</span></div>
          {tpotTarget !== undefined && (
            <div className="text-xs text-gray-500 dark:text-[#94a3b8] mt-1">Target: {formatMs(tpotTarget)} ms</div>
          )}
        </div>

        {/* Throughput */}
        <div>
          <div className="text-sm text-gray-600 dark:text-[#94a3b8] mb-1">Throughput</div>
          <div className="text-3xl font-semibold text-gray-900 dark:text-[#e2e8f0]">
            {result.throughput_tok_s !== null ? Math.round(result.throughput_tok_s).toLocaleString() : 'N/A'}
          </div>
          <div className="text-xs text-gray-500 dark:text-[#94a3b8] mt-1">tokens/s</div>
        </div>

        {/* E2E Latency */}
        <div>
          <div className="text-sm text-gray-600 dark:text-[#94a3b8] mb-1">End-to-End Latency</div>
          <div className="text-3xl font-semibold text-gray-900 dark:text-[#e2e8f0]">
            {result.e2e_latency_s !== null ? result.e2e_latency_s.toFixed(2) : 'N/A'} <span className="text-lg text-gray-600 dark:text-[#94a3b8]">s</span>
          </div>
        </div>
      </div>

      {/* Secondary Info */}
      <div className="flex items-center gap-6 pt-4 border-t border-gray-200 dark:border-[#334155]">
        <div className="flex items-center gap-3">
          <svg className="w-5 h-5 text-gray-600 dark:text-[#94a3b8]" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M12 4.354a4 4 0 110 5.292M15 21H3v-1a6 6 0 0112 0v1zm0 0h6v-1a6 6 0 00-9-5.197M13 7a4 4 0 11-8 0 4 4 0 018 0z" />
          </svg>
          <div>
            <div className="text-sm text-gray-600 dark:text-[#94a3b8]">Concurrent Requests</div>
            <div className="text-xl font-semibold text-gray-900 dark:text-[#e2e8f0]">{result.concurrent_requests.toFixed(0)}</div>
          </div>
        </div>

        {result.bottleneck && (
          <>
            <div className="h-8 w-px bg-gray-200 dark:bg-[#334155]"></div>
            <div className="flex items-center gap-3">
              <svg className="w-5 h-5 text-blue-600 dark:text-blue-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
              </svg>
              <div>
                <div className="text-sm text-gray-600 dark:text-[#94a3b8]">Bottleneck</div>
                <div className="text-base font-medium text-gray-900 dark:text-[#e2e8f0] capitalize">{result.bottleneck}</div>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
