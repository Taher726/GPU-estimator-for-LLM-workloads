'use client';

import { EstimateResponse } from '@/lib/types';

interface SpeedMetricsProps {
  result: EstimateResponse;
  ttftTarget?: number;
  tpotTarget?: number;
}

export default function SpeedMetrics({ result, ttftTarget, tpotTarget }: SpeedMetricsProps) {
  if (!result.fits || result.ttft_s === null) {
    return null;
  }

  const formatMs = (seconds: number) => (seconds * 1000).toFixed(1);
  const formatTokPerSec = (toks: number) => toks.toFixed(0);

  const isTargetMissed = (value: number, target?: number) => {
    return target !== undefined && value > target;
  };

  return (
    <div className="space-y-4">
      <h3 className="text-lg font-semibold text-gray-900 dark:text-white">
        Estimated Performance
      </h3>

      {/* Bottleneck badge */}
      {result.bottleneck && (
        <div className="inline-flex items-center px-3 py-1 rounded-full text-sm font-medium bg-gray-100 dark:bg-gray-800 text-gray-700 dark:text-gray-300">
          <span className="mr-2">⚡</span>
          Bottleneck: {result.bottleneck === 'memory' ? 'Memory-bound' : 'Compute-bound'}
        </div>
      )}

      {/* Metrics grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* TTFT */}
        <div className={`p-4 rounded-lg border-2 ${isTargetMissed(result.ttft_s, ttftTarget) ? 'bg-orange-50 border-orange-200 dark:bg-orange-900/20 dark:border-orange-800' : 'bg-white dark:bg-gray-800 border-gray-200 dark:border-gray-700'}`}>
          <div className="text-sm font-medium text-gray-600 dark:text-gray-400 mb-1">
            Time to First Token
          </div>
          <div className="text-2xl font-bold text-gray-900 dark:text-white">
            {formatMs(result.ttft_s)} ms
          </div>
          {ttftTarget !== undefined && (
            <div className={`text-xs mt-1 ${isTargetMissed(result.ttft_s, ttftTarget) ? 'text-orange-600 dark:text-orange-400' : 'text-gray-500 dark:text-gray-400'}`}>
              Target: {formatMs(ttftTarget)} ms
            </div>
          )}
        </div>

        {/* TPOT */}
        <div className={`p-4 rounded-lg border-2 ${isTargetMissed(result.tpot_s, tpotTarget) ? 'bg-orange-50 border-orange-200 dark:bg-orange-900/20 dark:border-orange-800' : 'bg-white dark:bg-gray-800 border-gray-200 dark:border-gray-700'}`}>
          <div className="text-sm font-medium text-gray-600 dark:text-gray-400 mb-1">
            Time per Output Token
          </div>
          <div className="text-2xl font-bold text-gray-900 dark:text-white">
            {formatMs(result.tpot_s)} ms
          </div>
          {tpotTarget !== undefined && (
            <div className={`text-xs mt-1 ${isTargetMissed(result.tpot_s, tpotTarget) ? 'text-orange-600 dark:text-orange-400' : 'text-gray-500 dark:text-gray-400'}`}>
              Target: {formatMs(tpotTarget)} ms
            </div>
          )}
        </div>

        {/* Throughput */}
        <div className="p-4 rounded-lg border-2 bg-white dark:bg-gray-800 border-gray-200 dark:border-gray-700">
          <div className="text-sm font-medium text-gray-600 dark:text-gray-400 mb-1">
            Throughput (all replicas)
          </div>
          <div className="text-2xl font-bold text-gray-900 dark:text-white">
            {result.throughput_tok_s !== null ? formatTokPerSec(result.throughput_tok_s) : 'N/A'}
          </div>
          <div className="text-xs text-gray-500 dark:text-gray-400 mt-1">
            tokens/second
          </div>
        </div>

        {/* End-to-end latency */}
        <div className="p-4 rounded-lg border-2 bg-white dark:bg-gray-800 border-gray-200 dark:border-gray-700">
          <div className="text-sm font-medium text-gray-600 dark:text-gray-400 mb-1">
            End-to-End Latency
          </div>
          <div className="text-2xl font-bold text-gray-900 dark:text-white">
            {result.e2e_latency_s !== null ? result.e2e_latency_s.toFixed(2) : 'N/A'}
          </div>
          <div className="text-xs text-gray-500 dark:text-gray-400 mt-1">
            seconds
          </div>
        </div>
      </div>

      {/* Additional info */}
      <div className="text-sm text-gray-600 dark:text-gray-400">
        <p>
          Concurrent requests being processed: <span className="font-medium">{result.concurrent_requests.toFixed(1)}</span>
        </p>
        <p className="text-xs mt-1 text-gray-500 dark:text-gray-500">
          Note: These are estimated values from a roofline model, not benchmarks. TTFT does not include queueing time.
        </p>
      </div>
    </div>
  );
}
