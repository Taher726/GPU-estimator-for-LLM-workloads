'use client';

import { MemoryBreakdown } from '@/lib/types';

interface MemoryBarProps {
  memory: MemoryBreakdown;
}

export default function MemoryBar({ memory }: MemoryBarProps) {
  const { usable_gb, weights_gb, kv_gb, overhead_gb, free_gb } = memory;
  
  // Calculate percentages
  const total = usable_gb;
  const weightsPercent = (weights_gb / total) * 100;
  const kvPercent = (kv_gb / total) * 100;
  const overheadPercent = (overhead_gb / total) * 100;
  const freePercent = Math.max(0, (free_gb / total) * 100);
  
  const doesNotFit = free_gb < 0;

  return (
    <div className="space-y-3">
      <div className="flex justify-between items-center">
        <h3 className="text-sm font-medium text-gray-700 dark:text-gray-300">
          Memory per GPU
        </h3>
        <span className="text-sm text-gray-600 dark:text-gray-400">
          {usable_gb.toFixed(1)} GB usable
        </span>
      </div>

      {/* Stacked bar chart */}
      <div className="relative h-8 w-full bg-gray-200 dark:bg-gray-700 rounded-md overflow-hidden">
        {doesNotFit ? (
          // Show overflow state
          <div className="absolute inset-0 flex items-center justify-center bg-red-100 dark:bg-red-900/30">
            <span className="text-xs font-medium text-red-700 dark:text-red-300">
              Does not fit ({Math.abs(free_gb).toFixed(1)} GB over capacity)
            </span>
          </div>
        ) : (
          // Normal stacked bar
          <div className="flex h-full">
            {/* Weights */}
            <div
              className="bg-blue-500 dark:bg-blue-600 flex items-center justify-center transition-all"
              style={{ width: `${weightsPercent}%` }}
              title={`Weights: ${weights_gb.toFixed(1)} GB`}
            >
              {weightsPercent > 10 && (
                <span className="text-xs font-medium text-white">
                  {weights_gb.toFixed(1)} GB
                </span>
              )}
            </div>
            
            {/* KV Cache */}
            <div
              className="bg-purple-500 dark:bg-purple-600 flex items-center justify-center transition-all"
              style={{ width: `${kvPercent}%` }}
              title={`KV Cache: ${kv_gb.toFixed(1)} GB`}
            >
              {kvPercent > 10 && (
                <span className="text-xs font-medium text-white">
                  {kv_gb.toFixed(1)} GB
                </span>
              )}
            </div>
            
            {/* Overhead */}
            <div
              className="bg-orange-500 dark:bg-orange-600 flex items-center justify-center transition-all"
              style={{ width: `${overheadPercent}%` }}
              title={`Overhead: ${overhead_gb.toFixed(1)} GB`}
            >
              {overheadPercent > 8 && (
                <span className="text-xs font-medium text-white">
                  {overhead_gb.toFixed(1)} GB
                </span>
              )}
            </div>
            
            {/* Free */}
            <div
              className="bg-green-500 dark:bg-green-600 flex items-center justify-center transition-all"
              style={{ width: `${freePercent}%` }}
              title={`Free: ${free_gb.toFixed(1)} GB`}
            >
              {freePercent > 10 && (
                <span className="text-xs font-medium text-white">
                  {free_gb.toFixed(1)} GB
                </span>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Legend */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-sm">
        <div className="flex items-center gap-2">
          <div className="w-3 h-3 bg-blue-500 dark:bg-blue-600 rounded"></div>
          <span className="text-gray-700 dark:text-gray-300">
            Weights: {weights_gb.toFixed(1)} GB
          </span>
        </div>
        <div className="flex items-center gap-2">
          <div className="w-3 h-3 bg-purple-500 dark:bg-purple-600 rounded"></div>
          <span className="text-gray-700 dark:text-gray-300">
            KV Cache: {kv_gb.toFixed(1)} GB
          </span>
        </div>
        <div className="flex items-center gap-2">
          <div className="w-3 h-3 bg-orange-500 dark:bg-orange-600 rounded"></div>
          <span className="text-gray-700 dark:text-gray-300">
            Overhead: {overhead_gb.toFixed(1)} GB
          </span>
        </div>
        <div className="flex items-center gap-2">
          <div className="w-3 h-3 bg-green-500 dark:bg-green-600 rounded"></div>
          <span className="text-gray-700 dark:text-gray-300">
            Free: {free_gb.toFixed(1)} GB
          </span>
        </div>
      </div>

      {!doesNotFit && (
        <p className="text-xs text-gray-500 dark:text-gray-400">
          KV cache per sequence: {memory.kv_per_seq_gb.toFixed(3)} GB
        </p>
      )}
    </div>
  );
}
