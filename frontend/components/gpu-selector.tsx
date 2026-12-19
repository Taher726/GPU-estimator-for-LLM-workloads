'use client';

import { GPU } from '@/lib/types';
import { useState, useMemo } from 'react';

interface GPUSelectorProps {
  gpus: GPU[];
  value: string;
  count: number;
  onGpuChange: (gpuId: string) => void;
  onCountChange: (count: number) => void;
  disabled?: boolean;
}

const COUNT_OPTIONS = [1, 2, 4, 8, 16];

export default function GPUSelector({ 
  gpus, 
  value, 
  count,
  onGpuChange, 
  onCountChange,
  disabled 
}: GPUSelectorProps) {
  const [search, setSearch] = useState('');
  const [isOpen, setIsOpen] = useState(false);
  const [customCount, setCustomCount] = useState('');

  const filteredGpus = useMemo(() => {
    if (!search) return gpus;
    const query = search.toLowerCase();
    return gpus.filter(g => 
      g.name.toLowerCase().includes(query) ||
      g.id.toLowerCase().includes(query)
    );
  }, [gpus, search]);

  const selectedGpu = gpus.find(g => g.id === value);

  const handleCountClick = (newCount: number) => {
    onCountChange(newCount);
    setCustomCount('');
  };

  const handleCustomCount = (val: string) => {
    setCustomCount(val);
    const num = parseInt(val);
    if (num > 0) {
      onCountChange(num);
    }
  };

  return (
    <div className="space-y-4">
      {/* GPU Selector */}
      <div className="space-y-2">
        <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
          GPU Type <span className="text-red-500">*</span>
        </label>
        
        <div className="relative">
          <button
            type="button"
            onClick={() => setIsOpen(!isOpen)}
            disabled={disabled}
            className="w-full px-3 py-2 text-left border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:cursor-not-allowed dark:bg-gray-800 dark:border-gray-700 dark:text-white"
          >
            {selectedGpu ? selectedGpu.name : 'Select GPU'}
            <span className="absolute right-3 top-1/2 -translate-y-1/2">
              <svg className={`w-5 h-5 transition-transform ${isOpen ? 'rotate-180' : ''}`} fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
              </svg>
            </span>
          </button>

          {isOpen && (
            <div className="absolute z-10 w-full mt-1 bg-white dark:bg-gray-800 border border-gray-300 dark:border-gray-700 rounded-md shadow-lg max-h-80 overflow-hidden">
              {/* Search input */}
              <div className="p-2 border-b border-gray-200 dark:border-gray-700">
                <input
                  type="text"
                  placeholder="Search GPU model..."
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500 dark:bg-gray-700 dark:border-gray-600 dark:text-white"
                  onClick={(e) => e.stopPropagation()}
                />
              </div>

              {/* GPU list */}
              <div className="max-h-64 overflow-y-auto">
                {filteredGpus.map((gpu) => (
                  <button
                    key={gpu.id}
                    type="button"
                    onClick={() => {
                      onGpuChange(gpu.id);
                      setIsOpen(false);
                      setSearch('');
                    }}
                    className="w-full px-4 py-3 text-left hover:bg-gray-100 dark:hover:bg-gray-700 border-b border-gray-100 dark:border-gray-700 last:border-b-0"
                  >
                    <div className="font-medium text-gray-900 dark:text-white">
                      {gpu.name}
                    </div>
                    <div className="text-xs text-gray-500 dark:text-gray-400 mt-1 flex gap-3">
                      <span>{gpu.vram_gb}GB</span>
                      <span>{gpu.bandwidth_gbs}GB/s</span>
                      <span>{gpu.has_nvlink ? 'NVLink' : 'PCIe'}</span>
                    </div>
                  </button>
                ))}
                {filteredGpus.length === 0 && (
                  <div className="px-4 py-3 text-sm text-gray-500 dark:text-gray-400">
                    No GPUs found
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Count selector */}
      <div className="space-y-2">
        <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
          Count
        </label>
        
        <div className="flex gap-2">
          {COUNT_OPTIONS.map((option) => (
            <button
              key={option}
              type="button"
              onClick={() => handleCountClick(option)}
              disabled={disabled}
              className={`px-4 py-2 rounded-md font-medium transition-colors ${
                count === option && !customCount
                  ? 'bg-blue-600 dark:bg-blue-500 text-white'
                  : 'bg-gray-100 dark:bg-gray-700 text-gray-700 dark:text-gray-300 hover:bg-gray-200 dark:hover:bg-gray-600'
              } disabled:opacity-50 disabled:cursor-not-allowed`}
            >
              {option}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2">
          <label className="text-sm text-gray-600 dark:text-gray-400">Custom:</label>
          <input
            type="number"
            min="1"
            value={customCount || (COUNT_OPTIONS.includes(count) ? '' : count)}
            onChange={(e) => handleCustomCount(e.target.value)}
            placeholder="32"
            disabled={disabled}
            className="w-24 px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500 dark:bg-gray-800 dark:border-gray-700 dark:text-white"
          />
        </div>
      </div>

      {/* GPU Stats Display */}
      {selectedGpu && (
        <div className="grid grid-cols-2 gap-3 pt-2">
          <div className="text-center">
            <div className="text-xs text-gray-500 dark:text-gray-400 uppercase">VRAM</div>
            <div className="text-lg font-bold text-gray-900 dark:text-white">{selectedGpu.vram_gb} GB</div>
          </div>
          <div className="text-center">
            <div className="text-xs text-gray-500 dark:text-gray-400 uppercase">Bandwidth</div>
            <div className="text-lg font-bold text-gray-900 dark:text-white">{selectedGpu.bandwidth_gbs} GB/s</div>
          </div>
        </div>
      )}
    </div>
  );
}
