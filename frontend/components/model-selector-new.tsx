'use client';

import { Model } from '@/lib/types';
import { useState, useMemo } from 'react';

interface ModelSelectorProps {
  models: Model[];
  value: string;
  onChange: (modelId: string) => void;
  disabled?: boolean;
}

export default function ModelSelector({ models, value, onChange, disabled }: ModelSelectorProps) {
  const [search, setSearch] = useState('');
  const [isOpen, setIsOpen] = useState(false);

  const filteredModels = useMemo(() => {
    if (!search) return models;
    const query = search.toLowerCase();
    return models.filter(m => 
      m.id.toLowerCase().includes(query) ||
      m.type.toLowerCase().includes(query)
    );
  }, [models, search]);

  const selectedModel = models.find(m => m.id === value);

  // Format model display name
  const formatModelName = (model: Model) => {
    const paramsDisplay = model.active_params > 0 
      ? `${model.params}B (${model.active_params}B active)` 
      : `${model.params}B`;
    return { name: model.id, details: `${model.type}, ${paramsDisplay}` };
  };

  return (
    <div className="space-y-2">
      <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
        Model <span className="text-red-500">*</span>
      </label>
      
      <div className="relative">
        <button
          type="button"
          onClick={() => setIsOpen(!isOpen)}
          disabled={disabled}
          className="w-full px-3 py-2 text-left border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:cursor-not-allowed dark:bg-gray-800 dark:border-gray-700 dark:text-white"
        >
          {selectedModel ? formatModelName(selectedModel).name : 'Select Model'}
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
                placeholder="Search model..."
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500 dark:bg-gray-700 dark:border-gray-600 dark:text-white"
                onClick={(e) => e.stopPropagation()}
              />
            </div>

            {/* Model list */}
            <div className="max-h-64 overflow-y-auto">
              {filteredModels.map((model) => {
                const { name, details } = formatModelName(model);
                return (
                  <button
                    key={model.id}
                    type="button"
                    onClick={() => {
                      onChange(model.id);
                      setIsOpen(false);
                      setSearch('');
                    }}
                    className="w-full px-4 py-3 text-left hover:bg-gray-100 dark:hover:bg-gray-700 border-b border-gray-100 dark:border-gray-700 last:border-b-0"
                  >
                    <div className="font-medium text-gray-900 dark:text-white">
                      {name}
                    </div>
                    <div className="text-xs text-gray-500 dark:text-gray-400 mt-1">
                      {details} • {model.max_ctx.toLocaleString()} ctx
                    </div>
                  </button>
                );
              })}
              {filteredModels.length === 0 && (
                <div className="px-4 py-3 text-sm text-gray-500 dark:text-gray-400">
                  No models found
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {selectedModel && (
        <div className="text-xs text-gray-500 dark:text-gray-400">
          Max context: {selectedModel.max_ctx.toLocaleString()} tokens
        </div>
      )}
    </div>
  );
}
