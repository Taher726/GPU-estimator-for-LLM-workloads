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

  const filteredModels = useMemo(() => {
    let filtered = models;
    
    // Filter by search
    if (search) {
      const query = search.toLowerCase();
      filtered = filtered.filter(m => 
        m.id.toLowerCase().includes(query)
      );
    }
    
    return filtered;
  }, [models, search]);

  const selectedModel = models.find(m => m.id === value);

  // Format model display name
  const formatModelName = (model: Model) => {
    const paramsDisplay = model.active_params > 0 
      ? `${model.params}B (${model.active_params}B active)` 
      : `${model.params}B`;
    return `${model.id} (${model.type}, ${paramsDisplay})`;
  };

  return (
    <div className="space-y-2">
      <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
        Model <span className="text-red-500">*</span>
      </label>
      
      <input
        type="text"
        placeholder="Search models by ID..."
        value={search}
        onChange={(e) => setSearch(e.target.value)}
        disabled={disabled}
        className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:cursor-not-allowed dark:bg-gray-800 dark:border-gray-700 dark:text-white"
      />

      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        disabled={disabled}
        className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:cursor-not-allowed dark:bg-gray-800 dark:border-gray-700 dark:text-white"
      >
        <option value="">Select a model</option>
        {filteredModels.map((model) => (
          <option key={model.id} value={model.id}>
            {formatModelName(model)}
          </option>
        ))}
      </select>

      {selectedModel && (
        <div className="text-sm text-gray-600 dark:text-gray-400">
          Max context: {selectedModel.max_ctx.toLocaleString()} tokens
        </div>
      )}
    </div>
  );
}
