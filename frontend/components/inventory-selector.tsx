'use client';

import { useState, useMemo } from 'react';
import { GPU, InventoryGpu } from '@/lib/types';

interface InventorySelectorProps {
  gpus: GPU[];
  inventory: InventoryGpu[];
  onChange: (inventory: InventoryGpu[]) => void;
}

export default function InventorySelector({ gpus, inventory, onChange }: InventorySelectorProps) {
  const [search, setSearch] = useState('');
  const [isOpen, setIsOpen] = useState(false);

  const handleQuantityChange = (gpuId: string, quantity: number) => {
    if (quantity <= 0) {
      // Remove from inventory
      onChange(inventory.filter(item => item.gpu_id !== gpuId));
    } else {
      // Update quantity
      onChange(inventory.map(item => 
        item.gpu_id === gpuId ? { ...item, quantity } : item
      ));
    }
  };

  const handleRemove = (gpuId: string) => {
    onChange(inventory.filter(item => item.gpu_id !== gpuId));
  };

  const handleAddGpu = (gpuId: string) => {
    // Check if already in inventory
    const existing = inventory.find(item => item.gpu_id === gpuId);
    if (existing) {
      alert('This GPU type is already in your inventory');
      return;
    }

    // Add with quantity 1
    onChange([...inventory, { gpu_id: gpuId, quantity: 1 }]);
    setIsOpen(false);
    setSearch('');
  };

  // Available GPUs (not already in inventory)
  const availableGpus = useMemo(() => {
    const available = gpus.filter(gpu => 
      !inventory.some(item => item.gpu_id === gpu.id)
    );
    
    if (!search) return available;
    
    const query = search.toLowerCase();
    return available.filter(gpu => 
      gpu.name.toLowerCase().includes(query) ||
      gpu.id.toLowerCase().includes(query)
    );
  }, [gpus, inventory, search]);

  return (
    <div className="space-y-3">
      <label className="block text-sm font-medium text-gray-900 dark:text-[#e2e8f0]">
        GPU Inventory
      </label>

      {/* Add GPU Dropdown */}
      <div className="space-y-2">
        <div className="relative">
          <button
            type="button"
            onClick={() => setIsOpen(!isOpen)}
            className="w-full px-3 py-2 text-left border border-gray-300 dark:border-[#334155] rounded-md bg-white dark:bg-[#1e293b] text-gray-900 dark:text-[#e2e8f0] focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            <div className="flex items-center justify-between">
              <span>Add GPU Type</span>
              <svg className={`w-5 h-5 transition-transform ${isOpen ? 'rotate-180' : ''}`} fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
              </svg>
            </div>
          </button>

          {isOpen && (
            <div className="absolute z-10 w-full mt-1 bg-white dark:bg-[#1e293b] border border-gray-300 dark:border-[#334155] rounded-md shadow-lg max-h-80 overflow-hidden">
              {/* Search input */}
              <div className="p-2 border-b border-gray-200 dark:border-[#334155]">
                <input
                  type="text"
                  placeholder="Search GPU model..."
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  className="w-full px-3 py-2 border border-gray-300 dark:border-[#334155] rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500 bg-white dark:bg-[#0f172a] text-gray-900 dark:text-[#e2e8f0]"
                  onClick={(e) => e.stopPropagation()}
                />
              </div>

              {/* GPU list */}
              <div className="max-h-64 overflow-y-auto">
                {availableGpus.map((gpu) => (
                  <button
                    key={gpu.id}
                    type="button"
                    onClick={() => handleAddGpu(gpu.id)}
                    className="w-full px-4 py-3 text-left hover:bg-gray-100 dark:hover:bg-[#334155] border-b border-gray-100 dark:border-[#334155] last:border-b-0"
                  >
                    <div className="flex items-center gap-3">
                      {gpu.image_url && (
                        <img 
                          src={gpu.image_url} 
                          alt={gpu.name}
                          className="w-8 h-8 object-contain"
                        />
                      )}
                      <div className="flex-1">
                        <div className="font-medium text-gray-900 dark:text-[#e2e8f0]">
                          {gpu.name}
                        </div>
                        <div className="text-xs text-gray-500 dark:text-[#94a3b8] mt-1 flex gap-3">
                          <span>{gpu.vram_gb}GB</span>
                          <span>{gpu.bandwidth_gbs}GB/s</span>
                          <span>{gpu.has_nvlink ? 'NVLink' : 'PCIe'}</span>
                        </div>
                      </div>
                    </div>
                  </button>
                ))}
                {availableGpus.length === 0 && (
                  <div className="px-4 py-3 text-sm text-gray-500 dark:text-[#94a3b8]">
                    {inventory.length === gpus.length 
                      ? 'All GPU types added to inventory'
                      : 'No GPUs found'
                    }
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Current Inventory */}
      {inventory.length > 0 && (
        <div className="space-y-2 mt-4">
          <div className="text-sm font-medium text-gray-700 dark:text-[#94a3b8]">
            Current Inventory ({inventory.length} type{inventory.length !== 1 ? 's' : ''})
          </div>
          {inventory.map((item) => {
            const gpu = gpus.find(g => g.id === item.gpu_id);
            if (!gpu) return null;

            return (
              <div
                key={item.gpu_id}
                className="flex items-center gap-3 p-3 border border-gray-300 dark:border-[#334155] rounded-lg bg-white dark:bg-[#1e293b]"
              >
                {gpu.image_url && (
                  <img 
                    src={gpu.image_url} 
                    alt={gpu.name}
                    className="w-10 h-10 object-contain flex-shrink-0"
                  />
                )}
                <div className="flex-1 min-w-0">
                  <div className="text-sm font-medium text-gray-900 dark:text-[#e2e8f0] truncate">
                    {gpu.name}
                  </div>
                  <div className="text-xs text-gray-600 dark:text-[#94a3b8]">
                    {gpu.vram_gb} GB VRAM
                  </div>
                </div>
                
                <div className="flex items-center gap-2 flex-shrink-0">
                  <button
                    type="button"
                    onClick={() => handleQuantityChange(item.gpu_id, item.quantity - 1)}
                    className="w-8 h-8 flex items-center justify-center rounded border border-gray-300 dark:border-[#334155] hover:bg-gray-100 dark:hover:bg-[#334155] text-gray-700 dark:text-[#e2e8f0]"
                  >
                    −
                  </button>
                  <input
                    type="number"
                    min="1"
                    value={item.quantity}
                    onChange={(e) => handleQuantityChange(item.gpu_id, parseInt(e.target.value) || 1)}
                    className="w-16 text-center px-2 py-1 border border-gray-300 dark:border-[#334155] rounded bg-white dark:bg-[#1e293b] text-gray-900 dark:text-[#e2e8f0] text-sm"
                  />
                  <button
                    type="button"
                    onClick={() => handleQuantityChange(item.gpu_id, item.quantity + 1)}
                    className="w-8 h-8 flex items-center justify-center rounded border border-gray-300 dark:border-[#334155] hover:bg-gray-100 dark:hover:bg-[#334155] text-gray-700 dark:text-[#e2e8f0]"
                  >
                    +
                  </button>
                  <button
                    type="button"
                    onClick={() => handleRemove(item.gpu_id)}
                    className="w-8 h-8 flex items-center justify-center rounded border border-red-300 dark:border-red-700 hover:bg-red-50 dark:hover:bg-red-900/20 text-red-600 dark:text-red-400 ml-1"
                    title="Remove"
                  >
                    <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
                    </svg>
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
