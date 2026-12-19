'use client';

import { useState, useEffect } from 'react';
import ModelSelector from '@/components/model-selector-new';
import GPUSelector from '@/components/gpu-selector';
import GPUTopology from '@/components/gpu-topology';
import DeploymentSummary from '@/components/deployment-summary';
import PerformanceMetrics from '@/components/performance-metrics';
import StatusMessages from '@/components/status-messages';
import Navbar from '@/components/navbar';
import { 
  FormData, 
  Model, 
  GPU, 
  Dtype, 
  EstimateRequest, 
  EstimateResponse, 
  TrafficMode,
  InventoryRequest,
  InventoryEstimateResponse 
} from '@/lib/types';
import { getModels, getGPUs, getDtypes, getValidTP, postEstimate, postInventoryEstimate } from '@/lib/api-client';
import InventorySelector from '@/components/inventory-selector';
import DeploymentOptions from '@/components/deployment-options';

export default function Home() {
  // State for catalogs
  const [models, setModels] = useState<Model[]>([]);
  const [gpus, setGPUs] = useState<GPU[]>([]);
  const [dtypes, setDtypes] = useState<Dtype[]>([]);
  const [loading, setLoading] = useState(true);
  const [estimating, setEstimating] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);

  // Form state
  const [formData, setFormData] = useState<FormData>({
    mode: 'single',
    model_id: '',
    dtype: '',
    gpu_id: '',
    n_gpus: 1,
    tp: 1,
    inventory: [],
    input_tokens: 1000,
    output_tokens: 500,
    traffic_mode: 'users',
    users: 200,
    active_ratio: 0.2,
    prefix_hit_rate: 0.0,
    kv_bytes: 2.0,
    gpu_memory_utilization: 0.9,
    per_gpu_overhead_gb: 3.0,
  });

  // UI state
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [result, setResult] = useState<EstimateResponse | null>(null);
  const [inventoryResult, setInventoryResult] = useState<InventoryEstimateResponse | null>(null);
  const [validTPValues, setValidTPValues] = useState<number[]>([1]);

  // Load catalogs on mount
  useEffect(() => {
    async function loadCatalogs() {
      try {
        setApiError(null);
        const [modelsData, gpusData, dtypesData] = await Promise.all([
          getModels(),
          getGPUs(),
          getDtypes()
        ]);
        setModels(modelsData);
        setGPUs(gpusData);
        setDtypes(dtypesData);
      } catch (error) {
        console.error('Failed to load catalogs:', error);
        setApiError('Failed to connect to backend API. Make sure the server is running on http://localhost:8000');
      } finally {
        setLoading(false);
      }
    }
    loadCatalogs();
  }, []);

  // Update valid TP values when model or n_gpus changes (only for single mode)
  useEffect(() => {
    async function updateValidTP() {
      if (formData.mode === 'single' && formData.model_id && formData.n_gpus > 0) {
        try {
          const validTPs = await getValidTP(formData.model_id, formData.n_gpus);
          setValidTPValues(validTPs);
          
          // Reset TP if current value is invalid
          if (!validTPs.includes(formData.tp)) {
            setFormData(prev => ({ ...prev, tp: validTPs[0] || 1 }));
          }
        } catch (error) {
          console.error('Failed to fetch valid TP values:', error);
          // Fallback to powers of 2
          const fallback = [1, 2, 4, 8, 16, 32, 64].filter(tp => tp <= formData.n_gpus);
          setValidTPValues(fallback);
        }
      }
    }
    updateValidTP();
  }, [formData.mode, formData.model_id, formData.n_gpus]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    
    // Clear previous results
    setResult(null);
    setInventoryResult(null);
    
    // Common validation
    if (!formData.model_id || !formData.dtype) {
      alert('Please select model and quantization');
      return;
    }

    if (formData.traffic_mode === 'users' && !formData.users) {
      alert('Please enter number of users');
      return;
    }

    if (formData.traffic_mode === 'rps' && !formData.rps) {
      alert('Please enter requests per second');
      return;
    }

    // Mode-specific validation
    if (formData.mode === 'single') {
      if (!formData.gpu_id) {
        alert('Please select a GPU');
        return;
      }
      if (formData.n_gpus % formData.tp !== 0) {
        alert('TP must divide the number of GPUs evenly');
        return;
      }
    } else {
      if (formData.inventory.length === 0) {
        alert('Please add GPUs to your inventory');
        return;
      }
    }

    setEstimating(true);

    try {
      // Build workload (common to both modes)
      const workload = formData.traffic_mode === 'users' 
        ? {
            input_tokens: formData.input_tokens,
            output_tokens: formData.output_tokens,
            users: formData.users!,
            active_ratio: formData.active_ratio!,
            ttft_target_s: formData.ttft_target_s,
            tpot_target_s: formData.tpot_target_s,
            prefix_hit_rate: formData.prefix_hit_rate,
          }
        : {
            input_tokens: formData.input_tokens,
            output_tokens: formData.output_tokens,
            rps: formData.rps!,
            ttft_target_s: formData.ttft_target_s,
            tpot_target_s: formData.tpot_target_s,
            prefix_hit_rate: formData.prefix_hit_rate,
          };

      const engine = showAdvanced ? {
        kv_bytes: formData.kv_bytes,
        gpu_memory_utilization: formData.gpu_memory_utilization,
        per_gpu_overhead_gb: formData.per_gpu_overhead_gb,
        max_num_seqs: formData.max_num_seqs,
      } : undefined;

      if (formData.mode === 'single') {
        // Single GPU mode
        const request: EstimateRequest = {
          model_id: formData.model_id,
          dtype: formData.dtype,
          gpu_id: formData.gpu_id,
          n_gpus: formData.n_gpus,
          tp: formData.tp,
          workload,
          engine,
        };

        console.log('=== ESTIMATE REQUEST ===');
        console.log(JSON.stringify(request, null, 2));

        const response = await postEstimate(request);
        
        console.log('=== ESTIMATE RESPONSE ===');
        console.log(JSON.stringify(response, null, 2));
        
        setResult(response);
      } else {
        // Inventory mode
        const request: InventoryRequest = {
          model_id: formData.model_id,
          dtype: formData.dtype,
          inventory: formData.inventory,
          workload,
          engine,
        };

        console.log('=== INVENTORY ESTIMATE REQUEST ===');
        console.log(JSON.stringify(request, null, 2));

        const response = await postInventoryEstimate(request);
        
        console.log('=== INVENTORY ESTIMATE RESPONSE ===');
        console.log(JSON.stringify(response, null, 2));
        
        setInventoryResult(response);
      }
      
      // Scroll to results
      setTimeout(() => {
        document.getElementById('results')?.scrollIntoView({ behavior: 'smooth' });
      }, 100);
    } catch (error) {
      console.error('Estimation failed:', error);
      alert('Estimation failed. Please try again.');
    } finally {
      setEstimating(false);
    }
  };

  if (loading) {
    return (
      <>
        <Navbar />
        <div className="min-h-screen flex items-center justify-center bg-gray-100 dark:bg-gray-900">
          <div className="text-center">
            <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600 mx-auto"></div>
            <p className="mt-4 text-gray-600 dark:text-gray-400">Loading catalogs...</p>
            {apiError && (
              <div className="mt-4 p-4 bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800 rounded-lg max-w-md">
                <p className="text-sm text-red-800 dark:text-red-300">{apiError}</p>
                <p className="text-xs text-red-600 dark:text-red-400 mt-2">
                  Start the backend: <code className="bg-red-100 dark:bg-red-900/40 px-1 rounded">uvicorn src.api.main:app --reload</code>
                </p>
              </div>
            )}
          </div>
        </div>
      </>
    );
  }

  return (
    <>
      <Navbar />
      <div className="min-h-screen bg-gray-100 dark:bg-[#0f172a] flex">
      {/* Sidebar - Configuration */}
      <div className="w-[480px] bg-gray-50 dark:bg-[#1e293b] border-r border-gray-200 dark:border-[#334155] overflow-y-auto">
        <div className="p-6">
          <h2 className="text-xl font-bold text-gray-900 dark:text-white mb-2">
            Configuration
          </h2>
          <p className="text-sm text-gray-600 dark:text-gray-400 mb-6">
            Set up your LLM deployment parameters
          </p>

          <form onSubmit={handleSubmit} className="space-y-4">
            {/* Mode Toggle */}
            <div className="bg-white dark:bg-gray-800 rounded-lg p-4 border border-gray-200 dark:border-gray-700">
              <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-3">
                Configuration Mode
              </label>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => setFormData({ ...formData, mode: 'single' })}
                  disabled={estimating}
                  className={`px-4 py-3 rounded-md text-sm font-medium transition-colors border ${
                    formData.mode === 'single'
                      ? 'bg-blue-600 dark:bg-blue-500 text-white border-blue-600 dark:border-blue-500'
                      : 'bg-white dark:bg-gray-700 text-gray-700 dark:text-gray-300 border-gray-300 dark:border-gray-600 hover:bg-gray-50 dark:hover:bg-gray-600'
                  } disabled:opacity-50 disabled:cursor-not-allowed`}
                >
                  <div className="font-semibold">Single GPU Type</div>
                  <div className="text-xs mt-1 opacity-80">Configure one GPU model</div>
                </button>
                <button
                  type="button"
                  onClick={() => setFormData({ ...formData, mode: 'inventory' })}
                  disabled={estimating}
                  className={`px-4 py-3 rounded-md text-sm font-medium transition-colors border ${
                    formData.mode === 'inventory'
                      ? 'bg-blue-600 dark:bg-blue-500 text-white border-blue-600 dark:border-blue-500'
                      : 'bg-white dark:bg-gray-700 text-gray-700 dark:text-gray-300 border-gray-300 dark:border-gray-600 hover:bg-gray-50 dark:hover:bg-gray-600'
                  } disabled:opacity-50 disabled:cursor-not-allowed`}
                >
                  <div className="font-semibold">GPU Inventory</div>
                  <div className="text-xs mt-1 opacity-80">Multiple GPU types</div>
                </button>
              </div>
            </div>

            {/* Model & Quantization Container */}
            <div className="bg-white dark:bg-gray-800 rounded-lg p-4 border border-gray-200 dark:border-gray-700 space-y-4">
              <ModelSelector
                models={models}
                value={formData.model_id}
                onChange={(model_id) => setFormData({ ...formData, model_id })}
                disabled={estimating}
              />

              <div className="space-y-2">
                <div className="flex items-center gap-2">
                  <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
                    Quantization <span className="text-red-500">*</span>
                  </label>
                  <button
                    type="button"
                    className="text-gray-400 hover:text-gray-600 dark:hover:text-gray-300"
                    title="Weight precision. Lower precision reduces memory but doesn't affect KV cache."
                  >
                    <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 20 20">
                      <path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a1 1 0 000 2v3a1 1 0 001 1h1a1 1 0 100-2v-3a1 1 0 00-1-1H9z" clipRule="evenodd" />
                    </svg>
                  </button>
                </div>
                
                <div className="flex flex-wrap gap-2">
                  {dtypes.map((dtype) => (
                    <button
                      key={dtype.id}
                      type="button"
                      onClick={() => setFormData({ ...formData, dtype: dtype.id })}
                      disabled={estimating}
                      className={`px-3 py-2 rounded-md text-sm font-medium transition-colors border ${
                        formData.dtype === dtype.id
                          ? 'bg-blue-600 dark:bg-blue-500 text-white border-blue-600 dark:border-blue-500'
                          : 'bg-white dark:bg-gray-700 text-gray-700 dark:text-gray-300 border-gray-300 dark:border-gray-600 hover:bg-gray-50 dark:hover:bg-gray-600'
                      } disabled:opacity-50 disabled:cursor-not-allowed`}
                    >
                      {dtype.id.toUpperCase()}
                    </button>
                  ))}
                </div>
                <p className="text-xs text-gray-500 dark:text-gray-400">
                  Lower precision reduces weight memory but does not affect KV cache size
                </p>
              </div>
            </div>

            {/* GPU Configuration Container */}
            {formData.mode === 'single' ? (
              <>
                <div className="bg-white dark:bg-gray-800 rounded-lg p-4 border border-gray-200 dark:border-gray-700">
                  <GPUSelector
                    gpus={gpus}
                    value={formData.gpu_id}
                    count={formData.n_gpus}
                    onGpuChange={(gpu_id) => setFormData({ ...formData, gpu_id })}
                    onCountChange={(n_gpus) => setFormData({ ...formData, n_gpus })}
                    disabled={estimating}
                  />
                </div>

                {/* Tensor Parallelism Container */}
                <div className="bg-white dark:bg-gray-800 rounded-lg p-4 border border-gray-200 dark:border-gray-700">
                  <div className="space-y-2">
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
                      Tensor Parallelism (TP) <span className="text-red-500">*</span>
                    </label>
                    <select
                      value={formData.tp}
                      onChange={(e) => setFormData({ ...formData, tp: parseInt(e.target.value) })}
                      disabled={estimating || !formData.model_id}
                      className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:cursor-not-allowed dark:bg-gray-800 dark:border-gray-700 dark:text-white"
                    >
                      {validTPValues.map((tp) => (
                        <option key={tp} value={tp}>
                          {tp}
                        </option>
                      ))}
                    </select>
                    <p className="text-xs text-gray-500 dark:text-gray-400">
                      How many GPUs share one copy of the model
                    </p>
                  </div>
                </div>
              </>
            ) : (
              <div className="bg-white dark:bg-gray-800 rounded-lg p-4 border border-gray-200 dark:border-gray-700">
                <InventorySelector
                  gpus={gpus}
                  inventory={formData.inventory}
                  onChange={(inventory) => setFormData({ ...formData, inventory })}
                />
              </div>
            )}

            {/* Token Configuration Container */}
            <div className="bg-white dark:bg-gray-800 rounded-lg p-4 border border-gray-200 dark:border-gray-700">
              <div className="space-y-4">
                <h3 className="text-sm font-semibold text-gray-900 dark:text-white">Token Configuration</h3>
                <div className="grid grid-cols-2 gap-4">
                  <div className="space-y-2">
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
                      Input Tokens <span className="text-red-500">*</span>
                    </label>
                    <input
                      type="number"
                      min="1"
                      value={formData.input_tokens}
                      onChange={(e) => setFormData({ ...formData, input_tokens: parseInt(e.target.value) || 1 })}
                      disabled={estimating}
                      className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:cursor-not-allowed dark:bg-gray-800 dark:border-gray-700 dark:text-white"
                    />
                  </div>

                  <div className="space-y-2">
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
                      Output Tokens <span className="text-red-500">*</span>
                    </label>
                    <input
                      type="number"
                      min="1"
                      value={formData.output_tokens}
                      onChange={(e) => setFormData({ ...formData, output_tokens: parseInt(e.target.value) || 1 })}
                      disabled={estimating}
                      className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:cursor-not-allowed dark:bg-gray-800 dark:border-gray-700 dark:text-white"
                    />
                  </div>
                </div>
              </div>
            </div>

            {/* Traffic Mode Container */}
            <div className="bg-white dark:bg-gray-800 rounded-lg p-4 border border-gray-200 dark:border-gray-700">
              <div className="space-y-4">
              <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
                Traffic Mode <span className="text-red-500">*</span>
              </label>
              
              <div className="flex gap-6">
                <label className="flex items-center">
                  <input
                    type="radio"
                    value="users"
                    checked={formData.traffic_mode === 'users'}
                    onChange={(e) => setFormData({ ...formData, traffic_mode: e.target.value as TrafficMode })}
                    disabled={estimating}
                    className="mr-2"
                  />
                  <span className="text-gray-700 dark:text-gray-300">I know my number of users</span>
                </label>
                
                <label className="flex items-center">
                  <input
                    type="radio"
                    value="rps"
                    checked={formData.traffic_mode === 'rps'}
                    onChange={(e) => setFormData({ ...formData, traffic_mode: e.target.value as TrafficMode })}
                    disabled={estimating}
                    className="mr-2"
                  />
                  <span className="text-gray-700 dark:text-gray-300">I know my requests per second</span>
                </label>
              </div>

              {formData.traffic_mode === 'users' ? (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  <div className="space-y-2">
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
                      Number of Users <span className="text-red-500">*</span>
                    </label>
                    <input
                      type="number"
                      min="1"
                      value={formData.users || ''}
                      onChange={(e) => setFormData({ ...formData, users: parseInt(e.target.value) || undefined })}
                      disabled={estimating}
                      className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:cursor-not-allowed dark:bg-gray-800 dark:border-gray-700 dark:text-white"
                    />
                  </div>

                  <div className="space-y-2">
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
                      Active Ratio
                    </label>
                    <input
                      type="number"
                      min="0.01"
                      max="1"
                      step="0.01"
                      value={formData.active_ratio || 0.2}
                      onChange={(e) => setFormData({ ...formData, active_ratio: parseFloat(e.target.value) || 0.2 })}
                      disabled={estimating}
                      className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:cursor-not-allowed dark:bg-gray-800 dark:border-gray-700 dark:text-white"
                    />
                    <p className="text-xs text-gray-500 dark:text-gray-400">
                      Share of users generating at any moment (0 to 1)
                    </p>
                  </div>
                </div>
              ) : (
                <div className="space-y-2">
                  <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
                    Requests per Second <span className="text-red-500">*</span>
                  </label>
                  <input
                    type="number"
                    min="0.1"
                    step="0.1"
                    value={formData.rps || ''}
                    onChange={(e) => setFormData({ ...formData, rps: parseFloat(e.target.value) || undefined })}
                    disabled={estimating}
                    className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:cursor-not-allowed dark:bg-gray-800 dark:border-gray-700 dark:text-white"
                  />
                </div>
              )}
            </div>
            </div>

            {/* Performance Targets Container */}
            <div className="bg-white dark:bg-gray-800 rounded-lg p-4 border border-gray-200 dark:border-gray-700">
              <div className="space-y-4">
                <h3 className="text-sm font-semibold text-gray-900 dark:text-white">
                  Performance Targets (Optional)
                </h3>
                <p className="text-xs text-gray-600 dark:text-gray-400">
                  Leave empty to skip performance checks
                </p>

                <div className="space-y-4">
                  <div className="space-y-2">
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
                      TTFT Target (seconds)
                    </label>
                    <input
                      type="number"
                      min="0.01"
                      step="0.01"
                      value={formData.ttft_target_s || ''}
                      onChange={(e) => setFormData({ ...formData, ttft_target_s: e.target.value ? parseFloat(e.target.value) : undefined })}
                      disabled={estimating}
                      placeholder="e.g., 1.0"
                      className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:cursor-not-allowed dark:bg-gray-800 dark:border-gray-700 dark:text-white"
                    />
                  </div>

                  <div className="space-y-2">
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
                      TPOT Target (seconds)
                    </label>
                    <input
                      type="number"
                      min="0.001"
                      step="0.001"
                      value={formData.tpot_target_s || ''}
                      onChange={(e) => setFormData({ ...formData, tpot_target_s: e.target.value ? parseFloat(e.target.value) : undefined })}
                      disabled={estimating}
                      placeholder="e.g., 0.05"
                      className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:cursor-not-allowed dark:bg-gray-800 dark:border-gray-700 dark:text-white"
                    />
                  </div>

                  <div className="space-y-2">
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
                      Prefix Cache Hit Rate
                    </label>
                    <input
                      type="number"
                      min="0"
                      max="0.99"
                      step="0.01"
                      value={formData.prefix_hit_rate || 0}
                      onChange={(e) => setFormData({ ...formData, prefix_hit_rate: parseFloat(e.target.value) || 0 })}
                      disabled={estimating}
                      className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:cursor-not-allowed dark:bg-gray-800 dark:border-gray-700 dark:text-white"
                    />
                    <p className="text-xs text-gray-500 dark:text-gray-400">
                      Share of prompt served from cache (0 to 1)
                    </p>
                  </div>
                </div>
              </div>
            </div>
            {/* Advanced Settings Container */}
            <div className="bg-white dark:bg-gray-800 rounded-lg p-4 border border-gray-200 dark:border-gray-700">
              <button
                type="button"
                onClick={() => setShowAdvanced(!showAdvanced)}
                className="flex items-center gap-2 text-blue-600 dark:text-blue-400 hover:underline w-full"
              >
                <svg
                  className={`w-5 h-5 transition-transform ${showAdvanced ? 'rotate-90' : ''}`}
                  fill="none"
                  viewBox="0 0 24 24"
                  stroke="currentColor"
                >
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
                </svg>
                Advanced vLLM Settings
              </button>

              {showAdvanced && (
                <div className="mt-4 space-y-4">
                  <div className="space-y-2">
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
                      KV Cache Bytes per Token
                    </label>
                    <input
                      type="number"
                      min="0.5"
                      step="0.5"
                      value={formData.kv_bytes || 2.0}
                      onChange={(e) => setFormData({ ...formData, kv_bytes: parseFloat(e.target.value) || 2.0 })}
                      disabled={estimating}
                      className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:cursor-not-allowed dark:bg-gray-800 dark:border-gray-700 dark:text-white"
                    />
                    <p className="text-xs text-gray-500 dark:text-gray-400">
                      2.0 for FP16, 1.0 for FP8 KV cache (--kv-cache-dtype)
                    </p>
                  </div>

                  <div className="space-y-2">
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
                      GPU Memory Utilization
                    </label>
                    <input
                      type="number"
                      min="0.1"
                      max="1"
                      step="0.05"
                      value={formData.gpu_memory_utilization || 0.9}
                      onChange={(e) => setFormData({ ...formData, gpu_memory_utilization: parseFloat(e.target.value) || 0.9 })}
                      disabled={estimating}
                      className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:cursor-not-allowed dark:bg-gray-800 dark:border-gray-700 dark:text-white"
                    />
                    <p className="text-xs text-gray-500 dark:text-gray-400">
                      --gpu-memory-utilization (0 to 1)
                    </p>
                  </div>

                  <div className="space-y-2">
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
                      Per-GPU Overhead (GB)
                    </label>
                    <input
                      type="number"
                      min="0"
                      step="0.5"
                      value={formData.per_gpu_overhead_gb || 3.0}
                      onChange={(e) => setFormData({ ...formData, per_gpu_overhead_gb: parseFloat(e.target.value) || 3.0 })}
                      disabled={estimating}
                      className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:cursor-not-allowed dark:bg-gray-800 dark:border-gray-700 dark:text-white"
                    />
                    <p className="text-xs text-gray-500 dark:text-gray-400">
                      CUDA context and activations
                    </p>
                  </div>

                  <div className="space-y-2">
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300">
                      Max Number of Sequences
                    </label>
                    <input
                      type="number"
                      min="1"
                      value={formData.max_num_seqs || ''}
                      onChange={(e) => setFormData({ ...formData, max_num_seqs: e.target.value ? parseInt(e.target.value) : undefined })}
                      disabled={estimating}
                      placeholder="Auto"
                      className="w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:cursor-not-allowed dark:bg-gray-800 dark:border-gray-700 dark:text-white"
                    />
                    <p className="text-xs text-gray-500 dark:text-gray-400">
                      --max-num-seqs (leave empty for auto)
                    </p>
                  </div>
                </div>
              )}
            </div>

            {/* Submit Button */}
            <div className="pt-4">
              <button
                type="submit"
                disabled={estimating || !formData.model_id || !formData.dtype || (formData.mode === 'single' ? !formData.gpu_id : formData.inventory.length === 0)}
                className="w-full px-6 py-3 bg-blue-600 text-white font-medium rounded-md hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2 disabled:bg-gray-400 disabled:cursor-not-allowed transition-colors"
              >
                {estimating ? (
                  <span className="flex items-center justify-center gap-2">
                    <svg className="animate-spin h-5 w-5" viewBox="0 0 24 24">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none"></circle>
                      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                    </svg>
                    {formData.mode === 'inventory' ? 'Analyzing Options...' : 'Estimating...'}
                  </span>
                ) : (
                  formData.mode === 'inventory' ? 'Find Best Options' : 'Calculate Estimate'
                )}
              </button>
            </div>
          </form>
        </div>
      </div>

      {/* Main Area - Results */}
      <div className="flex-1 overflow-y-auto">
        <div className="max-w-6xl mx-auto px-8 py-8">
          {/* Header */}
          <div className="mb-8">
            <h1 className="text-3xl font-bold text-gray-900 dark:text-white mb-2">
              Results
            </h1>
            <p className="text-gray-600 dark:text-gray-400">
              GPU topology and performance estimates for LLM deployment
            </p>
          </div>
          {/* Results */}
          {inventoryResult ? (
            <div id="results" className="space-y-8">
              <DeploymentOptions 
                options={inventoryResult.options}
                gpus={gpus}
                modelName={models.find(m => m.id === formData.model_id)?.id || formData.model_id}
              />
            </div>
          ) : result ? (
            <div id="results" className="space-y-8">
              {/* Status Messages - Errors first */}
              {!result.valid && (
                <StatusMessages
                  errors={result.errors}
                  warnings={[]}
                  sloProblems={[]}
                />
              )}

              {/* GPU Topology - only if memory fit is calculated */}
              {result.memory && (
                <GPUTopology 
                  result={result} 
                  gpuName={gpus.find(g => g.id === formData.gpu_id)?.name || 'GPU'}
                  gpuImageUrl={gpus.find(g => g.id === formData.gpu_id)?.image_url}
                />
              )}

              {/* Deployment Summary - Full Width */}
              <DeploymentSummary 
                result={result}
                modelName={models.find(m => m.id === formData.model_id)?.id || formData.model_id}
                gpuName={gpus.find(g => g.id === formData.gpu_id)?.name || 'GPU'}
              />

              {/* Performance Metrics - Full Width */}
              {result.fits && (
                <PerformanceMetrics result={result} />
              )}

              {/* Status Messages - Warnings and SLO problems */}
              {(result.warnings.length > 0 || result.slo_problems.length > 0) && (
                <StatusMessages
                  errors={[]}
                  warnings={result.warnings}
                  sloProblems={result.slo_problems}
                />
              )}
            </div>
          ) : (
            <div className="flex items-center justify-center h-96">
              <div className="text-center">
                <svg className="w-16 h-16 mx-auto text-gray-300 dark:text-gray-600 mb-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M9 7h6m0 10v-3m-3 3h.01M9 17h.01M9 14h.01M12 14h.01M15 11h.01M12 11h.01M9 11h.01M7 21h10a2 2 0 002-2V5a2 2 0 00-2-2H7a2 2 0 00-2 2v14a2 2 0 002 2z" />
                </svg>
                <h3 className="text-sm font-semibold text-gray-700 dark:text-gray-300 uppercase tracking-wide mb-2">
                  No Configuration
                </h3>
                <p className="text-sm text-gray-500 dark:text-gray-400">
                  {formData.mode === 'inventory' 
                    ? 'Add GPUs to inventory and find the best deployment options'
                    : 'Configure deployment parameters and calculate estimate'
                  }
                </p>
              </div>
            </div>
          )}

          {/* Footer */}
          <footer className="mt-16 pb-8 text-center text-[10px] text-gray-500 dark:text-gray-400 border-t border-gray-200 dark:border-gray-700 pt-8">
            <p>
              vLLM Inference Sizing Calculator • Roofline model estimates
            </p>
            <p className="mt-1">
              Results are specific to vLLM and may vary with other inference engines
            </p>
          </footer>
        </div>
      </div>
    </div>
    </>
  );
}
