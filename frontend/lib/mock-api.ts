// Mock API responses until backend is ready
import { Model, GPU, EstimateRequest, EstimateResponse } from './types';

// Mock model catalog - sample data
export const MOCK_MODELS: Model[] = [
  {
    id: 'llama3_1_8b',
    name: 'Llama 3.1 8B',
    type: 'dense',
    params: 8,
    max_ctx: 128000,
    tags: ['llama', 'meta'],
    status: 'active',
    released: '2024-07'
  },
  {
    id: 'llama3_1_70b',
    name: 'Llama 3.1 70B',
    type: 'dense',
    params: 70,
    max_ctx: 128000,
    tags: ['llama', 'meta'],
    status: 'active',
    released: '2024-07'
  },
  {
    id: 'llama3_1_405b',
    name: 'Llama 3.1 405B',
    type: 'dense',
    params: 405,
    max_ctx: 128000,
    tags: ['llama', 'meta'],
    status: 'active',
    released: '2024-07'
  },
  {
    id: 'mixtral_8x7b',
    name: 'Mixtral 8x7B',
    type: 'moe',
    params: 47,
    active_params: 13,
    max_ctx: 32768,
    tags: ['mixtral', 'mistral'],
    status: 'active',
    released: '2023-12'
  },
  {
    id: 'mistral_7b',
    name: 'Mistral 7B',
    type: 'dense',
    params: 7,
    max_ctx: 32768,
    tags: ['mistral'],
    status: 'active',
    released: '2023-09'
  },
  {
    id: 'qwen2_5_72b',
    name: 'Qwen 2.5 72B',
    type: 'dense',
    params: 72,
    max_ctx: 131072,
    tags: ['qwen', 'alibaba'],
    status: 'active',
    released: '2024-09'
  },
  {
    id: 'deepseek_v3',
    name: 'DeepSeek V3',
    type: 'moe',
    params: 671,
    active_params: 37,
    max_ctx: 65536,
    tags: ['deepseek', 'moe'],
    status: 'active',
    released: '2024-12'
  }
];

// Mock GPU catalog
export const MOCK_GPUS: GPU[] = [
  { id: 'h100_80gb', name: 'H100 80GB', vram_gb: 80, memory_bandwidth_gb_s: 3350, has_nvlink: true },
  { id: 'h100_sxm_80gb', name: 'H100 SXM 80GB', vram_gb: 80, memory_bandwidth_gb_s: 3350, has_nvlink: true },
  { id: 'a100_80gb', name: 'A100 80GB', vram_gb: 80, memory_bandwidth_gb_s: 2039, has_nvlink: true },
  { id: 'a100_40gb', name: 'A100 40GB', vram_gb: 40, memory_bandwidth_gb_s: 1555, has_nvlink: true },
  { id: 'l40s', name: 'L40S', vram_gb: 48, memory_bandwidth_gb_s: 864, has_nvlink: false },
  { id: 'l4', name: 'L4', vram_gb: 24, memory_bandwidth_gb_s: 300, has_nvlink: false },
  { id: 'rtx_4090', name: 'RTX 4090', vram_gb: 24, memory_bandwidth_gb_s: 1008, has_nvlink: false },
];

// Valid dtype options
export const VALID_DTYPES = ['fp16', 'fp8', 'int4', 'int8'];

// Mock estimate responses based on FRONTEND-GUIDE.md section 6
export async function mockEstimate(request: EstimateRequest): Promise<EstimateResponse> {
  // Simulate network delay
  await new Promise(resolve => setTimeout(resolve, 500));

  // Mock response A: Everything fine (Llama 8B, fp16, 2x H100)
  if (request.model_id === 'llama3_1_8b' && request.dtype === 'fp16' && request.n_gpus === 2) {
    return {
      ok: true,
      valid: true,
      fits: true,
      meets_slo: true,
      n_gpus: 2,
      tp: request.tp,
      replicas: request.n_gpus / request.tp,
      memory: {
        usable_gb: 72.0,
        weights_gb: 16.0,
        kv_gb: 6.5,
        overhead_gb: 3.0,
        free_gb: 46.5,
        kv_per_seq_gb: 0.2
      },
      max_concurrent_seqs: 275,
      concurrent_requests: 20.0,
      batch: 20,
      ttft_s: 0.21,
      tpot_s: 0.014,
      e2e_latency_s: 7.2,
      throughput_tok_s: 3800,
      bottleneck: 'memory',
      errors: [],
      warnings: [],
      slo_problems: []
    };
  }

  // Mock response B: Does not fit (Llama 70B, fp16, 1 GPU)
  if (request.model_id === 'llama3_1_70b' && request.dtype === 'fp16' && request.n_gpus === 1) {
    return {
      ok: false,
      valid: true,
      fits: false,
      meets_slo: false,
      n_gpus: 1,
      tp: 1,
      replicas: 1,
      memory: {
        usable_gb: 72.0,
        weights_gb: 141.2,
        kv_gb: 0.0,
        overhead_gb: 3.0,
        free_gb: -72.2,
        kv_per_seq_gb: 0.5
      },
      max_concurrent_seqs: 0,
      concurrent_requests: 0.0,
      batch: 0,
      ttft_s: null,
      tpot_s: null,
      e2e_latency_s: null,
      throughput_tok_s: null,
      bottleneck: null,
      errors: ['weights (141.2 GB/GPU) + overhead (3.0 GB) exceed usable VRAM (72.0 GB/GPU): use more GPUs (higher tp) or quantise'],
      warnings: [],
      slo_problems: []
    };
  }

  // Mock response C: Invalid TP configuration
  if (request.tp === 3 && request.model_id === 'llama3_1_8b') {
    return {
      ok: false,
      valid: false,
      fits: false,
      meets_slo: false,
      n_gpus: request.n_gpus,
      tp: 3,
      replicas: 0,
      memory: null,
      max_concurrent_seqs: 0,
      concurrent_requests: 0.0,
      batch: 0,
      ttft_s: null,
      tpot_s: null,
      e2e_latency_s: null,
      throughput_tok_s: null,
      bottleneck: null,
      errors: ['tp=3 does not divide the attention/KV heads of this model'],
      warnings: [],
      slo_problems: []
    };
  }

  // Mock response D: Works but misses targets
  const hasStrictTargets = request.workload.ttft_target_s && request.workload.ttft_target_s < 1.0;
  if (hasStrictTargets) {
    return {
      ok: false,
      valid: true,
      fits: true,
      meets_slo: false,
      n_gpus: request.n_gpus,
      tp: request.tp,
      replicas: request.n_gpus / request.tp,
      memory: {
        usable_gb: 72.0,
        weights_gb: 16.0,
        kv_gb: 54.0,
        overhead_gb: 3.0,
        free_gb: -1.0,
        kv_per_seq_gb: 0.2
      },
      max_concurrent_seqs: 270,
      concurrent_requests: 50.0,
      batch: 50,
      ttft_s: 1.8,
      tpot_s: 0.09,
      e2e_latency_s: 46.8,
      throughput_tok_s: 2500,
      bottleneck: 'memory',
      errors: [],
      warnings: ['KV cache is 85% full: little room for bursts'],
      slo_problems: ['TTFT 1800 ms > target 500 ms', 'TPOT 90.0 ms > target 50.0 ms']
    };
  }

  // Default: reasonable configuration
  return {
    ok: true,
    valid: true,
    fits: true,
    meets_slo: true,
    n_gpus: request.n_gpus,
    tp: request.tp,
    replicas: request.n_gpus / request.tp,
    memory: {
      usable_gb: 72.0,
      weights_gb: 28.0,
      kv_gb: 15.0,
      overhead_gb: 3.0,
      free_gb: 26.0,
      kv_per_seq_gb: 0.3
    },
    max_concurrent_seqs: 50,
    concurrent_requests: 15.0,
    batch: 15,
    ttft_s: 0.35,
    tpot_s: 0.025,
    e2e_latency_s: 12.5,
    throughput_tok_s: 2000,
    bottleneck: 'memory',
    errors: [],
    warnings: [],
    slo_problems: []
  };
}

// Get valid TP values for a model (mock implementation)
export function getValidTP(modelId: string, maxGpus: number): number[] {
  // Most models support powers of 2
  const powers = [1, 2, 4, 8, 16, 32, 64].filter(tp => tp <= maxGpus);
  
  // Some models have restrictions (e.g., must divide attention heads)
  // This is a simplified mock - real API will return exact valid values
  return powers;
}

export async function mockGetModels(): Promise<Model[]> {
  await new Promise(resolve => setTimeout(resolve, 100));
  return MOCK_MODELS;
}

export async function mockGetGPUs(): Promise<GPU[]> {
  await new Promise(resolve => setTimeout(resolve, 100));
  return MOCK_GPUS;
}
