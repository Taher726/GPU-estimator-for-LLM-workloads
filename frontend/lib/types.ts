// API Type Definitions based on FRONTEND-GUIDE.md

export interface Model {
  id: string;
  type: 'dense' | 'moe';
  params: number; // billions
  active_params: number; // MoE only, 0 for dense
  max_ctx: number;
}

export interface GPU {
  id: string;
  name: string;
  vram_gb: number;
  bandwidth_gbs: number;
  has_nvlink: boolean;
  image_url?: string;
}

export interface Dtype {
  id: string;
  label: string;
}

export type TrafficMode = 'users' | 'rps';

export interface WorkloadUsers {
  input_tokens: number;
  output_tokens: number;
  users: number;
  active_ratio: number;
  ttft_target_s?: number;
  tpot_target_s?: number;
  prefix_hit_rate?: number;
}

export interface WorkloadRPS {
  input_tokens: number;
  output_tokens: number;
  rps: number;
  ttft_target_s?: number;
  tpot_target_s?: number;
  prefix_hit_rate?: number;
}

export type Workload = WorkloadUsers | WorkloadRPS;

export interface EngineConfig {
  kv_bytes?: number;
  gpu_memory_utilization?: number;
  per_gpu_overhead_gb?: number;
  max_num_seqs?: number;
}

export interface EstimateRequest {
  model_id: string;
  dtype: string;
  gpu_id: string;
  n_gpus: number;
  tp: number;
  workload: Workload;
  engine?: EngineConfig;
}

export interface InventoryGpu {
  gpu_id: string;
  quantity: number;
}

export interface InventoryRequest {
  model_id: string;
  dtype: string;
  inventory: InventoryGpu[];
  workload: Workload;
  engine?: EngineConfig;
}

export interface MemoryBreakdown {
  usable_gb: number;
  weights_gb: number;
  kv_gb: number;
  overhead_gb: number;
  free_gb: number;
  kv_per_seq_gb: number;
}

export interface EstimateResponse {
  ok: boolean;
  valid: boolean;
  fits: boolean;
  meets_slo: boolean;
  n_gpus: number;
  tp: number;
  replicas: number;
  memory: MemoryBreakdown | null;
  max_concurrent_seqs: number;
  concurrent_requests: number;
  batch: number;
  ttft_s: number | null;
  tpot_s: number | null;
  e2e_latency_s: number | null;
  throughput_tok_s: number | null;
  bottleneck: 'memory' | 'compute' | null;
  errors: string[];
  warnings: string[];
  slo_problems: string[];
}

export interface DeploymentOption {
  rank: number;
  gpu_id: string;
  gpu_name: string;
  n_gpus: number;
  tp: number;
  estimate: EstimateResponse;
  performance_score: number;
  reason: string;
}

export interface InventoryEstimateResponse {
  options: DeploymentOption[];
}

export interface FormData {
  // Mode
  mode: 'single' | 'inventory';
  
  // Required
  model_id: string;
  dtype: string;
  
  // Single GPU mode
  gpu_id: string;
  n_gpus: number;
  tp: number;
  
  // Inventory mode
  inventory: InventoryGpu[];
  
  // Workload
  input_tokens: number;
  output_tokens: number;
  traffic_mode: TrafficMode;
  
  // Traffic-specific
  users?: number;
  active_ratio?: number;
  rps?: number;
  
  // Optional
  ttft_target_s?: number;
  tpot_target_s?: number;
  prefix_hit_rate?: number;
  
  // Advanced
  kv_bytes?: number;
  gpu_memory_utilization?: number;
  per_gpu_overhead_gb?: number;
  max_num_seqs?: number;
}
