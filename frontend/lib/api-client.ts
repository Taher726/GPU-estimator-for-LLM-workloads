// Real API client for the backend
import { 
  Model, 
  GPU, 
  Dtype, 
  EstimateRequest, 
  EstimateResponse,
  InventoryRequest,
  InventoryEstimateResponse 
} from './types';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
    this.name = 'ApiError';
  }
}

async function fetchJson<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${endpoint}`, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      ...options?.headers,
    },
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({ detail: 'Unknown error' }));
    throw new ApiError(
      response.status,
      errorData.detail || `HTTP ${response.status}: ${response.statusText}`
    );
  }

  return response.json();
}

export async function getModels(status?: string): Promise<Model[]> {
  const params = status ? `?status=${status}` : '';
  return fetchJson<Model[]>(`/models${params}`);
}

export async function getGPUs(): Promise<GPU[]> {
  return fetchJson<GPU[]>('/gpus');
}

export async function getDtypes(): Promise<Dtype[]> {
  return fetchJson<Dtype[]>('/dtypes');
}

export async function getValidTP(modelId: string, maxGpus: number): Promise<number[]> {
  return fetchJson<number[]>(`/models/${modelId}/valid-tp?max_gpus=${maxGpus}`);
}

export async function postEstimate(request: EstimateRequest): Promise<EstimateResponse> {
  return fetchJson<EstimateResponse>('/estimate', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function postInventoryEstimate(request: InventoryRequest): Promise<InventoryEstimateResponse> {
  return fetchJson<InventoryEstimateResponse>('/estimate-inventory', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

export async function checkHealth(): Promise<{ status: string }> {
  return fetchJson<{ status: string }>('/health');
}
