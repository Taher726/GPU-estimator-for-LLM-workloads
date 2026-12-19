# vLLM Inference Sizing Calculator - Frontend

Next.js frontend for the GPU estimator tool. Allows users to configure LLM deployments and get estimates for memory usage, performance, and feasibility.

## Prerequisites

- Node.js 20+ and npm
- Backend API running (see `../backend/README.md`)

## Setup

1. Install dependencies:
```bash
npm install
```

2. Configure the API URL (optional):
```bash
# Create .env.local if you need a different backend URL
echo "NEXT_PUBLIC_API_URL=http://localhost:8000" > .env.local
```

## Development

Start the development server:
```bash
npm run dev
```

The app will be available at http://localhost:3000

Make sure the backend is running at http://localhost:8000 before using the frontend.

## Production Build

```bash
npm run build
npm start
```

## Features

- **Model Search**: Search and filter through available LLM models
- **Configuration Form**: Set GPU type, parallelism, workload, and performance targets
- **Real-time Validation**: TP values validated based on model architecture
- **Visual Results**: 
  - Verdict card showing feasibility
  - Memory breakdown visualization per GPU
  - Performance metrics (TTFT, TPOT, throughput)
  - Error, warning, and SLO problem messages
- **Advanced Settings**: vLLM-specific configuration options

## API Integration

The frontend connects to the FastAPI backend with these endpoints:

- `GET /models` - List available models
- `GET /gpus` - List available GPU types
- `GET /dtypes` - List quantization options
- `GET /models/{id}/valid-tp?max_gpus=N` - Get valid TP values for a model
- `POST /estimate` - Calculate estimate for a configuration

See `lib/api-client.ts` for the API client implementation.

## Project Structure

```
frontend/
├── app/
│   ├── page.tsx           # Main estimation page
│   ├── layout.tsx         # Root layout
│   └── globals.css        # Global styles
├── components/
│   ├── model-selector.tsx # Model search/selection
│   ├── verdict-card.tsx   # Result summary
│   ├── memory-bar.tsx     # Memory visualization
│   ├── speed-metrics.tsx  # Performance display
│   └── messages-list.tsx  # Errors/warnings
├── lib/
│   ├── types.ts           # TypeScript types
│   └── api-client.ts      # Backend API client
└── .env.local             # Environment config
```

## Tech Stack

- **Framework**: Next.js 16 (App Router)
- **Language**: TypeScript
- **Styling**: Tailwind CSS
- **State Management**: React hooks (useState, useEffect)
