export type DocumentRecord = {
  document_id: string;
  filename: string;
  size_bytes: number;
  chunk_count: number;
  created_at: string;
};

export type Health = {
  status: string;
  documents: number;
  chunks: number;
  indexed_vectors: number;
  embedding_fingerprint: string;
};

export type StageCandidate = {
  rank: number;
  chunk_id: string;
  filename: string;
  page_number: number | null;
  text: string;
  score: number | null;
  score_label?: string;
};

export type RetrievalDebug = {
  stages: {
    bm25: StageCandidate[];
    vector: StageCandidate[];
    rrf: StageCandidate[];
    rerank: StageCandidate[];
  };
  rerank_enabled: boolean;
  timings_ms: {
    bm25: number;
    vector: number;
    rrf: number;
    rerank: number;
    generation: number;
    total: number;
  };
  candidate_counts: {
    bm25: number;
    vector: number;
    rrf: number;
    rerank: number;
    final: number;
  };
};

export type ChunkPreview = {
  filename: string;
  strategy: 'paragraph' | 'fixed' | 'markdown_heading';
  max_chars: number;
  overlap: number;
  chunk_count: number;
  chunks: { index: number; text: string; page_number: number | null }[];
};

export type Citation = {
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number | null;
  text: string;
  score: number | null;
};

export type QueryResult = {
  answer: string;
  sources: Citation[];
  debug?: RetrievalDebug | null;
};

const apiBase = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ?? '';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${apiBase}${path}`, init);
  } catch {
    throw new Error('连接不到 RAG 服务。请确认 FastAPI 正在 127.0.0.1:8000 运行。');
  }
  if (!response.ok) {
    let detail = `请求失败（${response.status}）`;
    try {
      const body = await response.json();
      detail = body.detail ?? detail;
    } catch {
      // Keep the HTTP status when the server returned a non-JSON response.
    }
    throw new Error(detail);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

export const api = {
  health: () => request<Health>('/health'),
  documents: () => request<DocumentRecord[]>('/api/v1/documents'),
  upload: async (file: File) => {
    const body = new FormData();
    body.append('file', file);
    return request<DocumentRecord>('/api/v1/documents', { method: 'POST', body });
  },
  remove: (documentId: string) =>
    request<void>(`/api/v1/documents/${encodeURIComponent(documentId)}`, { method: 'DELETE' }),
  query: (question: string) =>
    request<QueryResult>('/api/v1/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, top_k: 5, include_debug: true }),
    }),
  rebuild: () =>
    request<{ status: string; chunks_reembedded: number }>('/api/v1/index/rebuild', { method: 'POST' }),
  chunkPreview: async (file: File, strategy: ChunkPreview['strategy'], maxChars: number, overlap: number) => {
    const body = new FormData();
    body.append('file', file);
    return request<ChunkPreview>(
      `/api/v1/chunk-preview?strategy=${encodeURIComponent(strategy)}&max_chars=${maxChars}&overlap=${overlap}`,
      { method: 'POST', body },
    );
  },
};
