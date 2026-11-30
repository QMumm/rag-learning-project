import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function response(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

describe('RAG workbench', () => {
  it('submits a question and displays the answer, source, and retrieval stages', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch');
    fetchMock.mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/health')) return response({ status: 'ok', documents: 1, chunks: 2, indexed_vectors: 2, embedding_fingerprint: 'ollama:bge-m3' });
      if (url.includes('/api/v1/documents')) return response([{ document_id: 'doc-1', filename: 'lesson.md', size_bytes: 120, chunk_count: 2, created_at: new Date().toISOString() }]);
      if (url.includes('/api/v1/query')) {
        expect(JSON.parse(String(init?.body))).toMatchObject({ question: 'RRF 是什么？', include_debug: true });
        return response({
          answer: 'RRF 按排名融合候选。',
          sources: [{ chunk_id: 'c1', document_id: 'doc-1', filename: 'lesson.md', page_number: null, text: 'RRF 使用倒数排名。', score: 0.03 }],
          debug: { rerank_enabled: false, stages: { bm25: [], vector: [], rrf: [{ rank: 1, chunk_id: 'c1', filename: 'lesson.md', page_number: null, text: 'RRF 使用倒数排名。', score: 0.03 }], rerank: [] } },
        });
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    render(<App />);
    await userEvent.type(await screen.findByRole('textbox', { name: '输入问题' }), 'RRF 是什么？');
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));

    expect(await screen.findByText('RRF 按排名融合候选。')).toBeInTheDocument();
    expect(screen.getByText('lesson.md')).toBeInTheDocument();
    expect(screen.getByText('检索链路')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /排名融合 RRF/ }));
    expect(screen.getByText('RRF 使用倒数排名。')).toBeInTheDocument();
  });

  it('shows a connection hint when the health endpoint is unavailable', async () => {
    vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('offline'));
    render(<App />);
    await waitFor(() => expect(screen.getAllByText(/连接不到 RAG 服务/).length).toBeGreaterThan(0));
  });
});
