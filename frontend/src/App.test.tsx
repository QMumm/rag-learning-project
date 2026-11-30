import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen, waitFor, within } from '@testing-library/react';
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
          debug: { rerank_enabled: false, timings_ms: { bm25: 1, vector: 2, rrf: 1, rerank: 0, generation: 4, total: 8 }, candidate_counts: { bm25: 1, vector: 1, rrf: 1, rerank: 0, final: 1 }, stages: { bm25: [], vector: [], rrf: [{ rank: 1, chunk_id: 'c1', filename: 'lesson.md', page_number: null, text: 'RRF 使用倒数排名。', score: 0.03 }], rerank: [] } },
        });
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    render(<App />);
    await userEvent.type(await screen.findByRole('textbox', { name: '输入问题' }), 'RRF 是什么？');
    await userEvent.click(screen.getByRole('button', { name: '发送问题' }));

    expect(await screen.findByText('RRF 按排名融合候选。')).toBeInTheDocument();
    expect(screen.getAllByText('lesson.md').length).toBeGreaterThan(0);
    expect(screen.getByRole('heading', { name: '检索链路' })).toBeInTheDocument();
    const metrics = screen.getByLabelText('检索耗时与候选统计');
    expect(within(metrics).getByText('8.0 ms')).toBeInTheDocument();
    expect(within(metrics).getByText('未启用')).toBeInTheDocument();
    expect(within(metrics).getByText(/重排 0，最终引用 1/)).toBeInTheDocument();
    expect(screen.getByText('RRF 使用倒数排名。')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /排名融合 RRF/ }));
    expect(screen.queryByText('RRF 使用倒数排名。')).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /排名融合 RRF/ }));
    expect(screen.getByText('RRF 使用倒数排名。')).toBeInTheDocument();
  });

  it('previews a file with custom settings without adding it to the library', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/health')) return response({ status: 'ok', documents: 0, chunks: 0, indexed_vectors: 0, embedding_fingerprint: 'test' });
      if (url.includes('/api/v1/documents')) return response([]);
      if (url.includes('/api/v1/chunk-preview')) return response({ filename: 'preview.md', strategy: 'markdown_heading', max_chars: 200, overlap: 20, chunk_count: 1, chunks: [{ index: 0, text: '# Heading content', page_number: null }] });
      throw new Error(`Unexpected request: ${url}`);
    });
    render(<App />);
    await userEvent.selectOptions(screen.getByRole('combobox', { name: '切分策略' }), 'markdown_heading');
    const length = screen.getByRole('spinbutton', { name: '片段长度' });
    await userEvent.clear(length);
    expect(screen.getByRole('button', { name: '选择文件预览' })).toBeDisabled();
    await userEvent.type(length, '200');
    const overlap = screen.getByRole('spinbutton', { name: '重叠字符' });
    await userEvent.clear(overlap);
    await userEvent.type(overlap, '200');
    expect(screen.getByRole('button', { name: '选择文件预览' })).toBeDisabled();
    await userEvent.clear(overlap);
    await userEvent.type(overlap, '20');
    expect(screen.getByRole('button', { name: '选择文件预览' })).toBeEnabled();
    await userEvent.upload(screen.getByLabelText('选择切分实验文件'), new File(['# Heading content'], 'preview.md', { type: 'text/markdown' }));
    expect(await screen.findByText('# Heading content')).toBeInTheDocument();
    const previewCall = fetchMock.mock.calls.find(([url]) => String(url).includes('/chunk-preview'));
    expect(String(previewCall?.[0])).toContain('strategy=markdown_heading&max_chars=200&overlap=20');
    expect((previewCall?.[1]?.body as FormData).get('file')).toBeInstanceOf(File);
    expect(fetchMock.mock.calls.some(([url, init]) => String(url).includes('/documents') && init?.method === 'POST')).toBe(false);
  });

  it('shows a connection hint when the health endpoint is unavailable', async () => {
    vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('offline'));
    render(<App />);
    await waitFor(() => expect(screen.getAllByText(/连接不到 RAG 服务/).length).toBeGreaterThan(0));
  });
});
