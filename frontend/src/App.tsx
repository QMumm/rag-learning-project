import { useCallback, useEffect, useRef, useState, type ChangeEvent, type DragEvent, type FormEvent } from 'react';
import {
  ArrowDown, ArrowRight, ArrowUpRight, BookOpen, ChevronDown, ChevronRight,
  CircleHelp, File, FileText, FileUp, FlaskConical, Layers3, LoaderCircle, MessageCircle,
  MoreHorizontal, PanelLeftClose, Plus, RefreshCw, Search, Send, Settings2, Sparkles,
  Trash2, UploadCloud, X,
} from 'lucide-react';
import { api, type ChunkPreview, type DocumentRecord, type Health, type QueryResult, type RetrievalDebug, type StageCandidate } from './api';

type ChatEntry = { id: string; question: string; result: QueryResult; createdAt: string };
type MobilePanel = 'library' | 'chat' | 'inspect';

const stageMeta = [
  { id: 'bm25', name: '关键词召回', tag: 'BM25', color: 'violet', description: '按词项匹配和词频排序' },
  { id: 'vector', name: '语义召回', tag: 'VECTOR', color: 'blue', description: '按向量距离寻找语义相关片段' },
  { id: 'rrf', name: '排名融合', tag: 'RRF', color: 'amber', description: '融合不同召回器的候选名次' },
  { id: 'rerank', name: '精排相关性', tag: 'RERANK', color: 'green', description: '模型重新评估问题与片段的相关度' },
] as const;

const sampleQuestions = ['RAG 的两个阶段是什么？', 'BM25 和向量检索有什么区别？', '如何评估检索效果？'];

function formatSize(size: number): string {
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / (1024 * 1024)).toFixed(1)} MB`;
}

function formatTime(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? '刚刚' : date.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' });
}

function FileMark({ filename }: { filename: string }) {
  const ext = filename.split('.').pop()?.toLowerCase();
  return <span className={`file-mark file-mark-${ext === 'pdf' ? 'pdf' : ext === 'docx' ? 'doc' : 'text'}`}><FileText size={15} /></span>;
}

function App() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [health, setHealth] = useState<Health | null>(null);
  const [serviceError, setServiceError] = useState('');
  const [draft, setDraft] = useState('');
  const [chat, setChat] = useState<ChatEntry[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [rebuilding, setRebuilding] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [activePanel, setActivePanel] = useState<MobilePanel>('chat');
  const [expandedStages, setExpandedStages] = useState<string[]>(['rrf']);
  const [expandedSources, setExpandedSources] = useState<string[]>([]);
  const [chunkStrategy, setChunkStrategy] = useState<ChunkPreview['strategy']>('paragraph');
  const [chunkMaxChars, setChunkMaxChars] = useState(800);
  const [chunkOverlap, setChunkOverlap] = useState(120);
  const chunkParamsValid = Number.isInteger(chunkMaxChars) && chunkMaxChars >= 80 && chunkMaxChars <= 4000 && Number.isInteger(chunkOverlap) && chunkOverlap >= 0 && chunkOverlap < chunkMaxChars;
  const [chunkPreview, setChunkPreview] = useState<ChunkPreview | null>(null);
  const [chunkPreviewing, setChunkPreviewing] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const chunkPreviewInput = useRef<HTMLInputElement>(null);
  const questionInput = useRef<HTMLTextAreaElement>(null);

  const refreshWorkspace = useCallback(async () => {
    const [healthResult, documentsResult] = await Promise.allSettled([api.health(), api.documents()]);
    if (healthResult.status === 'fulfilled') {
      setHealth(healthResult.value);
      setServiceError('');
    } else {
      setHealth(null);
      setServiceError(healthResult.reason instanceof Error ? healthResult.reason.message : '服务暂时不可用');
    }
    if (documentsResult.status === 'fulfilled') setDocuments(documentsResult.value);
  }, []);

  useEffect(() => { void refreshWorkspace(); }, [refreshWorkspace]);

  const uploadFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList);
    if (!files.length) return;
    setUploading(true);
    try {
      for (const file of files) await api.upload(file);
      await refreshWorkspace();
      setActivePanel('library');
    } catch (error) {
      setServiceError(error instanceof Error ? error.message : '上传失败');
    } finally {
      setUploading(false);
      if (fileInput.current) fileInput.current.value = '';
    }
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    if (event.target.files) void uploadFiles(event.target.files);
  };

  const handleDrop = (event: DragEvent<HTMLElement>) => {
    event.preventDefault();
    setIsDragging(false);
    void uploadFiles(event.dataTransfer.files);
  };

  const handleAsk = async (event?: FormEvent<HTMLFormElement>, suggested?: string) => {
    event?.preventDefault();
    const nextQuestion = (suggested ?? draft).trim();
    if (!nextQuestion || isLoading) return;
    setDraft('');
    setIsLoading(true);
    setActivePanel('chat');
    try {
      const result = await api.query(nextQuestion);
      setChat((items) => [{ id: crypto.randomUUID(), question: nextQuestion, result, createdAt: new Date().toISOString() }, ...items]);
      setExpandedStages(['rrf']);
      setExpandedSources([]);
    } catch (error) {
      setServiceError(error instanceof Error ? error.message : '暂时无法完成提问');
    } finally {
      setIsLoading(false);
      questionInput.current?.focus();
    }
  };

  const deleteDocument = async (document: DocumentRecord) => {
    try {
      await api.remove(document.document_id);
      await refreshWorkspace();
    } catch (error) {
      setServiceError(error instanceof Error ? error.message : '删除失败');
    }
  };

  const rebuildIndex = async () => {
    setRebuilding(true);
    try {
      await api.rebuild();
      await refreshWorkspace();
    } catch (error) {
      setServiceError(error instanceof Error ? error.message : '索引重建失败');
    } finally {
      setRebuilding(false);
    }
  };

  const previewChunks = async (file?: File) => {
    const selected = file ?? chunkPreviewInput.current?.files?.[0];
    if (!selected || !chunkParamsValid || chunkPreviewing) return;
    setChunkPreviewing(true);
    try {
      setChunkPreview(await api.chunkPreview(selected, chunkStrategy, chunkMaxChars, chunkOverlap));
    } catch (error) {
      setServiceError(error instanceof Error ? error.message : '切分预览失败');
    } finally {
      setChunkPreviewing(false);
      if (chunkPreviewInput.current) chunkPreviewInput.current.value = '';
    }
  };

  const toggleStage = (stage: string) => {
    setExpandedStages((current) => current.includes(stage) ? current.filter((id) => id !== stage) : [...current, stage]);
  };

  const toggleSource = (source: string) => {
    setExpandedSources((current) => current.includes(source) ? current.filter((id) => id !== source) : [...current, source]);
  };

  const currentEntry = chat[0];
  const debug: RetrievalDebug | null = currentEntry?.result.debug ?? null;
  const totalCandidates = debug ? new Set(Object.values(debug.stages).flat().map((candidate) => candidate.chunk_id)).size : 0;
  const timings = debug?.timings_ms ?? { bm25: 0, vector: 0, rrf: 0, rerank: 0, generation: 0, total: 0 };
  const candidateCounts = debug?.candidate_counts ?? { bm25: 0, vector: 0, rrf: 0, rerank: 0, final: 0 };
  const indexNeedsRebuild = health?.status === 'needs_rebuild';

  return (
    <div className={`app-shell${isDragging ? ' is-dragging' : ''}`} onDragOver={(event) => { event.preventDefault(); setIsDragging(true); }} onDragLeave={(event) => { if (event.currentTarget === event.target) setIsDragging(false); }} onDrop={handleDrop}>
      {isDragging && <div className="drop-overlay"><div className="drop-overlay-card"><UploadCloud size={32} /><strong>松开鼠标，加入学习资料</strong><span>支持 PDF、DOCX、TXT 和 Markdown</span></div></div>}

      <header className="topbar">
        <a className="brand" href="#home" aria-label="RAG Studio 首页">
          <span className="brand-symbol"><Layers3 size={19} strokeWidth={2.4} /></span>
          <span className="brand-name">rag<span>studio</span></span>
          <span className="brand-edition">学习工作台</span>
        </a>
        <div className="topbar-center"><span className="workspace-dot" />本地工作区 <ChevronDown size={14} /></div>
        <div className="topbar-actions">
          <span className={`service-pill${health ? ' is-online' : ' is-offline'}`}><span className="status-dot" />{health ? '服务已连接' : '等待连接'}</span>
          <button className="icon-button top-settings" aria-label="设置" title="设置"><Settings2 size={17} /></button>
          <div className="avatar" title="本地学习空间">R</div>
        </div>
      </header>

      <div className="mobile-tabs" role="tablist" aria-label="工作区面板">
        <button role="tab" aria-selected={activePanel === 'library'} className={activePanel === 'library' ? 'active' : ''} onClick={() => setActivePanel('library')}><BookOpen size={15} />资料</button>
        <button role="tab" aria-selected={activePanel === 'chat'} className={activePanel === 'chat' ? 'active' : ''} onClick={() => setActivePanel('chat')}><MessageCircle size={15} />问答</button>
        <button role="tab" aria-selected={activePanel === 'inspect'} className={activePanel === 'inspect' ? 'active' : ''} onClick={() => setActivePanel('inspect')}><FlaskConical size={15} />检索链路</button>
      </div>

      <div className="workspace-grid">
        <aside className={`library-panel panel-surface mobile-${activePanel}`} aria-label="知识库资料">
          <div className="panel-heading">
            <div><span className="eyebrow">YOUR LIBRARY</span><h1>知识库</h1></div>
            <button className="icon-button" aria-label="收起资料栏" title="收起资料栏"><PanelLeftClose size={17} /></button>
          </div>
          <div className="collection-card">
            <div className="collection-icon"><BookOpen size={18} /></div>
            <div className="collection-copy"><strong>我的学习资料</strong><span>默认知识集合</span></div>
            <button className="icon-button tiny-button" aria-label="知识库选项"><MoreHorizontal size={17} /></button>
          </div>
          <div className="library-summary">
            <span><strong>{health?.documents ?? documents.length}</strong> 份资料</span>
            <span className="summary-divider" />
            <span><strong>{health?.chunks ?? '—'}</strong> 个文本块</span>
          </div>

          <section className="chunk-lab" aria-label="切分实验">
            <div className="chunk-lab-heading"><span className="section-label">切分实验</span><span className="chunk-lab-badge">学习工具</span></div>
            <p>比较不同策略如何把资料切成可检索片段。</p>
            <select aria-label="切分策略" disabled={chunkPreviewing} value={chunkStrategy} onChange={(event) => setChunkStrategy(event.target.value as ChunkPreview['strategy'])}>
              <option value="paragraph">段落感知</option>
              <option value="fixed">固定长度</option>
              <option value="markdown_heading">Markdown 标题</option>
            </select>
            <div className="chunk-parameters">
              <label>片段长度<input aria-label="片段长度" type="number" min={80} max={4000} step={1} disabled={chunkPreviewing} value={Number.isNaN(chunkMaxChars) ? '' : chunkMaxChars} onChange={(event) => setChunkMaxChars(event.target.valueAsNumber)} /></label>
              <label>重叠字符<input aria-label="重叠字符" type="number" min={0} max={Number.isFinite(chunkMaxChars) ? chunkMaxChars - 1 : 3999} step={1} disabled={chunkPreviewing} value={Number.isNaN(chunkOverlap) ? '' : chunkOverlap} onChange={(event) => setChunkOverlap(event.target.valueAsNumber)} /></label>
            </div>
            {!chunkParamsValid && <p role="status">长度须为 80–4000 的整数，重叠须为非负整数且小于长度。</p>}
            <input ref={chunkPreviewInput} className="visually-hidden" type="file" accept=".txt,.md,.pdf,.docx" onChange={(event) => void previewChunks(event.target.files?.[0])} aria-label="选择切分实验文件" />
            <button className="chunk-preview-button" onClick={() => chunkPreviewInput.current?.click()} disabled={chunkPreviewing || !chunkParamsValid}>{chunkPreviewing ? <LoaderCircle size={14} className="spin" /> : <FlaskConical size={14} />}{chunkPreviewing ? '正在预览…' : '选择文件预览'}</button>
            {chunkPreview && <div className="chunk-preview-result"><div className="chunk-preview-summary"><strong>{chunkPreview.filename}</strong><span>{chunkPreview.chunk_count} 个片段</span></div>{chunkPreview.chunks.slice(0, 3).map((chunk) => <article className="chunk-preview-card" key={chunk.index}><span>#{String(chunk.index + 1).padStart(2, '0')}</span><p>{chunk.text}</p></article>)}{chunkPreview.chunk_count > 3 && <small>仅展示前 3 个片段</small>}</div>}
          </section>

          <div className="section-row"><span className="section-label">资料文件</span><button className="text-action" onClick={() => fileInput.current?.click()}><Plus size={15} />添加</button></div>
          <input ref={fileInput} className="visually-hidden" type="file" accept=".txt,.md,.pdf,.docx" multiple onChange={handleFileChange} aria-label="上传学习资料" />

          {uploading && <div className="uploading-row"><LoaderCircle size={15} className="spin" />正在解析并建立索引…</div>}
          {documents.length === 0 && !uploading ? (
            <button className="upload-empty" onClick={() => fileInput.current?.click()}>
              <span className="upload-icon"><FileUp size={19} /></span>
              <strong>添加第一份资料</strong>
              <span>拖进文件，或点击这里选择</span>
              <small>PDF · DOCX · TXT · MD</small>
            </button>
          ) : (
            <div className="document-list">
              {documents.map((document) => (
                <div className="document-row" key={document.document_id}>
                  <FileMark filename={document.filename} />
                  <button className="document-main" onClick={() => { setActivePanel('chat'); questionInput.current?.focus(); }} title={`提问：${document.filename}`}>
                    <strong>{document.filename}</strong><span>{document.chunk_count} 个片段 · {formatSize(document.size_bytes)}</span>
                  </button>
                  <button className="icon-button delete-button" aria-label={`删除 ${document.filename}`} onClick={() => void deleteDocument(document)}><Trash2 size={15} /></button>
                </div>
              ))}
              <button className="add-another" onClick={() => fileInput.current?.click()}><Plus size={15} />添加更多资料</button>
            </div>
          )}

          <div className="library-bottom">
            <div className="index-card">
              <div className="index-card-heading"><span className={`index-icon${indexNeedsRebuild ? ' needs-rebuild' : ''}`}><Layers3 size={16} /></span><div><strong>{indexNeedsRebuild ? '索引需要更新' : '向量索引'}</strong><span>{health ? `${health.indexed_vectors} 条向量` : '等待 API 连接'}</span></div></div>
              {indexNeedsRebuild && <button className="rebuild-button" onClick={() => void rebuildIndex()} disabled={rebuilding}>{rebuilding ? <LoaderCircle size={14} className="spin" /> : <RefreshCw size={14} />}{rebuilding ? '正在重建…' : '重建索引'}</button>}
              {health?.embedding_fingerprint && <div className="model-note"><span className="model-led" />{health.embedding_fingerprint}</div>}
            </div>
            <div className="privacy-note"><span className="privacy-lock">◈</span> 本地优先 · 资料留在你的工作区</div>
          </div>
        </aside>

        <main className={`chat-panel mobile-${activePanel}`} aria-label="RAG 问答">
          <div className="chat-toolbar">
            <div className="breadcrumbs"><span>工作区</span><ChevronRight size={14} /><strong>知识问答</strong></div>
            <div className="chat-toolbar-actions"><span className="mode-badge"><Sparkles size={13} />RAG 模式</span><button className="icon-button" aria-label="刷新工作区" onClick={() => void refreshWorkspace()}><RefreshCw size={16} /></button><button className="icon-button" aria-label="新建对话" onClick={() => { setChat([]); setDraft(''); }}><Plus size={17} /></button></div>
          </div>

          <div className="chat-content">
            {serviceError && <div className="notice-banner" role="alert"><CircleHelp size={17} /><span>{serviceError}</span><button aria-label="关闭提示" onClick={() => setServiceError('')}><X size={15} /></button></div>}

            {chat.length === 0 ? (
              <div className="welcome-state">
                <div className="welcome-kicker"><span className="kicker-line" />YOUR PERSONAL RAG LAB<span className="kicker-line" /></div>
                <div className="welcome-emblem"><div className="emblem-ring emblem-ring-one" /><div className="emblem-ring emblem-ring-two" /><div className="emblem-core"><Sparkles size={25} /></div><span className="emblem-dot dot-one" /><span className="emblem-dot dot-two" /><span className="emblem-dot dot-three" /></div>
                <h2>让知识，<em>触手可及。</em></h2>
                <p className="welcome-description">向你的资料提问，跟着每一次检索，理解 RAG 是如何找到答案的。</p>
                <div className="welcome-instructions"><span className="step-number">01</span><span>导入学习资料，建立你的本地知识库</span><ArrowRight size={15} /><span className="step-number">02</span><span>提出问题，观察检索与回答</span></div>
                <div className="suggestion-heading"><span>试着问一个问题</span><span>基于示例资料</span></div>
                <div className="suggestion-list">{sampleQuestions.map((item, index) => <button key={item} className="suggestion-chip" onClick={() => void handleAsk(undefined, item)}><span className="suggestion-index">0{index + 1}</span>{item}<ArrowUpRight size={14} /></button>)}</div>
              </div>
            ) : (
              <div className="conversation-stack">
                {chat.slice(0, 6).map((entry) => (
                  <article className="conversation-entry" key={entry.id}>
                    <div className="question-row"><span className="question-avatar">你</span><div><span className="message-meta">你的问题 <span>·</span> {formatTime(entry.createdAt)}</span><p>{entry.question}</p></div></div>
                    <div className="answer-row"><span className="answer-avatar"><Sparkles size={16} /></span><div className="answer-body"><span className="message-meta"><strong>RAG 助手</strong><span>·</span>基于你的资料</span><p className="answer-text">{entry.result.answer}</p>
                      {entry.result.sources.length > 0 && <div className="citations-block"><div className="citations-heading"><span>参考来源</span><span>{entry.result.sources.length} 个片段</span></div>{entry.result.sources.map((source, index) => {
                        const isOpen = expandedSources.includes(`${entry.id}:${source.chunk_id}`);
                        return <div className={`citation-card${isOpen ? ' is-open' : ''}`} key={`${entry.id}:${source.chunk_id}`}><button onClick={() => toggleSource(`${entry.id}:${source.chunk_id}`)} aria-expanded={isOpen}><span className="citation-number">{String(index + 1).padStart(2, '0')}</span><FileMark filename={source.filename} /><span className="citation-file"><strong>{source.filename}</strong><small>{source.page_number ? `第 ${source.page_number} 页 · ` : ''}文本片段</small></span><span className="citation-score">{source.score == null ? 'SOURCE' : source.score.toFixed(3)}</span>{isOpen ? <ChevronDown size={15} /> : <ChevronRight size={15} />}</button>{isOpen && <p className="citation-text">{source.text}</p>}</div>;
                      })}</div>}
                    </div></div>
                  </article>
                ))}
                {isLoading && <div className="thinking-row"><span className="answer-avatar"><Sparkles size={16} /></span><div><span className="message-meta">正在检索你的资料</span><div className="thinking-indicator"><span /><span /><span /></div></div></div>}
              </div>
            )}
          </div>

          <div className="composer-wrap">
            {documents.length === 0 && <div className="composer-hint"><span className="hint-star">✳</span>先添加资料，再开始针对知识库提问 <button onClick={() => fileInput.current?.click()}>上传资料 <ArrowRight size={13} /></button></div>}
            <form className="composer" onSubmit={(event) => void handleAsk(event)}>
              <textarea ref={questionInput} aria-label="输入问题" placeholder="问问你资料里的内容…" value={draft} rows={2} onChange={(event) => setDraft(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); void handleAsk(); } }} />
              <div className="composer-footer"><div className="composer-context"><span className="context-dot" />{documents.length > 0 ? `${documents.length} 份资料已就绪` : '等待添加学习资料'}<span className="composer-shortcut">↵ 发送 · ⇧↵ 换行</span></div><button className="send-button" type="submit" aria-label="发送问题" disabled={!draft.trim() || isLoading}>{isLoading ? <LoaderCircle size={17} className="spin" /> : <Send size={16} />}<span>发送</span></button></div>
            </form>
            <div className="composer-disclaimer">回答由 AI 生成 · 请结合来源片段核实信息 <span>本地学习模式</span></div>
          </div>
        </main>

        <aside className={`inspect-panel panel-surface mobile-${activePanel}`} aria-label="RAG 检索流程检查">
          <div className="inspect-heading"><div><span className="eyebrow">UNDER THE HOOD</span><h2>检索链路</h2></div><button className="icon-button" aria-label="检索链路说明" title="沿着检索过程检查每一步产生的候选和排名"><CircleHelp size={16} /></button></div>
          <div className="pipeline-caption"><span className="pipeline-live"><span />{currentEntry ? '本次查询' : 'RAG PIPELINE'}</span><span className="pipeline-count">{currentEntry ? `${totalCandidates} 个候选` : '4 步检索'}</span></div>

          {!currentEntry ? (
            <div className="inspect-empty"><div className="pipeline-orbit"><span className="orbit-center"><Search size={19} /></span><span className="orbit-node orbit-node-one"><FileText size={12} /></span><span className="orbit-node orbit-node-two"><Layers3 size={12} /></span><span className="orbit-node orbit-node-three"><Sparkles size={12} /></span></div><strong>每个答案，都有迹可循</strong><p>提出一个问题，看看关键词与语义如何召回候选片段，再由 RRF 汇合、重排筛选。</p><div className="inspect-legend"><span><i className="legend-dot legend-violet" />召回</span><span><i className="legend-dot legend-amber" />融合</span><span><i className="legend-dot legend-green" />精排</span></div></div>
          ) : !debug ? (
            <div className="debug-unavailable"><CircleHelp size={20} /><strong>当前回答没有检索调试数据</strong><p>请确认 API 已启用阶段候选调试响应。</p></div>
          ) : (
            <div className="stage-list">{stageMeta.map((stage, index) => {
              const candidates = debug.stages[stage.id as keyof RetrievalDebug['stages']] ?? [];
              const skipped = stage.id === 'rerank' && !debug.rerank_enabled;
              const isOpen = expandedStages.includes(stage.id);
              return <section className={`stage-card stage-${stage.color}${skipped ? ' stage-skipped' : ''}${isOpen ? ' stage-open' : ''}`} key={stage.id}>
                <button className="stage-toggle" onClick={() => toggleStage(stage.id)} aria-expanded={isOpen} aria-label={`${stage.name} ${stage.tag}`}>
                  <span className="stage-index">0{index + 1}</span><span className="stage-rail"><i /></span><span className="stage-main"><span className="stage-title-line"><strong>{stage.name}</strong><span className="stage-tag">{stage.tag}</span></span><small>{skipped ? '当前未启用，沿用 RRF 排序' : stage.description}</small></span><span className="stage-count">{skipped ? '跳过' : candidates.length}<ChevronDown size={15} /></span>
                </button>
                {isOpen && <div className="candidate-list">{skipped ? <div className="stage-empty"><span className="skipped-mark"><ArrowDown size={15} /></span><span>没有配置重排模型。<br />最终引用沿用 RRF 的结果。</span></div> : candidates.length === 0 ? <div className="stage-empty"><span className="empty-rank">—</span><span>这一步没有召回候选。</span></div> : candidates.slice(0, 8).map((candidate) => <CandidateCard candidate={candidate} key={`${stage.id}:${candidate.chunk_id}`} />)}</div>}
              </section>;
            })}</div>
          )}

          {debug && <div className="pipeline-metrics" aria-label="检索耗时与候选统计"><div className="metrics-heading"><span>本次查询统计</span><strong>{timings.total.toFixed(1)} ms</strong></div><div className="metrics-grid"><span>BM25 <b>{timings.bm25.toFixed(1)} ms</b></span><span>向量 <b>{timings.vector.toFixed(1)} ms</b></span><span>RRF <b>{timings.rrf.toFixed(1)} ms</b></span><span>重排 <b>{debug.rerank_enabled ? `${timings.rerank.toFixed(1)} ms` : '未启用'}</b></span><span>生成 <b>{timings.generation.toFixed(1)} ms</b></span></div><small>候选：BM25 {candidateCounts.bm25} / 向量 {candidateCounts.vector} / RRF {candidateCounts.rrf} / 重排 {candidateCounts.rerank}，最终引用 {candidateCounts.final}</small></div>}

          <div className="inspect-footer"><div className="inspector-note-icon"><FlaskConical size={15} /></div><p><strong>为什么检查检索过程？</strong><br />RAG 会先找资料，再生成回答。每一步都能检查，可以更容易定位错误来自哪里。</p><button aria-label="查看学习路线" title="查看 README 中的 RAG 学习路线"><ArrowUpRight size={15} /></button></div>
        </aside>
      </div>
      <footer className="app-footer"><span>RAG STUDIO <i /> LEARNING EDITION</span><span><span className={`footer-status${health ? '' : ' offline'}`} />{health ? '本地知识库已同步' : '等待本地服务'} <span className="footer-separator">·</span> v0.1.0</span></footer>
    </div>
  );
}

function CandidateCard({ candidate }: { candidate: StageCandidate }) {
  const [expanded, setExpanded] = useState(false);
  const score = candidate.score == null ? '—' : candidate.score.toFixed(3);
  const preview = candidate.text.length > 112 ? `${candidate.text.slice(0, 112).trimEnd()}…` : candidate.text;
  return (
    <div className={`candidate-card${expanded ? ' candidate-expanded' : ''}`}>
      <button className="candidate-toggle" onClick={() => setExpanded((value) => !value)} aria-expanded={expanded}>
        <span className="candidate-rank">{String(candidate.rank).padStart(2, '0')}</span><span className="candidate-copy"><span className="candidate-source"><File size={12} />{candidate.filename}{candidate.page_number ? ` · p.${candidate.page_number}` : ''}</span><span className="candidate-preview">{expanded ? candidate.text : preview}</span></span><span className="candidate-score"><small>{candidate.score_label ?? 'SCORE'}</small><strong>{score}</strong></span>
      </button>
    </div>
  );
}

export default App;
