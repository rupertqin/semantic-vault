import { toast } from './shell.ts';

const root = document.querySelector<HTMLElement>('[data-jobs-root]');
const form = document.querySelector<HTMLFormElement>('[data-job-form]');

const STATUS_LABEL: Record<string, string> = {
  running: '进行中',
  done: '已完成',
  failed: '失败',
  canceled: '已取消',
  interrupted: '已中断',
};

function panelFor(kind: string): HTMLElement | null {
  return form?.querySelector<HTMLElement>(`[data-op-panel="${kind}"]`) ?? null;
}

function selectOp(kind: string): void {
  if (!form) return;
  const kindInput = form.querySelector<HTMLInputElement>('[name="kind"]');
  if (kindInput) kindInput.value = kind;
  form.dataset.op = kind;

  document.querySelectorAll<HTMLElement>('[data-op]').forEach((button) => {
    const on = button.dataset.op === kind;
    button.classList.toggle('is-on', on);
    button.setAttribute('aria-selected', on ? 'true' : 'false');
  });
  document.querySelectorAll<HTMLElement>('[data-op-panel]').forEach((panel) => {
    panel.hidden = panel.dataset.opPanel !== kind;
  });

  const hint = form.querySelector<HTMLElement>('[data-asset-hint]');
  if (hint) {
    if (kind === 'analyze') hint.textContent = '入库不需要选资产；填写路径或用「浏览文件」挑选。';
    else if (kind === 'gallery') hint.textContent = '素材页是全库操作，不需要选资产。';
    else if (kind === 'export' || kind === 'extract' || kind === 'delete') {
      hint.textContent = '这个操作必须选择一个资产。';
    } else hint.textContent = '留空表示全库；选中则只处理这一部片。';
  }
}

document.querySelectorAll<HTMLElement>('[data-op]').forEach((button) => {
  button.addEventListener('click', () => selectOp(button.dataset.op ?? 'analyze'));
});

if (form && root) selectOp(root.dataset.activeOp ?? 'analyze');

// 资产下拉的即时过滤（242 条量级，直接隐藏 option）
const assetSelect = form?.querySelector<HTMLSelectElement>('[data-asset-select]');
const assetFilter = form?.querySelector<HTMLInputElement>('[data-asset-filter]');
assetFilter?.addEventListener('input', () => {
  const query = assetFilter.value.trim().toLowerCase();
  if (!assetSelect) return;
  for (const option of Array.from(assetSelect.options)) {
    if (option.value === '0') continue;
    option.hidden = Boolean(query) && !option.text.toLowerCase().includes(query);
  }
});

function activeInput(name: string): HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement | null {
  const kind = form?.querySelector<HTMLInputElement>('[name="kind"]')?.value ?? '';
  return panelFor(kind)?.querySelector(`[name="${name}"]`) ?? null;
}

function bool(name: string): boolean {
  // 注意括号位置：Boolean(x)?.checked 是对布尔值取属性，恒为 undefined，
  // 所有勾选框都会静默失效。必须先取 .checked 再转布尔。
  return Boolean((activeInput(name) as HTMLInputElement | null)?.checked);
}

function value(name: string): string {
  return (activeInput(name) as HTMLInputElement | null)?.value?.trim() ?? '';
}

function count(name: string): number | undefined {
  const raw = value(name);
  if (!raw) return undefined;
  const n = Number(raw);
  return Number.isFinite(n) ? n : undefined;
}

function decimal(name: string): number | undefined {
  const raw = value(name);
  if (!raw) return undefined;
  const n = Number(raw);
  return Number.isFinite(n) ? n : undefined;
}

async function postJson(url: string, body?: unknown): Promise<Record<string, unknown>> {
  const response = await fetch(url, {
    method: 'POST',
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
    cache: 'no-store',
  });
  const data = (await response.json().catch(() => ({}))) as Record<string, unknown>;
  if (!response.ok) {
    const message = String(data.error ?? '请求失败');
    const hint = data.hint ? `：${String(data.hint)}` : '';
    throw new Error(message + hint);
  }
  return data;
}

function buildSpec(): Record<string, unknown> {
  const kind = form?.querySelector<HTMLInputElement>('[name="kind"]')?.value ?? 'analyze';
  const assetId = Number(form?.querySelector<HTMLSelectElement>('[name="assetId"]')?.value ?? 0) || undefined;
  const spec: Record<string, unknown> = { kind, assetId };

  if (kind === 'analyze') {
    const inputs = value('inputs')
      .split(/\n+/)
      .map((line) => line.trim())
      .filter(Boolean);
    if (!inputs.length) throw new Error('请填写要入库的文件或目录');
    spec.inputs = inputs;
    spec.resume = bool('resume');
    spec.noCaption = bool('noCaption');
    spec.noClap = bool('noClap');
    spec.extract = bool('extract');
    spec.jobs = count('jobs');
  } else if (kind === 'caption') {
    spec.limit = count('limit');
    spec.sample = count('sample');
    spec.redo = bool('redo');
  } else if (kind === 'ocr-facts') {
    spec.limit = count('limit');
    spec.jobs = count('jobs');
    spec.force = bool('force');
  } else if (kind === 'thumbs') {
    spec.force = bool('force');
  } else if (kind === 'export') {
    if (!assetId) throw new Error('请选择要导出的资产');
    spec.format = value('format') || 'csv';
    spec.tag = value('tag');
  } else if (kind === 'extract') {
    if (!assetId) throw new Error('请选择要切段的资产');
  } else if (kind === 'retag') {
    spec.minScore = decimal('minScore');
    spec.minMargin = decimal('minMargin');
    spec.refreshEmbeddings = bool('refreshEmbeddings');
    spec.dryRun = bool('dryRun');
  } else if (kind === 'delete') {
    if (!assetId) throw new Error('请选择要删除的资产');
    spec.assetIds = [assetId];
    spec.dryRun = bool('dryRun');
    // confirm 由提交前的确认弹框负责（见 confirmDelete），非 dry-run 时置 true。
    spec.confirm = false;
  }
  return spec;
}

/** 删除确认：优先用页面里的 <dialog>，不支持时退回 window.confirm。 */
async function confirmDelete(): Promise<boolean> {
  const selected = form?.querySelector<HTMLSelectElement>('[name="assetId"]')?.selectedOptions?.[0];
  const target = selected && selected.value !== '0' ? (selected.textContent ?? '').trim() : '未选择资产';

  const dialog = document.querySelector<HTMLDialogElement>('[data-delete-confirm]');
  if (!dialog || typeof dialog.showModal !== 'function') {
    return window.confirm(`确认删除「${target}」的库记录？\n\n源文件不会被修改，删除后可在任务记录里撤销。`);
  }

  const targetLabel = dialog.querySelector<HTMLElement>('[data-delete-target]');
  if (targetLabel) targetLabel.textContent = target;

  return new Promise<boolean>((resolve) => {
    dialog.addEventListener(
      'close',
      () => {
        resolve(dialog.returnValue === 'ok');
      },
      { once: true },
    );
    dialog.returnValue = '';
    dialog.showModal();
  });
}

form?.addEventListener('submit', async (event) => {
  event.preventDefault();
  const button = form.querySelector<HTMLButtonElement>('[data-job-start]');
  const before = button?.textContent ?? '开始任务';

  let spec: Record<string, unknown>;
  try {
    spec = buildSpec();
  } catch (error) {
    toast(error instanceof Error ? error.message : String(error), { kind: 'error', timeout: 5000 });
    return;
  }

  // 删除是不可逆的库操作（之后可在任务记录里撤销）：提交前先弹确认框。
  if (spec.kind === 'delete' && !spec.dryRun) {
    if (!(await confirmDelete())) return;
    spec.confirm = true;
  }

  if (button) {
    button.disabled = true;
    button.textContent = '启动中…';
  }
  try {
    await postJson('/api/jobs', spec);
    toast('任务已启动，进度会实时刷新', { kind: 'ok' });
    window.setTimeout(() => window.location.reload(), 400);
  } catch (error) {
    toast(error instanceof Error ? error.message : String(error), { kind: 'error', timeout: 5000 });
    if (button) {
      button.disabled = false;
      button.textContent = before;
    }
  }
});

// ---------------------------------------------------------------------------
// 运行中任务轮询
// ---------------------------------------------------------------------------

const card = document.querySelector<HTMLElement>('[data-job-id][data-status="running"]');

function updateCard(element: HTMLElement, job: Record<string, any>): void {
  element.dataset.status = String(job.status);
  const status = element.querySelector<HTMLElement>('[data-job-status]');
  if (status) {
    status.textContent = STATUS_LABEL[String(job.status)] ?? String(job.status);
    status.className = `job__status is-${String(job.status)}`;
  }
  const percent = job.progress?.percent;
  const barWrap = element.querySelector<HTMLElement>('.job__bar');
  const bar = element.querySelector<HTMLElement>('[data-job-bar]');
  barWrap?.classList.toggle('is-indeterminate', percent === null && job.status === 'running');
  if (bar) bar.style.width = typeof percent === 'number' ? `${Math.max(0, Math.min(100, percent))}%` : '35%';

  const message = element.querySelector<HTMLElement>('[data-job-message]');
  if (message) message.textContent = String(job.message ?? '');
  const percentText = element.querySelector<HTMLElement>('[data-job-percent]');
  if (percentText) percentText.textContent = typeof percent === 'number' ? `${percent.toFixed(0)}%` : '';

  const log = element.querySelector<HTMLElement>('[data-job-log]');
  if (log && typeof job.log === 'string') {
    const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 40;
    log.textContent = job.log;
    if (atBottom) log.scrollTop = log.scrollHeight;
  }
}

async function poll(): Promise<void> {
  if (!card) return;
  const id = card.dataset.jobId;
  if (!id) return;
  try {
    const response = await fetch(`/api/jobs/${id}`, { cache: 'no-store' });
    if (response.ok) {
      const data = (await response.json()) as { job?: Record<string, any> };
      if (data.job) {
        updateCard(card, data.job);
        if (data.job.status !== 'running') {
          window.setTimeout(() => window.location.reload(), 700);
          return;
        }
      }
    }
  } catch {
    /* 网络抖动时下一轮再试 */
  }
  window.setTimeout(poll, 1000);
}

if (card) window.setTimeout(poll, 900);

// ---------------------------------------------------------------------------
// 取消 / 撤销（document 级委托，任务卡片是服务端渲染的）
// ---------------------------------------------------------------------------

document.addEventListener('click', async (event) => {
  const target = event.target as HTMLElement;
  const cancel = target.closest<HTMLElement>('[data-job-cancel]');
  if (cancel) {
    const id = cancel.dataset.jobCancel;
    if (!id) return;
    cancel.setAttribute('disabled', 'disabled');
    try {
      await postJson(`/api/jobs/${id}/cancel`);
      toast('已请求取消，等进程退出', { kind: 'ok' });
      window.setTimeout(() => window.location.reload(), 1200);
    } catch (error) {
      cancel.removeAttribute('disabled');
      toast(error instanceof Error ? error.message : String(error), { kind: 'error' });
    }
    return;
  }

  const undo = target.closest<HTMLElement>('[data-job-undo]');
  if (undo) {
    const id = undo.dataset.jobUndo;
    if (!id) return;
    const ok = window.confirm(
      '撤销这个任务？\n\n入库会删掉本次新增的资产记录；删除会把刚移除的库记录写回。源文件不会被修改。',
    );
    if (!ok) return;
    undo.setAttribute('disabled', 'disabled');
    try {
      await postJson(`/api/jobs/${id}/undo`);
      toast('已撤销', { kind: 'ok' });
      window.setTimeout(() => window.location.reload(), 500);
    } catch (error) {
      undo.removeAttribute('disabled');
      toast(error instanceof Error ? error.message : String(error), { kind: 'error', timeout: 6000 });
    }
  }
});
