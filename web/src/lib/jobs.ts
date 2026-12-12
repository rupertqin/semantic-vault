import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { getDb } from './db.ts';
import { outputDir, pythonCliBin, repoRoot } from './env.ts';
import {
  type AssetSnapshot,
  restoreSnapshot,
  removeFiles,
  snapshotAssets,
  snapshotPath,
} from './trash.ts';

export type JobKind =
  | 'analyze'
  | 'caption'
  | 'retag'
  | 'ocr-facts'
  | 'thumbs'
  | 'gallery'
  | 'export'
  | 'extract'
  | 'delete';

export type JobStatus = 'running' | 'done' | 'failed' | 'canceled' | 'interrupted';

export interface JobSpec {
  kind: JobKind;
  label?: string;
  assetId?: number;
  assetIds?: number[];
  inputs?: string[];
  limit?: number;
  sample?: number;
  redo?: boolean;
  force?: boolean;
  resume?: boolean;
  noCaption?: boolean;
  noClap?: boolean;
  extract?: boolean;
  jobs?: number;
  format?: 'csv' | 'json';
  tag?: string;
  dryRun?: boolean;
  minScore?: number;
  minMargin?: number;
  refreshEmbeddings?: boolean;
}

export interface JobProgress {
  percent: number | null;
  label: string;
  done: number | null;
  total: number | null;
}

export interface JobArtifact {
  label: string;
  rel: string;
}

export interface JobRecord {
  id: string;
  kind: JobKind;
  title: string;
  status: JobStatus;
  createdAt: string;
  startedAt: string;
  finishedAt: string | null;
  params: JobSpec;
  progress: JobProgress;
  message: string;
  exitCode: number | null;
  artifacts: JobArtifact[];
  undoable: boolean;
  undone: boolean;
  createdAssetIds?: number[];
  errorHint?: string;
}

export interface JobView extends JobRecord {
  log: string;
  artifactUrls: { label: string; url: string }[];
}

export class JobError extends Error {
  status: number;
  hint?: string;

  constructor(status: number, message: string, hint?: string) {
    super(message);
    this.name = 'JobError';
    this.status = status;
    this.hint = hint;
  }
}

const MAX_LOG_TAIL = 24000;
const JOB_RETENTION = 80;

/** 任务产物与记录目录；不放在库里，避免 web 端偷偷改 schema。 */
export function jobsDir(): string {
  const dir = path.join(outputDir(), '.web_jobs');
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

function jobFile(id: string): string {
  return path.join(jobsDir(), `${id}.json`);
}

function logFile(id: string): string {
  return path.join(jobsDir(), `${id}.log`);
}

function writeJob(job: JobRecord): void {
  const file = jobFile(job.id);
  const tmp = `${file}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(job, null, 2));
  fs.renameSync(tmp, file);
}

function readJobFile(id: string): JobRecord | null {
  try {
    const raw = fs.readFileSync(jobFile(id), 'utf8');
    return JSON.parse(raw) as JobRecord;
  } catch {
    return null;
  }
}

function newId(): string {
  const stamp = new Date().toISOString().replace(/[-:T]/g, '').slice(0, 14);
  return `j${stamp}_${Math.random().toString(36).slice(2, 7)}`;
}

function now(): string {
  return new Date().toISOString();
}

function clampInt(value: unknown, fallback: number, min: number, max: number): number {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, Math.floor(n)));
}

// ---------------------------------------------------------------------------
// 命令行参数（纯函数，测试直接调）
// ---------------------------------------------------------------------------

export interface BuiltCommand {
  args: string[];
  title: string;
  undoable: boolean;
  needsSnapshot: boolean;
}

export function buildJobCommand(spec: JobSpec): BuiltCommand {
  const assetId = Number(spec.assetId) || 0;
  const label = (spec.label ?? '').trim();
  const assetText = label ? `${assetId} · ${label}` : String(assetId);
  const limit = clampInt(spec.limit, 0, 0, 1_000_000);
  const sample = clampInt(spec.sample, 0, 0, 1_000_000);
  const jobs = clampInt(spec.jobs, 0, 0, 32);

  switch (spec.kind) {
    case 'analyze': {
      const inputs = (spec.inputs ?? []).map((item) => String(item).trim()).filter(Boolean);
      if (!inputs.length) throw new JobError(400, '请填写要入库的文件或目录');
      const args = ['analyze', ...inputs];
      if (spec.resume) args.push('--resume');
      if (spec.noCaption) args.push('--no-caption');
      if (spec.noClap) args.push('--no-clap');
      if (spec.extract) args.push('--extract');
      if (jobs > 0) args.push('-j', String(jobs));
      return {
        args,
        title: `入库 ${inputs.length} 个路径`,
        undoable: true,
        needsSnapshot: false,
      };
    }
    case 'caption': {
      const args = ['caption'];
      if (assetId > 0) args.push(String(assetId));
      if (limit > 0) args.push('--limit', String(limit));
      if (sample > 0) args.push('--sample', String(sample));
      if (spec.redo) args.push('--redo');
      return {
        args,
        title: assetId > 0 ? `补描述 · ${assetText}` : '补描述 · 全库',
        undoable: false,
        needsSnapshot: false,
      };
    }
    case 'retag': {
      const args = ['retag'];
      if (assetId > 0) args.push(String(assetId));
      if (spec.dryRun) args.push('--dry-run');
      if (spec.refreshEmbeddings) args.push('--refresh-embeddings');
      if (Number.isFinite(Number(spec.minScore))) args.push('--min-score', String(spec.minScore));
      if (Number.isFinite(Number(spec.minMargin))) args.push('--min-margin', String(spec.minMargin));
      return {
        args,
        title: assetId > 0 ? `音频角色重算 · ${assetText}` : '音频角色重算 · 全库',
        undoable: false,
        needsSnapshot: false,
      };
    }
    case 'ocr-facts': {
      const args = ['ocr-facts'];
      if (assetId > 0) args.push(String(assetId));
      if (limit > 0) args.push('--limit', String(limit));
      if (spec.force) args.push('--force');
      if (jobs > 0) args.push('-j', String(jobs));
      return {
        args,
        title: assetId > 0 ? `画面回填 · ${assetText}` : '画面回填 · 全库',
        undoable: false,
        needsSnapshot: false,
      };
    }
    case 'thumbs': {
      const args = ['thumbs'];
      if (assetId > 0) args.push(String(assetId));
      if (spec.force) args.push('--force');
      return {
        args,
        title: assetId > 0 ? `缩略图 · ${assetText}` : '缩略图 · 全库',
        undoable: false,
        needsSnapshot: false,
      };
    }
    case 'gallery':
      return { args: ['gallery'], title: '生成静态素材页', undoable: false, needsSnapshot: false };
    case 'export': {
      if (!assetId) throw new JobError(400, '导出需要选择资产');
      const format = spec.format === 'json' ? 'json' : 'csv';
      const args = ['export', String(assetId), '--format', format];
      if ((spec.tag ?? '').trim()) args.push('--tag', String(spec.tag).trim());
      return {
        args,
        title: `导出 · ${assetText} · ${format.toUpperCase()}`,
        undoable: true,
        needsSnapshot: false,
      };
    }
    case 'extract': {
      if (!assetId) throw new JobError(400, '切段需要选择资产');
      return {
        args: ['extract', String(assetId)],
        title: `按单元切段 · ${assetText}`,
        undoable: false,
        needsSnapshot: false,
      };
    }
    case 'delete': {
      const ids = [...new Set((spec.assetIds?.length ? spec.assetIds : [assetId])
        .map((id) => Number(id))
        .filter((id) => Number.isInteger(id) && id > 0))];
      if (!ids.length) throw new JobError(400, '删除需要选择资产');
      const args = ['delete', ...ids.map(String), '-y'];
      if (spec.dryRun) args.push('--dry-run');
      return {
        args,
        title: `删除 ${ids.length} 个资产记录${spec.dryRun ? '（预览）' : ''}`,
        undoable: !spec.dryRun,
        needsSnapshot: !spec.dryRun,
      };
    }
    default:
      throw new JobError(400, '未知任务类型');
  }
}

// ---------------------------------------------------------------------------
// 进度解析
// ---------------------------------------------------------------------------

function stripLogPrefix(line: string): string {
  return line.replace(/^(?:DEBUG|INFO|WARNING|ERROR|CRITICAL) [^:]+: /, '').trim();
}

export class ProgressTracker {
  progress: JobProgress = { percent: null, label: '', done: null, total: null };
  artifacts: string[] = [];
  private filesDone = 0;
  private filesTotal = 0;

  observe(raw: string): boolean {
    const line = stripLogPrefix(raw);
    if (!line) return false;

    const file = /===== \[(\d+)\/(\d+)\] (.+) =====/.exec(line);
    if (file) {
      this.filesTotal = Number(file[2]);
      this.filesDone = Math.max(0, Number(file[1]) - 1);
      this.progress = {
        percent: this.filesTotal ? (this.filesDone / this.filesTotal) * 100 : null,
        label: `[${file[1]}/${file[2]}] ${file[3]}`,
        done: this.filesDone,
        total: this.filesTotal,
      };
      return true;
    }

    const unit = /单元 (\d+)\/(\d+) \((\d+)%\)/.exec(line);
    if (unit) {
      const done = Number(unit[1]);
      const total = Number(unit[2]);
      const percent = this.filesTotal > 1 && total > 0
        ? ((this.filesDone + done / total) / this.filesTotal) * 100
        : Number(unit[3]);
      this.progress = { percent, label: `单元 ${done}/${total}`, done, total };
      return true;
    }

    const caption = /(补描述|重跑描述) (\d+)\/(\d+) \((\d+)%\)/.exec(line);
    if (caption) {
      this.progress = {
        percent: Number(caption[4]),
        label: `${caption[1]} ${caption[2]}/${caption[3]}`,
        done: Number(caption[2]),
        total: Number(caption[3]),
      };
      return true;
    }

    const backfill = /回填 .*?: (\d+)\/(\d+) \(/.exec(line);
    if (backfill) {
      const done = Number(backfill[1]);
      const total = Number(backfill[2]);
      this.progress = {
        percent: total ? (done / total) * 100 : null,
        label: `画面回填 ${done}/${total}`,
        done,
        total,
      };
      return true;
    }

    const thumbs = /缩略图进度: (\d+)/.exec(line);
    if (thumbs) {
      this.progress = {
        percent: null,
        label: `已生成 ${thumbs[1]} 张缩略图`,
        done: Number(thumbs[1]),
        total: null,
      };
      return true;
    }

    const exported = /已导出 .*?到 (.+)$/.exec(line);
    if (exported) {
      this.artifacts.push(exported[1].trim());
      this.progress = { ...this.progress, label: `已导出 ${exported[1].trim()}` };
      return true;
    }

    const singleExport = /已导出 (.+)$/.exec(line);
    if (singleExport) {
      this.artifacts.push(singleExport[1].trim());
      this.progress = { ...this.progress, label: `已导出 ${singleExport[1].trim()}` };
      return true;
    }

    const gallery = /素材页已生成: (.+)$/.exec(line);
    if (gallery) {
      this.artifacts.push(gallery[1].trim());
      this.progress = { ...this.progress, label: '素材页已生成' };
      return true;
    }

    if (/^(ERROR|CRITICAL)|Traceback|失败/.test(line)) {
      this.progress = { ...this.progress, label: line.slice(0, 180) };
      return true;
    }
    return false;
  }
}

// ---------------------------------------------------------------------------
// 子进程与落盘
// ---------------------------------------------------------------------------

interface ActiveJob {
  child: ReturnType<typeof spawn>;
  canceled: boolean;
}

const active = new Map<string, ActiveJob>();

export function runningJobCount(): number {
  return active.size;
}

function appendLog(id: string, text: string): void {
  try {
    fs.appendFileSync(logFile(id), text.endsWith('\n') ? text : `${text}\n`);
  } catch {
    /* 日志写失败不影响任务 */
  }
}

function readLogTail(id: string): string {
  try {
    const raw = fs.readFileSync(logFile(id), 'utf8');
    return raw.length > MAX_LOG_TAIL ? raw.slice(-MAX_LOG_TAIL) : raw;
  } catch {
    return '';
  }
}

function outputRelative(file: string): string | null {
  const root = outputDir();
  // CLI 以仓库根为 cwd，日志里的 output/... 是相对仓库根，不是相对 web 进程
  const abs = path.isAbsolute(file) ? file : path.resolve(repoRoot(), file);
  const rel = path.relative(root, abs);
  if (!rel || rel.startsWith('..') || path.isAbsolute(rel)) return null;
  return rel.split(path.sep).join('/');
}

function viewOf(job: JobRecord): JobView {
  return {
    ...job,
    log: readLogTail(job.id),
    artifactUrls: job.artifacts
      .filter((item) => item.rel)
      .map((item) => ({
        label: item.label,
        url: `/media/output/${item.rel.split('/').map(encodeURIComponent).join('/')}`,
      })),
  };
}

function markInterrupted(job: JobRecord): JobRecord {
  if (job.status !== 'running' || active.has(job.id)) return job;
  job.status = 'interrupted';
  job.finishedAt = job.finishedAt ?? now();
  job.message = '服务重启过，任务已中断；可重新执行';
  writeJob(job);
  return job;
}

export function getJob(id: string): JobView | null {
  const job = readJobFile(id);
  if (!job) return null;
  return viewOf(markInterrupted(job));
}

export function listJobs(limit = 40): JobView[] {
  let names: string[] = [];
  try {
    names = fs
      .readdirSync(jobsDir())
      .filter((name) => /^j[0-9a-z_]+\.json$/i.test(name));
  } catch {
    return [];
  }
  return names
    .map((name) => readJobFile(name.slice(0, -5)))
    .filter((job): job is JobRecord => job !== null)
    .map(markInterrupted)
    .sort((a, b) => b.createdAt.localeCompare(a.createdAt))
    .slice(0, limit)
    .map(viewOf);
}

function assetIdSet(): Set<number> {
  try {
    const rows = getDb().prepare('SELECT id FROM assets').all() as { id: number }[];
    return new Set(rows.map((row) => Number(row.id)));
  } catch {
    return new Set();
  }
}

function finalizeArtifacts(job: JobRecord, tracker: ProgressTracker): void {
  const seen = new Set<string>();
  const artifacts: JobArtifact[] = [];
  for (const file of tracker.artifacts) {
    const rel = outputRelative(file);
    if (!rel || seen.has(rel)) continue;
    seen.add(rel);
    artifacts.push({ label: path.basename(file), rel });
  }

  if (job.kind === 'gallery' && !artifacts.length) {
    const rel = outputRelative(path.join(outputDir(), 'gallery.html'));
    if (rel) artifacts.push({ label: 'gallery.html', rel });
  }
  if (job.kind === 'extract' && artifacts.length) {
    // 切段会逐条打印；只保留目录入口，避免列表里塞几百个文件
    const dirRel = artifacts[0].rel.includes('/')
      ? artifacts[0].rel.slice(0, artifacts[0].rel.lastIndexOf('/'))
      : '';
    if (dirRel) {
      artifacts.length = 0;
      artifacts.push({ label: '切片目录', rel: `${dirRel}/` });
    }
  }
  job.artifacts = artifacts;
}

interface StartContext {
  beforeAssetIds: Set<number>;
  snapshot: AssetSnapshot | null;
}

function startContext(spec: JobSpec, built: BuiltCommand): StartContext {
  let snapshot: AssetSnapshot | null = null;
  if (built.needsSnapshot) {
    const ids = spec.assetIds?.length ? spec.assetIds : spec.assetId ? [spec.assetId] : [];
    snapshot = snapshotAssets(ids);
  }
  return {
    beforeAssetIds: spec.kind === 'analyze' ? assetIdSet() : new Set(),
    snapshot,
  };
}

/** 启动任务。同一时间只允许一个写任务，避免两个 analyze 互相 prune 单元。 */
export function startJob(spec: JobSpec): JobView {
  if (active.size > 0) {
    throw new JobError(409, '已有任务在运行', '等当前任务结束或先取消，再启动新任务。');
  }
  const built = buildJobCommand(spec);
  const context = startContext(spec, built);
  const id = newId();
  const job: JobRecord = {
    id,
    kind: spec.kind,
    title: built.title,
    status: 'running',
    createdAt: now(),
    startedAt: now(),
    finishedAt: null,
    params: spec,
    progress: { percent: null, label: '正在启动…', done: null, total: null },
    message: '正在启动…',
    exitCode: null,
    artifacts: [],
    undoable: false,
    undone: false,
  };
  fs.writeFileSync(logFile(id), '');
  writeJob(job);

  if (context.snapshot) {
    fs.writeFileSync(
      snapshotPath(jobsDir(), id),
      JSON.stringify(context.snapshot),
      'utf8',
    );
  }

  const child = spawn(pythonCliBin(), built.args, {
    cwd: repoRoot(),
    env: { ...process.env, PYTHONUNBUFFERED: '1' },
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  const tracker = new ProgressTracker();
  let persistTimer: NodeJS.Timeout | null = null;
  const schedulePersist = () => {
    if (persistTimer) return;
    persistTimer = setTimeout(() => {
      persistTimer = null;
      writeJob(job);
    }, 300);
    persistTimer.unref?.();
  };

  const consume = (chunk: Buffer) => {
    const text = chunk.toString('utf8');
    appendLog(id, text);
    for (const line of text.split(/\r?\n/)) {
      if (!line.trim()) continue;
      if (tracker.observe(line)) {
        job.progress = tracker.progress;
        job.message = tracker.progress.label;
        schedulePersist();
      }
    }
  };

  child.stdout?.on('data', consume);
  child.stderr?.on('data', consume);

  active.set(id, { child, canceled: false });

  let spawnError: NodeJS.ErrnoException | null = null;
  child.on('error', (error) => {
    spawnError = error as NodeJS.ErrnoException;
    active.delete(id);
    if (persistTimer) clearTimeout(persistTimer);
    job.status = 'failed';
    job.finishedAt = now();
    job.message = spawnError.code === 'ENOENT' ? '找不到 semantic-vault 命令' : error.message;
    job.errorHint = spawnError.code === 'ENOENT'
      ? '用 SEMANTIC_VAULT_BIN 指向 conda 环境里的 semantic-vault，或把该环境加入 PATH。'
      : undefined;
    writeJob(job);
  });

  child.on('close', (code, signal) => {
    const state = active.get(id);
    active.delete(id);
    if (persistTimer) clearTimeout(persistTimer);
    job.exitCode = typeof code === 'number' ? code : null;

    if (spawnError) {
      // spawn 失败时 close 也会来，别用 -2 覆盖上面更清楚的 ENOENT 提示
      finalizeArtifacts(job, tracker);
      writeJob(job);
      return;
    }

    if (state?.canceled || signal === 'SIGINT' || signal === 'SIGTERM') {
      job.status = 'canceled';
      job.message = '任务已取消';
    } else if (code === 0) {
      job.status = 'done';
      job.message = '任务完成';
      job.progress = { ...job.progress, percent: 100 };
    } else {
      job.status = 'failed';
      job.message = `任务失败（退出码 ${code ?? '未知'}）`;
    }
    job.finishedAt = now();

    finalizeArtifacts(job, tracker);

    if (job.kind === 'analyze') {
      const after = assetIdSet();
      const created = [...after].filter((assetId) => !context.beforeAssetIds.has(assetId));
      job.createdAssetIds = created;
      job.undoable = created.length > 0;
    } else if (job.kind === 'delete') {
      job.undoable = job.status === 'done' && !job.params.dryRun;
    } else if (job.kind === 'export') {
      job.undoable = job.status === 'done' && job.artifacts.length > 0;
    } else {
      job.undoable = false;
    }

    writeJob(job);
  });

  return viewOf(job);
}

export function cancelJob(id: string): JobView {
  const state = active.get(id);
  if (!state) throw new JobError(409, '任务不在运行中');
  state.canceled = true;
  state.child.kill('SIGINT');
  const timer = setTimeout(() => {
    try {
      state.child.kill('SIGKILL');
    } catch {
      /* 已退出 */
    }
  }, 5000);
  timer.unref?.();
  const job = readJobFile(id);
  if (!job) throw new JobError(404, '任务不存在');
  job.message = '正在取消…';
  writeJob(job);
  return viewOf(job);
}

function runOnce(args: string[], timeoutMs = 120000): Promise<{ code: number | null; output: string }> {
  return new Promise((resolve, reject) => {
    const child = spawn(pythonCliBin(), args, {
      cwd: repoRoot(),
      env: { ...process.env, PYTHONUNBUFFERED: '1' },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let output = '';
    const timer = setTimeout(() => {
      try {
        child.kill('SIGKILL');
      } catch {
        /* 已退出 */
      }
    }, timeoutMs);
    child.stdout?.on('data', (chunk) => { output += chunk.toString('utf8'); });
    child.stderr?.on('data', (chunk) => { output += chunk.toString('utf8'); });
    child.on('error', (error) => {
      clearTimeout(timer);
      reject(new JobError(501, '无法执行 semantic-vault', error.message));
    });
    child.on('close', (code) => {
      clearTimeout(timer);
      resolve({ code, output });
    });
  });
}

/** 撤销：入库=删掉本次新增资产；删除=写回快照；导出=删掉导出文件。 */
export async function undoJob(id: string): Promise<JobView> {
  const job = readJobFile(id);
  if (!job) throw new JobError(404, '任务不存在');
  if (job.status === 'running') throw new JobError(409, '任务仍在运行');
  if (job.undone) throw new JobError(409, '该任务已经撤销过');
  if (!job.undoable) throw new JobError(400, '该任务不支持撤销', '补描述/回填/缩略图等可重跑覆盖，不需要撤销。');

  if (job.kind === 'analyze') {
    const ids = job.createdAssetIds ?? [];
    if (!ids.length) throw new JobError(409, '没有可撤销的新增资产');
    const result = await runOnce(['delete', ...ids.map(String), '-y']);
    if (result.code !== 0) {
      throw new JobError(500, '撤销入库失败', result.output.slice(-500));
    }
  } else if (job.kind === 'delete') {
    let snapshot: AssetSnapshot;
    try {
      snapshot = JSON.parse(
        fs.readFileSync(snapshotPath(jobsDir(), id), 'utf8'),
      ) as AssetSnapshot;
    } catch {
      throw new JobError(409, '找不到删除快照，无法撤销');
    }
    restoreSnapshot(snapshot);
  } else if (job.kind === 'export') {
    if (!job.artifacts.length) throw new JobError(409, '没有可删除的导出文件');
    const files = job.artifacts.map((item) => path.join(outputDir(), item.rel));
    removeFiles(files);
  } else {
    throw new JobError(400, '该任务不支持撤销');
  }

  job.undone = true;
  job.message = '已撤销';
  writeJob(job);
  return viewOf(job);
}

/** 清理过老的任务记录文件（保留最近 N 个）。 */
export function pruneJobs(): void {
  const jobs = listJobs(JOB_RETENTION + 20);
  for (const job of jobs.slice(JOB_RETENTION)) {
    try {
      fs.rmSync(jobFile(job.id), { force: true });
      fs.rmSync(logFile(job.id), { force: true });
      fs.rmSync(snapshotPath(jobsDir(), job.id), { force: true });
    } catch {
      /* 忽略 */
    }
  }
}
