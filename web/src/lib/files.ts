/**
 * 入库文件选择器的服务端目录浏览。
 *
 * 浏览器的 `<input type="file">` 出于安全不给绝对路径，而 `analyze` 需要绝对路径
 * （目录会被 CLI 递归展开），所以本地后台自己做一层目录列表 API：
 * 只列「子目录 + 媒体文件」，选中的绝对路径直接填进 analyze 的 inputs。
 *
 * 不做路径白名单：CLI 本身就能接收任意绝对路径，这里只负责规范化路径与给出
 * 可读的错误（不存在 / 不是目录 / 没有权限）。
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { outputDir, repoRoot } from './env.ts';

export type FsKind = 'dir' | 'video' | 'audio' | 'image';

export interface FsEntry {
  name: string;
  path: string;
  kind: FsKind;
  /** 文件字节数；目录为 null。 */
  size: number | null;
  /** 已格式化的大小，目录为空串。 */
  sizeLabel: string;
}

export interface FsRoot {
  label: string;
  path: string;
}

export interface FsListing {
  dir: string;
  parent: string | null;
  entries: FsEntry[];
  /** 命中条目超过上限时为 true（entries 只保留前 limit 个）。 */
  truncated: boolean;
  /** 同目录下被跳过的非媒体文件数（让用户知道不是目录空了）。 */
  skippedFiles: number;
}

const VIDEO_EXTS = new Set([
  '.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v', '.ts', '.flv', '.wmv', '.mpg', '.mpeg',
]);
const AUDIO_EXTS = new Set([
  '.mp3', '.wav', '.flac', '.m4a', '.aac', '.ogg', '.opus', '.aiff', '.aif', '.wma',
]);
const IMAGE_EXTS = new Set([
  '.jpg', '.jpeg', '.jfif', '.png', '.webp', '.avif', '.heic', '.heif',
  '.bmp', '.tif', '.tiff', '.gif',
]);

/** 与 `src/semantic_video/media.py` 的扩展名表保持一致；不认识的返回 null。 */
export function mediaKind(name: string): FsKind | null {
  const ext = path.extname(name).toLowerCase();
  if (VIDEO_EXTS.has(ext)) return 'video';
  if (AUDIO_EXTS.has(ext)) return 'audio';
  if (IMAGE_EXTS.has(ext)) return 'image';
  return null;
}

/** `~` 展开；相对路径按仓库根解析（与 /api/jobs 的入库路径解析一致）。 */
export function expandPath(input: string): string {
  const raw = (input ?? '').trim();
  if (!raw) return os.homedir();
  const home = os.homedir();
  const expanded =
    raw === '~' ? home : raw.startsWith('~/') ? path.join(home, raw.slice(2)) : raw;
  return path.resolve(path.isAbsolute(expanded) ? expanded : path.join(repoRoot(), expanded));
}

/** 常见起点；只返回真实存在的，避免界面上出现死链。 */
export function fsRoots(): FsRoot[] {
  const candidates: FsRoot[] = [
    { label: '主目录', path: os.homedir() },
    { label: '影片', path: path.join(os.homedir(), 'Movies') },
    { label: '下载', path: path.join(os.homedir(), 'Downloads') },
    { label: 'Volumes', path: '/Volumes' },
    { label: '仓库', path: repoRoot() },
    { label: '产物目录', path: outputDir() },
  ];
  return candidates.filter((root) => isDir(root.path));
}

function isDir(target: string): boolean {
  try {
    return fs.statSync(target).isDirectory();
  } catch {
    return false;
  }
}

function fsError(target: string, error: NodeJS.ErrnoException): Error {
  const code = error.code ?? '';
  if (code === 'ENOENT') return new Error(`目录不存在：${target}`);
  if (code === 'ENOTDIR') return new Error(`不是目录：${target}`);
  if (code === 'EACCES' || code === 'EPERM') return new Error(`没有权限读取：${target}`);
  return new Error(`无法读取目录：${target}（${error.message}）`);
}

export interface ListDirOptions {
  /** 单次最多返回多少条（默认 800，避免误进超大目录时 JSON 过大）。 */
  limit?: number;
  /** 是否显示点开头的隐藏项，默认关闭。 */
  showHidden?: boolean;
}

/**
 * 列出目录内容：子目录 + 媒体文件，目录在前、名称自然排序。
 * 传入文件路径时列它的父目录（用户在地址栏粘了一个文件，也能落位）。
 */
export function listDir(input: string, options: ListDirOptions = {}): FsListing {
  const limit = Math.max(1, Math.min(5000, Math.floor(options.limit ?? 800)));
  const showHidden = options.showHidden === true;
  let dir = expandPath(input);

  let stat: fs.Stats;
  try {
    stat = fs.statSync(dir);
  } catch (error) {
    throw fsError(dir, error as NodeJS.ErrnoException);
  }
  if (!stat.isDirectory()) dir = path.dirname(dir);

  let names: string[];
  try {
    names = fs.readdirSync(dir);
  } catch (error) {
    throw fsError(dir, error as NodeJS.ErrnoException);
  }

  const dirs: FsEntry[] = [];
  const files: FsEntry[] = [];
  let skippedFiles = 0;

  for (const name of names) {
    if (!showHidden && name.startsWith('.')) continue;
    const full = path.join(dir, name);
    let entryStat: fs.Stats;
    try {
      entryStat = fs.statSync(full);
    } catch {
      continue; // 断链的符号链接等
    }
    if (entryStat.isDirectory()) {
      dirs.push({ name, path: full, kind: 'dir', size: null, sizeLabel: '' });
      continue;
    }
    if (!entryStat.isFile()) continue;
    const kind = mediaKind(name);
    if (!kind) {
      skippedFiles += 1;
      continue;
    }
    files.push({ name, path: full, kind, size: entryStat.size, sizeLabel: humanSize(entryStat.size) });
  }

  const byName = (a: FsEntry, b: FsEntry) =>
    a.name.localeCompare(b.name, 'zh-Hans-CN', { numeric: true, sensitivity: 'base' });
  dirs.sort(byName);
  files.sort(byName);

  const all = [...dirs, ...files];
  const truncated = all.length > limit;
  const parent = path.dirname(dir);

  return {
    dir,
    parent: parent === dir ? null : parent,
    entries: truncated ? all.slice(0, limit) : all,
    truncated,
    skippedFiles,
  };
}

/** 字节数 → 人类可读（服务端算好，客户端不必再实现一遍）。 */
export function humanSize(bytes: number | null): string {
  if (bytes === null) return '';
  if (bytes < 1024) return `${bytes} B`;
  const units = ['KB', 'MB', 'GB', 'TB'];
  let value = bytes / 1024;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(value >= 10 || unit === 0 ? 0 : 1)} ${units[unit]}`;
}
