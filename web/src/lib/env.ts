/**
 * 运行时路径解析：库文件、产物目录、音轨缓存、外部命令。
 *
 * 优先级：环境变量 > 向上查找仓库根目录（config.yaml / pyproject.toml）下的 output/。
 * Astro 在服务端会注入 import.meta.env，node --test 下没有，所以两处都读。
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

function envVar(name: string): string | undefined {
  const fromImport = (import.meta as unknown as { env?: Record<string, string | undefined> }).env?.[name];
  const fromProcess = process.env[name];
  return (fromImport && fromImport.trim()) || (fromProcess && fromProcess.trim()) || undefined;
}

let repoRootCache: string | null = null;

/** 仓库根目录：从 cwd 向上找带 config.yaml / pyproject.toml 的目录。 */
export function repoRoot(): string {
  if (repoRootCache) return repoRootCache;
  let dir = process.cwd();
  for (let i = 0; i < 8; i += 1) {
    if (
      fs.existsSync(path.join(dir, 'config.yaml')) ||
      fs.existsSync(path.join(dir, 'pyproject.toml'))
    ) {
      repoRootCache = dir;
      return dir;
    }
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  repoRootCache = process.cwd();
  return repoRootCache;
}

/** SQLite 库文件绝对路径（可能不存在，用 dbExists() 判断）。 */
export function dbFile(): string {
  const explicit = envVar('SEMANTIC_VAULT_DB');
  if (explicit) return path.resolve(explicit);
  const out = envVar('SEMANTIC_VAULT_OUTPUT');
  if (out) return path.resolve(out, 'semantic_vault.db');
  return path.join(repoRoot(), 'output', 'semantic_vault.db');
}

export function dbExists(): boolean {
  try {
    return fs.statSync(dbFile()).isFile();
  } catch {
    return false;
  }
}

/** 产物目录（缩略图/缓存）；默认与库文件同目录。 */
export function outputDir(): string {
  const out = envVar('SEMANTIC_VAULT_OUTPUT');
  if (out) return path.resolve(out);
  return path.dirname(dbFile());
}

/** 视频 clip 抽音轨的缓存目录；首次访问时创建。 */
export function clipCacheDir(): string {
  const dir = path.join(outputDir(), 'clipcache');
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

/**
 * 库里的路径可能是相对路径（`output/thumbs/xxx.jpg`，分析时 cwd 在仓库根）。
 * 相对路径按仓库根解析，绝对路径原样返回。
 */
export function resolveStoredPath(stored: string): string {
  return path.isAbsolute(stored) ? stored : path.resolve(repoRoot(), stored);
}

export function ffmpegBin(): string {
  return envVar('SEMANTIC_VAULT_FFMPEG') || 'ffmpeg';
}

/** 预览切片的最大宽度（px）；0 表示保持源分辨率。 */
export function clipMaxWidth(): number {
  const raw = Number(envVar('SEMANTIC_VAULT_CLIP_WIDTH') ?? 1280);
  return Number.isFinite(raw) && raw > 0 ? Math.floor(raw) : 0;
}

function findOnPath(name: string): string | null {
  const entries = (process.env.PATH ?? '').split(path.delimiter);
  for (const dir of entries) {
    if (!dir) continue;
    const file = path.join(dir, name);
    try {
      fs.accessSync(file, fs.constants.X_OK);
      return file;
    } catch {
      /* 继续找 */
    }
  }
  return null;
}

/**
 * Python CLI 入口。优先显式环境变量，其次 PATH，最后探测常见的 conda/venv 位置。
 * 从 IDE/桌面启动 web 时 PATH 往往没有 conda 环境，这一步能省掉手工配置。
 */
export function pythonCliBin(): string {
  const explicit = envVar('SEMANTIC_VAULT_BIN');
  if (explicit) return explicit;

  const onPath = findOnPath('semantic-vault');
  if (onPath) return onPath;

  const candidates = [
    path.join(repoRoot(), '.venv', 'bin', 'semantic-vault'),
    process.env.CONDA_PREFIX
      ? path.join(process.env.CONDA_PREFIX, 'bin', 'semantic-vault')
      : '',
    path.join(os.homedir(), 'miniconda3', 'envs', 'semantic', 'bin', 'semantic-vault'),
    path.join(os.homedir(), 'anaconda3', 'envs', 'semantic', 'bin', 'semantic-vault'),
  ].filter(Boolean);
  for (const candidate of candidates) {
    try {
      fs.accessSync(candidate, fs.constants.X_OK);
      return candidate;
    } catch {
      /* 继续找 */
    }
  }
  return 'semantic-vault';
}
