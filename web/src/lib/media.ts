/**
 * 媒体服务：Range 分块、缓存头、按需抽音轨。
 *
 * 安全：所有路径都来自数据库记录，这里只做 realpath 校验，
 * 从不接受请求里的原始路径（杜绝目录穿越）。
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawn, spawnSync } from 'node:child_process';
import { Readable } from 'node:stream';
import { clipCacheDir, clipMaxWidth, ffmpegBin, resolveStoredPath } from './env.ts';

const MIME: Record<string, string> = {
  '.mp4': 'video/mp4',
  '.m4v': 'video/mp4',
  '.mov': 'video/quicktime',
  '.mkv': 'video/x-matroska',
  '.webm': 'video/webm',
  '.avi': 'video/x-msvideo',
  '.mp3': 'audio/mpeg',
  '.m4a': 'audio/mp4',
  '.aac': 'audio/aac',
  '.wav': 'audio/wav',
  '.flac': 'audio/flac',
  '.ogg': 'audio/ogg',
  '.oga': 'audio/ogg',
  '.opus': 'audio/opus',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.webp': 'image/webp',
  '.avif': 'image/avif',
  '.heic': 'image/heic',
  '.heif': 'image/heif',
  '.gif': 'image/gif',
  '.bmp': 'image/bmp',
  '.tif': 'image/tiff',
  '.tiff': 'image/tiff',
  '.html': 'text/html; charset=utf-8',
  '.csv': 'text/csv; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
};

export function mimeFor(file: string): string {
  return MIME[path.extname(file).toLowerCase()] ?? 'application/octet-stream';
}

export type RangeResult = { start: number; end: number } | 'invalid' | null;

/**
 * 解析单段 Range 头。
 * - 无头 / 空串 -> null（返回全量 200）
 * - 多段、语法错误、起点越界 -> 'invalid'（返回 416）
 */
export function parseRange(header: string | null, size: number): RangeResult {
  if (!header) return null;
  const value = header.trim();
  if (!value) return null;
  if (!/^bytes=/i.test(value)) return 'invalid';
  const spec = value.slice(value.indexOf('=') + 1).trim();
  if (!spec || spec.includes(',')) return 'invalid';
  const match = /^(\d*)-(\d*)$/.exec(spec);
  if (!match) return 'invalid';
  const [, rawStart, rawEnd] = match;
  if (!rawStart && !rawEnd) return 'invalid';

  if (!rawStart) {
    // 后缀区间：bytes=-N（最后 N 字节）
    const suffix = Number(rawEnd);
    if (!Number.isFinite(suffix) || suffix <= 0) return 'invalid';
    if (size === 0) return 'invalid';
    return { start: Math.max(0, size - suffix), end: size - 1 };
  }

  const start = Number(rawStart);
  if (!Number.isFinite(start) || start < 0) return 'invalid';
  if (start >= size) return 'invalid';
  const end = rawEnd ? Math.min(Number(rawEnd), size - 1) : size - 1;
  if (!Number.isFinite(end) || end < start) return 'invalid';
  return { start, end };
}

function jsonError(status: number, message: string, hint?: string): Response {
  return new Response(JSON.stringify(hint ? { error: message, hint } : { error: message }), {
    status,
    headers: { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' },
  });
}

export { jsonError };

/** 把库里记录的路径解析成真实可读文件；不存在/越界都返回 null。 */
export function resolveMediaFile(storedPath: string | null | undefined): string | null {
  if (!storedPath) return null;
  const resolved = resolveStoredPath(storedPath);
  try {
    const real = fs.realpathSync(resolved);
    const stat = fs.statSync(real);
    return stat.isFile() ? real : null;
  } catch {
    return null;
  }
}

export interface StreamOptions {
  cacheControl?: string;
  /** 允许的条件请求（缩略图用） */
  etag?: string;
  contentType?: string;
}

/** 文件流响应：支持 Range / 206 / If-None-Match。 */
export function streamFile(
  file: string,
  request: Request,
  options: StreamOptions = {},
): Response {
  let stat: fs.Stats;
  try {
    stat = fs.statSync(file);
  } catch {
    return jsonError(404, '文件已不存在', '外接盘可能被拔出，或文件已被移动。');
  }

  const size = stat.size;
  const etag = options.etag ?? `"${size.toString(16)}-${Math.floor(stat.mtimeMs).toString(16)}"`;
  const contentType = options.contentType ?? mimeFor(file);
  const cacheControl = options.cacheControl ?? 'private, max-age=0, must-revalidate';

  const headers: Record<string, string> = {
    'Content-Type': contentType,
    'Accept-Ranges': 'bytes',
    'Cache-Control': cacheControl,
    ETag: etag,
    'Last-Modified': stat.mtime.toUTCString(),
  };

  if (request.headers.get('if-none-match') === etag) {
    return new Response(null, { status: 304, headers });
  }

  const parsed = parseRange(request.headers.get('range'), size);
  if (parsed === 'invalid') {
    return new Response(null, {
      status: 416,
      headers: { ...headers, 'Content-Range': `bytes */${size}`, 'Content-Length': '0' },
    });
  }

  if (size === 0) {
    return new Response(null, { status: 200, headers: { ...headers, 'Content-Length': '0' } });
  }

  const start = parsed ? parsed.start : 0;
  const end = parsed ? parsed.end : size - 1;
  headers['Content-Length'] = String(end - start + 1);
  if (parsed) headers['Content-Range'] = `bytes ${start}-${end}/${size}`;

  const stream = Readable.toWeb(
    fs.createReadStream(file, { start, end }),
  ) as unknown as ReadableStream;

  return new Response(stream, { status: parsed ? 206 : 200, headers });
}

let ffmpegChecked = false;
let ffmpegOk = false;

export function ffmpegAvailable(): boolean {
  if (ffmpegChecked) return ffmpegOk;
  ffmpegChecked = true;
  try {
    const result = spawnSync(ffmpegBin(), ['-version'], { timeout: 8000, stdio: 'ignore' });
    ffmpegOk = result.status === 0;
  } catch {
    ffmpegOk = false;
  }
  return ffmpegOk;
}

let hwaccelChecked = false;
let hwaccelOk = false;

/** macOS 上有 VideoToolbox 时优先硬解硬编，10bit HEVC 的预览切片能快 3 倍左右。 */
function videotoolboxAvailable(): boolean {
  if (hwaccelChecked) return hwaccelOk;
  hwaccelChecked = true;
  try {
    const result = spawnSync(ffmpegBin(), ['-hide_banner', '-hwaccels'], {
      timeout: 8000,
      encoding: 'utf8',
    });
    hwaccelOk = result.status === 0 && /videotoolbox/i.test(result.stdout);
  } catch {
    hwaccelOk = false;
  }
  return hwaccelOk;
}

/** 测试用：重置 ffmpeg 探测缓存。 */
export function resetFfmpegProbe(): void {
  ffmpegChecked = false;
  ffmpegOk = false;
  hwaccelChecked = false;
  hwaccelOk = false;
}

export interface ClipAudioResult {
  file: string | null;
  reason?: 'no_ffmpeg' | 'failed';
}

const MAX_FFMPEG_JOBS = 3;
let activeJobs = 0;
const waiters: (() => void)[] = [];

/** 限制同时跑的 ffmpeg 数量：缩略图会并发拉取，不能把磁盘打满。 */
async function withSlot<T>(fn: () => Promise<T>): Promise<T> {
  if (activeJobs >= MAX_FFMPEG_JOBS) {
    await new Promise<void>((resolve) => waiters.push(resolve));
  }
  activeJobs += 1;
  try {
    return await fn();
  } finally {
    activeJobs -= 1;
    waiters.shift()?.();
  }
}

function runFfmpeg(args: string[], timeoutMs = 45000): Promise<boolean> {
  return withSlot(
    () =>
      new Promise<boolean>((resolve) => {
        const child = spawn(ffmpegBin(), args, { stdio: 'ignore' });
        const timer = setTimeout(() => {
          child.kill('SIGKILL');
          resolve(false);
        }, timeoutMs);
        child.on('error', () => {
          clearTimeout(timer);
          resolve(false);
        });
        child.on('exit', (code) => {
          clearTimeout(timer);
          resolve(code === 0);
        });
      }),
  );
}

/**
 * 单元没有落库缩略图时的兜底：
 * 视频取片段中点帧、音频画真实波形，都缓存到 output/clipcache（派生数据，不写库）。
 */
export async function ensureFallbackThumb(
  unit: { id: number; asset_kind: string; start_time: number | null; end_time: number | null; duration: number | null },
  sourceFile: string,
): Promise<string | null> {
  if (unit.asset_kind !== 'video' && unit.asset_kind !== 'audio') return null;
  const ext = unit.asset_kind === 'audio' ? 'png' : 'jpg';
  const cache = path.join(clipCacheDir(), `thumb-u${unit.id}.${ext}`);

  try {
    const cached = fs.statSync(cache);
    const source = fs.statSync(sourceFile);
    if (cached.size > 0 && cached.mtimeMs >= source.mtimeMs) return cache;
  } catch {
    /* 未命中缓存 */
  }

  if (!ffmpegAvailable()) return null;

  const start = unit.start_time ?? 0;
  const duration = unit.duration ?? (unit.end_time !== null ? unit.end_time - start : null);

  const args =
    unit.asset_kind === 'audio'
      ? [
          '-hide_banner', '-loglevel', 'error', '-y',
          '-ss', start.toFixed(3),
          '-t', (duration ?? 0).toFixed(3),
          '-i', sourceFile,
          '-filter_complex', 'showwavespic=s=320x128:colors=#6c8cff',
          '-frames:v', '1',
          cache,
        ]
      : [
          '-hide_banner', '-loglevel', 'error', '-y',
          '-ss', (start + (duration ?? 0) / 2).toFixed(3),
          '-i', sourceFile,
          '-frames:v', '1',
          '-vf', 'scale=320:-2',
          '-q:v', '4',
          cache,
        ];

  if (unit.asset_kind === 'audio' && (duration === null || duration <= 0)) {
    // 无时间轴/时长为 0 时画整首
    args.splice(args.indexOf('-t'), 2);
  }

  const ok = await runFfmpeg(args);
  if (!ok) {
    try {
      fs.rmSync(cache, { force: true });
    } catch {
      /* 忽略 */
    }
    return null;
  }
  return fs.existsSync(cache) ? cache : null;
}

export interface ClipAudioResult {
  file: string | null;
  reason?: 'no_ffmpeg' | 'failed';
}

export interface ClipVideoResult {
  file: string | null;
  reason?: 'no_ffmpeg' | 'failed';
}

/** 缓存命中：存在、非空、且不比源文件旧。 */
function isFreshCache(cache: string, sourceFile: string): boolean {
  try {
    const cached = fs.statSync(cache);
    const source = fs.statSync(sourceFile);
    return cached.size > 0 && cached.mtimeMs >= source.mtimeMs;
  } catch {
    return false;
  }
}

function dropFile(file: string): void {
  try {
    fs.rmSync(file, { force: true });
  } catch {
    /* 清理失败不影响结果 */
  }
}

const videoJobs = new Map<string, Promise<ClipVideoResult>>();
const audioJobs = new Map<string, Promise<ClipAudioResult>>();

/**
 * 视频单元 -> 可独立播放的 mp4 片段（缓存到 output/clipcache/v{id}-{start}-{end}.mp4）。
 *
 * 直接播整片时，MKV/H.265 常常无法解码，且 seek 到片段起点要等索引与缓冲；
 * 这里用 ffmpeg 裁出该单元并转成 H.264/AAC（默认缩到 1280 宽），首次生成几秒，
 * 之后命中缓存秒开，播放器里也只有当前片段。
 */
export function ensureClipVideo(
  unit: {
    id: number;
    start_time: number | null;
    end_time: number | null;
    duration: number | null;
    asset_width: number;
  },
  sourceFile: string,
): Promise<ClipVideoResult> {
  const start = unit.start_time ?? 0;
  const duration = unit.duration ?? (unit.end_time !== null ? unit.end_time - start : null);
  if (duration === null || duration <= 0.05) {
    return Promise.resolve({ file: null, reason: 'failed' });
  }

  const from = Math.round(start * 1000);
  const to = Math.round((start + duration) * 1000);
  const cache = path.join(clipCacheDir(), `v${unit.id}-${from}-${to}.mp4`);
  if (isFreshCache(cache, sourceFile)) return Promise.resolve({ file: cache });

  if (!ffmpegAvailable()) return Promise.resolve({ file: null, reason: 'no_ffmpeg' });

  const running = videoJobs.get(cache);
  if (running) return running;

  const head = ['-hide_banner', '-loglevel', 'error', '-y'];
  // 输入 seek：快；默认 accurate_seek 会解码丢弃到精确起点
  const input = ['-ss', start.toFixed(3), '-i', sourceFile];
  const clipWindow = [
    '-t',
    duration.toFixed(3),
    '-map',
    '0:v:0',
    '-map',
    '0:a:0?',
    '-sn',
    '-dn',
  ];
  const filters: string[] = [];
  const maxWidth = clipMaxWidth();
  if (maxWidth > 0 && unit.asset_width > maxWidth) {
    filters.push('-vf', `scale=${maxWidth}:-2`);
  }
  const tail = ['-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', cache];

  const software = [
    ...head,
    ...input,
    ...clipWindow,
    ...filters,
    '-c:v',
    'libx264',
    '-preset',
    'veryfast',
    '-crf',
    '24',
    '-pix_fmt',
    'yuv420p',
    ...tail,
  ];
  // 硬解硬编的码率给足一点，避免快速运动画面糊掉
  const hardware = [
    ...head,
    '-hwaccel',
    'videotoolbox',
    ...input,
    ...clipWindow,
    ...filters,
    '-c:v',
    'h264_videotoolbox',
    '-b:v',
    '2.5M',
    '-pix_fmt',
    'yuv420p',
    ...tail,
  ];

  const encode = async (): Promise<boolean> => {
    if (videotoolboxAvailable() && (await runFfmpeg(hardware, 180000))) return true;
    // 硬解/硬编不可用（非 macOS 或该编码不受支持）时回退软件编码
    dropFile(cache);
    return runFfmpeg(software, 180000);
  };

  const job = encode()
    .then((ok): ClipVideoResult => {
      if (!ok) {
        dropFile(cache);
        return { file: null, reason: 'failed' };
      }
      return fs.existsSync(cache) ? { file: cache } : { file: null, reason: 'failed' };
    })
    .finally(() => videoJobs.delete(cache));
  videoJobs.set(cache, job);
  return job;
}

/**
 * 视频单元 -> 抽出的音轨（缓存到 output/clipcache/u{id}.m4a）。
 * 命中缓存且不比源文件旧就直接复用。
 */
export function ensureClipAudio(
  unit: { id: number; start_time: number | null; end_time: number | null; duration: number | null },
  sourceFile: string,
): Promise<ClipAudioResult> {
  const start = unit.start_time ?? 0;
  const duration = unit.duration ?? (unit.end_time ? unit.end_time - start : null);
  if (duration === null || duration <= 0.05) {
    return Promise.resolve({ file: null, reason: 'failed' });
  }

  const cache = path.join(clipCacheDir(), `u${unit.id}.m4a`);
  if (isFreshCache(cache, sourceFile)) return Promise.resolve({ file: cache });
  if (!ffmpegAvailable()) return Promise.resolve({ file: null, reason: 'no_ffmpeg' });

  const running = audioJobs.get(cache);
  if (running) return running;

  const job = runFfmpeg(
    [
      '-hide_banner',
      '-loglevel',
      'error',
      '-y',
      '-ss',
      start.toFixed(3),
      '-i',
      sourceFile,
      '-t',
      duration.toFixed(3),
      '-vn',
      '-c:a',
      'aac',
      '-b:a',
      '128k',
      cache,
    ],
    180000,
  )
    .then((ok): ClipAudioResult => {
      if (!ok) {
        dropFile(cache);
        return { file: null, reason: 'failed' };
      }
      return { file: cache };
    })
    .finally(() => audioJobs.delete(cache));
  audioJobs.set(cache, job);
  return job;
}
