import type { APIRoute } from 'astro';
import { unitMedia } from '../../../lib/queries.ts';
import {
  ensureFallbackThumb,
  ffmpegAvailable,
  jsonError,
  resolveMediaFile,
  streamFile,
} from '../../../lib/media.ts';

export const prerender = false;

/**
 * 单元缩略图：
 * 1. 优先用库里已生成的 `units.thumbnail_path`（Python 侧产物）；
 * 2. 没有落库缩略图时，视频取中点帧、音频画波形，缓存到 clipcache；
 * 3. 仍失败返回 404，前端显示占位。
 */
export const GET: APIRoute = async ({ params, request }) => {
  const unitId = Number(params.unitId);
  if (!Number.isFinite(unitId) || unitId <= 0) return jsonError(400, '非法单元 id');

  try {
    const unit = unitMedia(unitId);
    if (!unit) return jsonError(404, '单元不存在');

    if (unit.thumbnail_path) {
      const stored = resolveMediaFile(unit.thumbnail_path);
      if (stored) {
        return streamFile(stored, request, { cacheControl: 'private, max-age=86400' });
      }
    }

    const source = resolveMediaFile(unit.asset_path);
    if (!source) return jsonError(404, '源文件不可读');

    if ((unit.asset_kind === 'video' || unit.asset_kind === 'audio') && !ffmpegAvailable()) {
      return jsonError(
        415,
        '未找到 ffmpeg，无法现场生成缩略图',
        '安装 ffmpeg 或设置 SEMANTIC_VAULT_FFMPEG，也可在资产页点「生成缺失缩略图」。',
      );
    }

    const fallback = await ensureFallbackThumb(unit, source);
    if (fallback) {
      return streamFile(fallback, request, { cacheControl: 'private, max-age=3600' });
    }

    return jsonError(404, '暂无缩略图', '可在资产页点「生成缺失缩略图」把缩略图落库。');
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return jsonError(500, '读取缩略图失败', message);
  }
};
