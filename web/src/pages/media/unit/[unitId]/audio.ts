import type { APIRoute } from 'astro';
import { unitMedia } from '../../../../lib/queries.ts';
import {
  ensureClipAudio,
  jsonError,
  mimeFor,
  resolveMediaFile,
  streamFile,
} from '../../../../lib/media.ts';

export const prerender = false;

/**
 * 单元试听：
 * - 音频资产 -> 直接流式播放源文件（前端 seek 到 start_time，到 end_time 停）
 * - 视频单元 -> ffmpeg 抽出该区间的音轨并缓存（clipcache/u{id}.m4a）
 */
export const GET: APIRoute = async ({ params, request }) => {
  const unitId = Number(params.unitId);
  if (!Number.isFinite(unitId) || unitId <= 0) return jsonError(400, '非法单元 id');

  try {
    const unit = unitMedia(unitId);
    if (!unit) return jsonError(404, '单元不存在');

    const source = resolveMediaFile(unit.asset_path);
    if (!source) return jsonError(404, '源文件不可读', '外接盘可能被拔出，或文件已被移动。');

    if (unit.asset_kind === 'audio') {
      return streamFile(source, request, {
        cacheControl: 'private, max-age=3600',
        contentType: unit.asset_mime || mimeFor(source),
      });
    }

    if (unit.asset_kind !== 'video') {
      return jsonError(415, '图片单元没有音轨');
    }

    if (unit.has_audio === 0) {
      return jsonError(415, '该视频没有音轨');
    }

    const result = await ensureClipAudio(unit, source);
    if (!result.file) {
      if (result.reason === 'no_ffmpeg') {
        return jsonError(415, '未找到 ffmpeg，无法抽取音轨', '安装 ffmpeg 或设置 SEMANTIC_VAULT_FFMPEG。');
      }
      return jsonError(500, '抽取音轨失败', '可以改用视频播放器直接试听画面与声音。');
    }

    return streamFile(result.file, request, { cacheControl: 'private, max-age=86400' });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return jsonError(500, '试听失败', message);
  }
};
