import type { APIRoute } from 'astro';
import { unitMedia } from '../../../../lib/queries.ts';
import {
  ensureClipVideo,
  jsonError,
  resolveMediaFile,
  streamFile,
} from '../../../../lib/media.ts';

export const prerender = false;

/**
 * 视频单元 -> 独立 mp4 片段（ffmpeg 裁剪 + H.264/AAC，缓存到 clipcache）。
 *
 * 播放器拿到的是「只有当前片段」的文件：起播不用 seek 整片、播完自然结束，
 * 也不会越过 end_time 继续播后面的内容。首次请求需要转码几秒，之后命中缓存。
 */
export const GET: APIRoute = async ({ params, request }) => {
  const unitId = Number(params.unitId);
  if (!Number.isFinite(unitId) || unitId <= 0) return jsonError(400, '非法单元 id');

  try {
    const unit = unitMedia(unitId);
    if (!unit) return jsonError(404, '单元不存在');
    if (unit.asset_kind !== 'video') return jsonError(415, '只有视频单元有预览片段');

    const source = resolveMediaFile(unit.asset_path);
    if (!source) return jsonError(404, '源文件不可读', '外接盘可能被拔出，或文件已被移动。');

    const result = await ensureClipVideo(unit, source);
    if (!result.file) {
      if (result.reason === 'no_ffmpeg') {
        return jsonError(
          415,
          '未找到 ffmpeg，无法生成预览片段',
          '安装 ffmpeg 或设置 SEMANTIC_VAULT_FFMPEG。',
        );
      }
      return jsonError(500, '生成预览片段失败', '源文件可能损坏，或视频编码不受支持。');
    }

    return streamFile(result.file, request, { cacheControl: 'private, max-age=86400' });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return jsonError(500, '读取预览片段失败', message);
  }
};
