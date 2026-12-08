import type { APIRoute } from 'astro';
import { getUnit } from '../../../lib/queries.ts';
import { pickFeatures } from '../../../lib/format.ts';

export const prerender = false;

function json(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' },
  });
}

/** 单元详情（抽屉用）：全字段 + 标签来源/分数 + 邻居 + 媒体地址。 */
export const GET: APIRoute = ({ params }) => {
  const id = Number(params.id);
  if (!Number.isFinite(id) || id <= 0) return json({ error: '非法单元 id' }, 400);

  try {
    const unit = getUnit(id);
    if (!unit) return json({ error: '单元不存在' }, 404);

    return json({
      ...unit,
      featuresList: pickFeatures(unit.features),
      media: {
        kind: unit.asset_kind,
        // 视频直接播该单元的独立切片：不用 seek 整片，播完也不会越过片段边界。
        video: `/media/unit/${unit.id}/clip`,
        audio: `/media/unit/${unit.id}/audio`,
        image: `/media/full/${unit.id}`,
        thumb: `/media/thumb/${unit.id}`,
        // 无音轨的源文件不要挂 <audio>：/audio 会回 415，控制台一片红。
        hasAudio: unit.asset_has_audio,
      },
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return json({ error: '读取单元失败', hint: message }, 500);
  }
};
