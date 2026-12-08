import type { APIRoute } from 'astro';
import fs from 'node:fs';
import path from 'node:path';
import { JobError, listJobs, startJob } from '../../../lib/jobs.ts';
import type { JobKind, JobSpec } from '../../../lib/jobs.ts';
import { getAsset } from '../../../lib/queries.ts';
import { repoRoot } from '../../../lib/env.ts';
import { errorResponse, jsonResponse, readJson } from '../../../lib/http.ts';

export const prerender = false;

const KINDS = new Set<JobKind>([
  'analyze',
  'caption',
  'retag',
  'ocr-facts',
  'thumbs',
  'gallery',
  'export',
  'extract',
  'delete',
]);

export const GET: APIRoute = () => {
  try {
    return jsonResponse({ jobs: listJobs() });
  } catch (error) {
    return errorResponse(500, '读取任务列表失败', error instanceof Error ? error.message : String(error));
  }
};

function whole(value: unknown, fallback = 0): number {
  const n = Number(value);
  return Number.isFinite(n) ? Math.floor(n) : fallback;
}

export const POST: APIRoute = async ({ request }) => {
  let body: Record<string, unknown>;
  try {
    body = await readJson<Record<string, unknown>>(request);
  } catch (error) {
    return errorResponse(400, error instanceof Error ? error.message : '请求体错误');
  }

  const kind = String(body.kind ?? '') as JobKind;
  if (!KINDS.has(kind)) return errorResponse(400, '未知任务类型');

  try {
    const spec: JobSpec = {
      kind,
      label: typeof body.label === 'string' ? body.label.slice(0, 200) : '',
      limit: whole(body.limit),
      sample: whole(body.sample),
      jobs: whole(body.jobs),
      redo: body.redo === true,
      force: body.force === true,
      resume: body.resume === true,
      noCaption: body.noCaption === true,
      noClap: body.noClap === true,
      extract: body.extract === true,
      dryRun: body.dryRun === true,
      refreshEmbeddings: body.refreshEmbeddings === true,
      format: body.format === 'json' ? 'json' : 'csv',
      tag: typeof body.tag === 'string' ? body.tag.slice(0, 100) : '',
      minScore: body.minScore === undefined ? undefined : Number(body.minScore),
      minMargin: body.minMargin === undefined ? undefined : Number(body.minMargin),
    };

    if (kind === 'analyze') {
      const inputs = Array.isArray(body.inputs) ? body.inputs : [];
      const cleaned = inputs
        .map((item) => String(item).trim())
        .filter(Boolean)
        .slice(0, 200);
      if (!cleaned.length) return errorResponse(400, '请填写要入库的文件或目录');
      const resolved: string[] = [];
      for (const input of cleaned) {
        const abs = path.isAbsolute(input) ? input : path.resolve(repoRoot(), input);
        if (!fs.existsSync(abs)) return errorResponse(400, `路径不存在：${input}`);
        resolved.push(abs);
      }
      spec.inputs = resolved;
    } else if (kind === 'delete') {
      const rawIds = Array.isArray(body.assetIds)
        ? body.assetIds
        : body.assetId !== undefined ? [body.assetId] : [];
      const ids = [...new Set(rawIds.map((id) => whole(id)).filter((id) => id > 0))];
      if (!ids.length) return errorResponse(400, '请选择要删除的资产');
      const missing = ids.filter((id) => !getAsset(id));
      if (missing.length) return errorResponse(404, `资产不存在：${missing.join(', ')}`);
      if (!spec.dryRun && body.confirm !== true) {
        return errorResponse(400, '删除需要确认', '请勾选确认，或先用「仅预览」跑一次 dry-run。');
      }
      spec.assetIds = ids;
      spec.assetId = ids[0];
      const first = getAsset(ids[0]);
      spec.label = ids.length === 1 ? first?.name ?? '' : `${ids.length} 个资产`;
    } else if (['export', 'extract'].includes(kind)) {
      const assetId = whole(body.assetId);
      const asset = assetId > 0 ? getAsset(assetId) : null;
      if (!asset) return errorResponse(400, '请选择资产');
      spec.assetId = assetId;
      spec.label = asset.name;
    } else {
      const assetId = whole(body.assetId);
      if (assetId > 0) {
        const asset = getAsset(assetId);
        if (!asset) return errorResponse(404, '资产不存在');
        spec.assetId = assetId;
        spec.label = asset.name;
      }
    }

    const job = startJob(spec);
    return jsonResponse({ job }, 202);
  } catch (error) {
    if (error instanceof JobError) {
      return errorResponse(error.status, error.message, error.hint);
    }
    return errorResponse(
      500,
      '启动任务失败',
      error instanceof Error ? error.message : String(error),
    );
  }
};
