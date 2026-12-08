import type { APIRoute } from 'astro';
import { getJob } from '../../../lib/jobs.ts';
import { errorResponse, jsonResponse } from '../../../lib/http.ts';

export const prerender = false;

export const GET: APIRoute = ({ params }) => {
  const id = String(params.id ?? '');
  if (!/^j[0-9a-z_]+$/i.test(id)) return errorResponse(400, '非法任务 id');
  try {
    const job = getJob(id);
    if (!job) return errorResponse(404, '任务不存在');
    return jsonResponse({ job });
  } catch (error) {
    return errorResponse(500, '读取任务失败', error instanceof Error ? error.message : String(error));
  }
};
