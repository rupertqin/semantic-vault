import type { APIRoute } from 'astro';
import { JobError, cancelJob } from '../../../../lib/jobs.ts';
import { errorResponse, jsonResponse } from '../../../../lib/http.ts';

export const prerender = false;

export const POST: APIRoute = ({ params }) => {
  const id = String(params.id ?? '');
  if (!/^j[0-9a-z_]+$/i.test(id)) return errorResponse(400, '非法任务 id');
  try {
    return jsonResponse({ job: cancelJob(id) });
  } catch (error) {
    if (error instanceof JobError) return errorResponse(error.status, error.message, error.hint);
    return errorResponse(500, '取消任务失败', error instanceof Error ? error.message : String(error));
  }
};
