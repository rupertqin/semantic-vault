import type { APIRoute } from 'astro';
import { JobError, undoJob } from '../../../../lib/jobs.ts';
import { errorResponse, jsonResponse } from '../../../../lib/http.ts';
import { UndoConflictError } from '../../../../lib/trash.ts';

export const prerender = false;

export const POST: APIRoute = async ({ params }) => {
  const id = String(params.id ?? '');
  if (!/^j[0-9a-z_]+$/i.test(id)) return errorResponse(400, '非法任务 id');
  try {
    return jsonResponse({ job: await undoJob(id) });
  } catch (error) {
    if (error instanceof UndoConflictError) {
      return errorResponse(409, error.message, '删除后如果有新资产复用了原 id，就不能机械写回了。');
    }
    if (error instanceof JobError) return errorResponse(error.status, error.message, error.hint);
    return errorResponse(500, '撤销失败', error instanceof Error ? error.message : String(error));
  }
};
