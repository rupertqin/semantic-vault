import type { APIRoute } from 'astro';
import { fsRoots, listDir } from '../../../lib/files.ts';
import { errorResponse, jsonResponse } from '../../../lib/http.ts';

export const prerender = false;

/**
 * 入库文件选择器用的目录列表。
 * `?dir=` 空 → 主目录；相对路径按仓库根解析；文件路径落到它的父目录。
 */
export const GET: APIRoute = ({ url }) => {
  const dir = url.searchParams.get('dir') ?? '';
  const showHidden = url.searchParams.get('hidden') === '1';
  try {
    const listing = listDir(dir, { showHidden });
    return jsonResponse({ ...listing, roots: fsRoots() });
  } catch (error) {
    return errorResponse(400, error instanceof Error ? error.message : String(error));
  }
};
