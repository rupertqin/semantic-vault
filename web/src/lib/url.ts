/** URL 参数工具：筛选/分页都只改 query，保持可分享、可刷新。 */

export type ParamPatch = Record<string, string | string[] | null | undefined>;

/** 返回修改后的参数副本；默认清掉 page（任何筛选变更都回到第一页）。 */
export function applyParams(
  current: URLSearchParams,
  patch: ParamPatch,
  options: { resetPage?: boolean } = {},
): URLSearchParams {
  const next = new URLSearchParams(current);
  for (const [key, value] of Object.entries(patch)) {
    next.delete(key);
    if (value === null || value === undefined || value === '') continue;
    if (Array.isArray(value)) {
      for (const item of value) if (item) next.append(key, item);
    } else {
      next.set(key, value);
    }
  }
  if (options.resetPage !== false && !('page' in patch)) next.delete('page');
  return next;
}

export function href(path: string, params: URLSearchParams): string {
  const qs = params.toString();
  return qs ? `${path}?${qs}` : path;
}

/** 总页数（至少 1 页）。 */
export function pageCount(total: number, pageSize: number): number {
  return Math.max(1, Math.ceil(Math.max(0, total) / Math.max(1, pageSize)));
}

/**
 * `page` 超出末页时返回应跳转到的页码，否则 null。
 * 手改地址或筛选后残留旧页码时，避免落到一个什么都不显示的空白页。
 */
export function pageOverflow(page: number, total: number, pageSize: number): number | null {
  const last = pageCount(total, pageSize);
  return page > last ? last : null;
}

export function numberParam(params: URLSearchParams, key: string, fallback?: number): number | undefined {
  const raw = params.get(key);
  if (!raw) return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

export function intParam(params: URLSearchParams, key: string, fallback: number): number {
  const value = Number(params.get(key));
  return Number.isFinite(value) && value > 0 ? Math.floor(value) : fallback;
}

export function kindParam(params: URLSearchParams): 'video' | 'audio' | 'image' | undefined {
  const value = params.get('kind');
  return value === 'video' || value === 'audio' || value === 'image' ? value : undefined;
}

/** 在当前参数上切换一个标签（多选）。返回新的参数对象。 */
export function toggleTag(current: URLSearchParams, tag: string): URLSearchParams {
  const tags = current.getAll('tag');
  const next = tags.includes(tag) ? tags.filter((item) => item !== tag) : [...tags, tag];
  return applyParams(current, { tag: next });
}
