/**
 * 只读查询层：SQL 只出现在这里（页面与 API 路由不拼 SQL）。
 *
 * 分页同时给出两样东西：`hasMore`（多取一条判断，永远准确）与 `total`（同 WHERE
 * 的 COUNT(*)，分页器要显示总页数/共 N 条）。量级是 250 个资产 / 9000 个单元，
 * 多一次 COUNT 的代价远小于「只能一页一页点下去」的体验损失。
 */
import { all, one, type SqlValue } from './db.ts';
import { matchExpr, splitQuery } from './search.ts';
import { DEFAULT_PRIOR, summarizePrevalence } from './tagstats.ts';

export type Kind = 'video' | 'audio' | 'image';

export interface Stats {
  video: number;
  audio: number;
  image: number;
  units: number;
  ads: number;
}

export interface TagInfo {
  name: string;
  category: string;
  count: number;
}

export interface AssetRow {
  id: number;
  name: string;
  path: string;
  kind: string;
  width: number;
  height: number;
  fps: number;
  duration: number | null;
  size_bytes: number;
  has_audio: number;
  sample_rate: number | null;
  channels: number | null;
  unit_count: number;
  /** 第一个有缩略图的单元（封面来源）。 */
  cover_unit: number | null;
  /** 第一个单元（图片资产没有缩略图时直接看原图）。 */
  first_unit: number | null;
}

export interface UnitTag {
  name: string;
  category: string;
  source: string;
  score: number | null;
  status: string | null;
  /** 多帧证据: 有几帧支持这个取值 / 一共解析了几帧(VLM 多帧运行才有, 否则 null)。 */
  supportCount: number | null;
  frameCount: number | null;
}

export interface UnitRow {
  id: number;
  asset_id: number;
  idx: number;
  start_time: number | null;
  end_time: number | null;
  duration: number | null;
  description: string | null;
  description_source: string | null;
  ocr_text: string | null;
  thumbnail_path: string | null;
  clip_path: string | null;
  audio_role: string | null;
  asset_name: string;
  asset_kind: string;
  tags: UnitTag[];
  is_ad: boolean;
}

export interface AssetDetail extends AssetRow {
  mime: string | null;
  bitrate: number | null;
  total_frames: number;
  analyzed_at: string | null;
  meta_json: string | null;
}

export interface UnitDetail extends UnitRow {
  asset_path: string;
  /** 源文件是否有音轨；无音轨的视频不请求 /media/unit/{id}/audio（会 415）。 */
  asset_has_audio: boolean;
  shot_type: string | null;
  content: string | null;
  pace: string | null;
  audio: string | null;
  suggested_use: string | null;
  /** 情绪双轴（ADR 0009）：-1/0/1 与 0/1/2 的档位坐标；NULL = 没判出来。 */
  valence: number | null;
  arousal: number | null;
  emotion_model: string | null;
  description_model: string | null;
  description_at: string | null;
  text_lines: number | null;
  subtitle_band: number | null;
  features: Record<string, unknown> | null;
  role_score: number | null;
  role_margin: number | null;
  role_second: string | null;
  neighbors: { prev: number | null; next: number | null };
}

export interface UnitFilter {
  q?: string;
  tags?: string[];
  kind?: Kind;
  assetId?: number;
  minDuration?: number;
  maxDuration?: number;
  excludeAds?: boolean;
  limit?: number;
  offset?: number;
}

export interface AssetFilter {
  q?: string;
  kind?: Kind;
  tags?: string[];
  limit?: number;
  offset?: number;
}

interface FilterParts {
  clauses: string[];
  params: SqlValue[];
}

/** 列表查询的统一返回：当前页数据 + 是否还有下一页 + 筛选总条数。 */
export interface PagedResult<T> {
  items: T[];
  hasMore: boolean;
  total: number;
}

const AD_CLAUSE = (alias: string) =>
  `NOT EXISTS (SELECT 1 FROM event_units eu JOIN events e ON e.id = eu.event_id ` +
  `WHERE eu.unit_id = ${alias}.id AND e.kind = 'advertisement' ` +
  `AND (e.status IS NULL OR e.status != 'rejected'))`;

function num(value: unknown): number {
  return typeof value === 'number' ? value : Number(value ?? 0);
}

function numOrNull(value: unknown): number | null {
  if (value === null || value === undefined) return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function str(value: unknown): string {
  return value === null || value === undefined ? '' : String(value);
}

function strOrNull(value: unknown): string | null {
  return value === null || value === undefined ? null : String(value);
}

function clampLimit(value: number | undefined, fallback: number, max: number): number {
  const n = Number(value);
  if (!Number.isFinite(n) || n <= 0) return fallback;
  return Math.min(Math.floor(n), max);
}

function likePattern(term: string): string {
  const escaped = term.replace(/[\\%_]/g, (ch) => `\\${ch}`);
  return `%${escaped}%`;
}

export function stats(): Stats {
  const out: Stats = { video: 0, audio: 0, image: 0, units: 0, ads: 0 };
  for (const row of all<{ kind: string; c: number }>(
    'SELECT kind, COUNT(*) AS c FROM assets GROUP BY kind',
  )) {
    if (row.kind === 'video' || row.kind === 'audio' || row.kind === 'image') {
      out[row.kind] = num(row.c);
    }
  }
  out.units = num(one<{ c: number }>('SELECT COUNT(*) AS c FROM units')?.c);
  out.ads = num(
    one<{ c: number }>(
      `SELECT COUNT(DISTINCT eu.unit_id) AS c FROM event_units eu
         JOIN events e ON e.id = eu.event_id
        WHERE e.kind = 'advertisement' AND (e.status IS NULL OR e.status != 'rejected')`,
    )?.c,
  );
  return out;
}

/**
 * 标签字典：只返回真正被用到的标签（未使用的不进筛选面板）。
 *
 * 按 (名称, 中文类别) 聚合：tags 现在按 dimension_key 分开存（ADR 0008），
 * 「温馨」在 video.emotion 与 audio.emotion 是两行，但筛选面板按名字过滤，
 * 所以这里合并计数；类别不同（如「人群」既是 video.crowd 又是 audio.source）
 * 仍分两条，各自归到自己的分组里。
 */
export function listTags(): TagInfo[] {
  return all<{ name: string; category: string; count: number }>(
    `SELECT t.name AS name, COALESCE(NULLIF(t.category, ''), '其他') AS category,
            COUNT(DISTINCT ut.unit_id) AS count
       FROM tags t JOIN unit_tags ut ON ut.tag_id = t.id
      GROUP BY t.name, COALESCE(NULLIF(t.category, ''), '其他')
     HAVING COUNT(ut.unit_id) > 0
      ORDER BY category, count DESC, name`,
  ).map((row) => ({ name: str(row.name), category: str(row.category), count: num(row.count) }));
}

const SCOPE_NAME: Record<string, string> = { video: '视频', audio: '音频', image: '图片' };

export function scopeLabel(scope: Kind): string {
  return SCOPE_NAME[scope] ?? scope;
}

/** 该 scope 的单元/资产总量，作为占比分母（标签统计页头部与百分比都用它）。 */
export function scopeTotals(scope: Kind): { units: number; assets: number } {
  const row = one<{ units: number; assets: number }>(
    `SELECT COUNT(*) AS units, COUNT(DISTINCT a.id) AS assets
       FROM units u JOIN assets a ON a.id = u.asset_id
      WHERE a.kind = ?`,
    scope,
  );
  return { units: num(row?.units), assets: num(row?.assets) };
}

export interface TagStat extends TagInfo {
  scope: Kind;
  unitCount: number;
  assetCount: number;
  /** 该标签单元数 / scope 总单元数（长片说了算，真实出现频率）。 */
  unitPrevalence: number;
  /** 各资产内部占比的裸平均（小素材会刷到 100%，只作对照）。 */
  assetMeanPrevalence: number;
  /** Beta-Binomial 收缩后的资产平均占比（消除长短素材的权重差）。 */
  shrunkPrevalence: number;
}

/**
 * 标签统计（按 media scope 分开算）。
 *
 * 口径问题见 lib/tagstats.ts：全库求和会被长片支配，资产裸平均会被单单元素材
 * 刷成 100%，所以这里三个数一起给，页面上并排展示，不做任何覆盖。
 */
export function listTagStats(scope: Kind, alpha = DEFAULT_PRIOR): TagStat[] {
  const totals = scopeTotals(scope);
  const rows = all<{
    name: string;
    category: string;
    asset_id: number;
    k: number;
    n: number;
  }>(
    `WITH scoped AS (
       SELECT u.id AS unit_id, u.asset_id AS asset_id
         FROM units u JOIN assets a ON a.id = u.asset_id
        WHERE a.kind = ?
     ),
     asset_n AS (SELECT asset_id, COUNT(*) AS n FROM scoped GROUP BY asset_id),
     pair AS (
       SELECT ut.tag_id AS tag_id, s.asset_id AS asset_id,
              COUNT(DISTINCT ut.unit_id) AS k
         FROM unit_tags ut JOIN scoped s ON s.unit_id = ut.unit_id
        GROUP BY ut.tag_id, s.asset_id
     )
     SELECT t.name AS name, COALESCE(NULLIF(t.category, ''), '其他') AS category,
            p.asset_id AS asset_id, p.k AS k, an.n AS n
       FROM pair p
       JOIN tags t ON t.id = p.tag_id
       JOIN asset_n an ON an.asset_id = p.asset_id`,
    scope,
  );

  // 同一 name 可能出现在不同维度（温馨 = video.emotion / audio.emotion），
  // 所以聚合键是 (类别, 名称)，不能只用名称。
  const grouped = new Map<
    string,
    { name: string; category: string; rows: { k: number; n: number }[] }
  >();
  for (const row of rows) {
    const name = str(row.name);
    const category = str(row.category);
    const key = `${category}\u0000${name}`;
    const bucket = grouped.get(key) ?? { name, category, rows: [] };
    bucket.rows.push({ k: num(row.k), n: num(row.n) });
    grouped.set(key, bucket);
  }

  const out: TagStat[] = [];
  for (const bucket of grouped.values()) {
    const prevalence = summarizePrevalence(bucket.rows, totals.units, alpha);
    out.push({
      name: bucket.name,
      category: bucket.category,
      scope,
      unitCount: prevalence.unitCount,
      assetCount: prevalence.assetCount,
      unitPrevalence: prevalence.unitPrevalence,
      assetMeanPrevalence: prevalence.assetMeanPrevalence,
      shrunkPrevalence: prevalence.shrunkPrevalence,
    });
  }
  return out.sort(
    (a, b) =>
      b.shrunkPrevalence - a.shrunkPrevalence ||
      b.assetCount - a.assetCount ||
      a.name.localeCompare(b.name, 'zh-CN'),
  );
}

/** 筛选面板用的资产下拉（242 条量级，一次取完）。 */
export function assetOptions(): { id: number; name: string; kind: string }[] {
  return all<{ id: number; name: string; kind: string }>(
    'SELECT id, name, kind FROM assets ORDER BY kind, name',
  ).map((row) => ({ id: num(row.id), name: str(row.name), kind: str(row.kind) }));
}

function assetFilter(input: AssetFilter): FilterParts {
  const clauses: string[] = [];
  const params: SqlValue[] = [];
  const q = (input.q ?? '').trim();
  if (q) {
    clauses.push("(a.name LIKE ? ESCAPE '\\' OR a.path LIKE ? ESCAPE '\\')");
    params.push(likePattern(q), likePattern(q));
  }
  if (input.kind) {
    clauses.push('a.kind = ?');
    params.push(input.kind);
  }
  for (const tag of input.tags ?? []) {
    if (!tag) continue;
    clauses.push(
      `EXISTS (SELECT 1 FROM units u JOIN unit_tags ut ON ut.unit_id = u.id
                 JOIN tags t ON t.id = ut.tag_id
                WHERE u.asset_id = a.id AND t.name = ?)`,
    );
    params.push(tag);
  }
  return { clauses, params };
}

const ASSET_SELECT = `
  SELECT a.id, a.name, a.path, a.kind, a.width, a.height, a.fps, a.duration,
         a.size_bytes, a.has_audio, a.sample_rate, a.channels,
         (SELECT COUNT(*) FROM units u WHERE u.asset_id = a.id) AS unit_count,
         (SELECT u2.id FROM units u2
           WHERE u2.asset_id = a.id AND u2.thumbnail_path IS NOT NULL
           ORDER BY u2.idx LIMIT 1) AS cover_unit,
         (SELECT u3.id FROM units u3 WHERE u3.asset_id = a.id
           ORDER BY u3.idx LIMIT 1) AS first_unit
    FROM assets a`;

function mapAsset(row: Record<string, unknown>): AssetRow {
  return {
    id: num(row.id),
    name: str(row.name),
    path: str(row.path),
    kind: str(row.kind),
    width: num(row.width),
    height: num(row.height),
    fps: num(row.fps),
    duration: numOrNull(row.duration),
    size_bytes: num(row.size_bytes),
    has_audio: num(row.has_audio),
    sample_rate: numOrNull(row.sample_rate),
    channels: numOrNull(row.channels),
    unit_count: num(row.unit_count),
    cover_unit: row.cover_unit === null || row.cover_unit === undefined ? null : num(row.cover_unit),
    first_unit: row.first_unit === null || row.first_unit === undefined ? null : num(row.first_unit),
  };
}

export function listAssets(input: AssetFilter = {}): PagedResult<AssetRow> {
  const limit = clampLimit(input.limit, 24, 96);
  const offset = Math.max(0, Math.floor(input.offset ?? 0));
  const { clauses, params } = assetFilter(input);
  const where = clauses.length ? ` WHERE ${clauses.join(' AND ')}` : '';
  const countRow = one<{ n: number }>(`SELECT COUNT(*) AS n FROM assets a${where}`, ...params);
  const total = countRow ? num(countRow.n) : 0;
  const rows = all<Record<string, unknown>>(
    `${ASSET_SELECT}${where} ORDER BY a.id LIMIT ? OFFSET ?`,
    ...params,
    limit + 1,
    offset,
  );
  const hasMore = rows.length > limit;
  return { items: rows.slice(0, limit).map(mapAsset), hasMore, total };
}

export function getAsset(assetId: number): AssetDetail | null {
  const row = one<Record<string, unknown>>(
    `SELECT a.*,
            (SELECT COUNT(*) FROM units u WHERE u.asset_id = a.id) AS unit_count,
            (SELECT u2.id FROM units u2
              WHERE u2.asset_id = a.id AND u2.thumbnail_path IS NOT NULL
              ORDER BY u2.idx LIMIT 1) AS cover_unit,
            (SELECT u3.id FROM units u3 WHERE u3.asset_id = a.id
              ORDER BY u3.idx LIMIT 1) AS first_unit
       FROM assets a WHERE a.id = ?`,
    assetId,
  );
  if (!row) return null;
  return {
    ...mapAsset(row),
    mime: strOrNull(row.mime),
    bitrate: numOrNull(row.bitrate),
    total_frames: num(row.total_frames),
    analyzed_at: strOrNull(row.analyzed_at),
    meta_json: strOrNull(row.meta_json),
  };
}

function unitFilter(input: UnitFilter, alias = 's'): FilterParts {
  const clauses: string[] = [];
  const params: SqlValue[] = [];
  if (input.kind) {
    clauses.push(`${alias}.asset_id IN (SELECT id FROM assets WHERE kind = ?)`);
    params.push(input.kind);
  }
  if (input.assetId !== undefined && input.assetId !== null) {
    clauses.push(`${alias}.asset_id = ?`);
    params.push(Math.floor(input.assetId));
  }
  for (const tag of input.tags ?? []) {
    if (!tag) continue;
    clauses.push(
      `EXISTS (SELECT 1 FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id
                WHERE ut.unit_id = ${alias}.id AND t.name = ?)`,
    );
    params.push(tag);
  }
  if (typeof input.minDuration === 'number' && Number.isFinite(input.minDuration)) {
    clauses.push(`${alias}.duration >= ?`);
    params.push(input.minDuration);
  }
  if (typeof input.maxDuration === 'number' && Number.isFinite(input.maxDuration)) {
    clauses.push(`${alias}.duration <= ?`);
    params.push(input.maxDuration);
  }
  if (input.excludeAds) clauses.push(AD_CLAUSE(alias));
  return { clauses, params };
}

const UNIT_SELECT = `
  SELECT s.id, s.asset_id, s.idx, s.start_time, s.end_time, s.duration,
         s.description, s.description_source, s.ocr_text, s.thumbnail_path,
         s.clip_path, s.audio_role,
         a.name AS asset_name, a.kind AS asset_kind
    FROM units s JOIN assets a ON a.id = s.asset_id`;

type UnitBase = Omit<UnitRow, 'tags' | 'is_ad'>;

function mapUnit(row: Record<string, unknown>): UnitBase {
  return {
    id: num(row.id),
    asset_id: num(row.asset_id),
    idx: num(row.idx),
    start_time: numOrNull(row.start_time),
    end_time: numOrNull(row.end_time),
    duration: numOrNull(row.duration),
    description: strOrNull(row.description),
    description_source: strOrNull(row.description_source),
    ocr_text: strOrNull(row.ocr_text),
    thumbnail_path: strOrNull(row.thumbnail_path),
    clip_path: strOrNull(row.clip_path),
    audio_role: strOrNull(row.audio_role),
    asset_name: str(row.asset_name),
    asset_kind: str(row.asset_kind),
  };
}

/** 批量取标签（一次 IN 查询，避免每张卡片一次）。 */
export function unitTagsDetail(unitIds: readonly number[]): Map<number, UnitTag[]> {
  const map = new Map<number, UnitTag[]>();
  if (!unitIds.length) return map;
  const placeholders = unitIds.map(() => '?').join(',');
  const rows = all<Record<string, unknown>>(
    `SELECT ut.unit_id, t.name, COALESCE(NULLIF(t.category, ''), '其他') AS category,
            COALESCE(ut.source, 'auto') AS source, ut.score, ut.status,
            ut.support_count, ut.frame_count
       FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id
      WHERE ut.unit_id IN (${placeholders})
      ORDER BY ut.unit_id, t.category, t.name`,
    ...unitIds,
  );
  for (const row of rows) {
    const unitId = num(row.unit_id);
    const list = map.get(unitId) ?? [];
    list.push({
      name: str(row.name),
      category: str(row.category),
      source: str(row.source),
      score: numOrNull(row.score),
      status: strOrNull(row.status),
      supportCount: numOrNull(row.support_count),
      frameCount: numOrNull(row.frame_count),
    });
    map.set(unitId, list);
  }
  return map;
}

/** 广告单元（派生视图，与 events.ad_unit_ids 同义）。 */
export function adUnitIds(unitIds: readonly number[]): Set<number> {
  const set = new Set<number>();
  if (!unitIds.length) return set;
  const placeholders = unitIds.map(() => '?').join(',');
  const rows = all<{ unit_id: number }>(
    `SELECT DISTINCT eu.unit_id FROM event_units eu JOIN events e ON e.id = eu.event_id
      WHERE eu.unit_id IN (${placeholders}) AND e.kind = 'advertisement'
        AND (e.status IS NULL OR e.status != 'rejected')`,
    ...unitIds,
  );
  for (const row of rows) set.add(num(row.unit_id));
  return set;
}

export function unitsByIds(ids: readonly number[]): UnitRow[] {
  if (!ids.length) return [];
  const placeholders = ids.map(() => '?').join(',');
  const rows = all<Record<string, unknown>>(
    `${UNIT_SELECT} WHERE s.id IN (${placeholders})`,
    ...ids,
  );
  const byId = new Map<number, UnitBase>();
  for (const row of rows) {
    const mapped = mapUnit(row);
    byId.set(mapped.id, mapped);
  }
  const tags = unitTagsDetail(ids);
  const ads = adUnitIds(ids);
  return ids.flatMap((id) => {
    const base = byId.get(id);
    if (!base) return [];
    return [{ ...base, tags: tags.get(id) ?? [], is_ad: ads.has(id) }];
  });
}

function plainIds(
  clauses: readonly string[],
  params: readonly SqlValue[],
  fetch: number,
  offset: number,
): number[] {
  const where = clauses.length ? ` WHERE ${clauses.join(' AND ')}` : '';
  return all<{ id: number }>(
    `SELECT s.id AS id FROM units s${where} ORDER BY s.asset_id, s.idx LIMIT ? OFFSET ?`,
    ...params,
    fetch,
    offset,
  ).map((row) => num(row.id));
}

function plainCount(clauses: readonly string[], params: readonly SqlValue[]): number {
  const where = clauses.length ? ` WHERE ${clauses.join(' AND ')}` : '';
  const row = one<{ n: number }>(`SELECT COUNT(*) AS n FROM units s${where}`, ...params);
  return row ? num(row.n) : 0;
}

function ftsIds(
  terms: readonly string[],
  op: 'AND' | 'OR',
  clauses: readonly string[],
  params: readonly SqlValue[],
  fetch: number,
  offset: number,
): number[] {
  const expr = matchExpr(terms, op);
  if (!expr) return [];
  const where = clauses.length ? ` AND ${clauses.join(' AND ')}` : '';
  return all<{ id: number }>(
    `SELECT s.id AS id FROM units_fts f JOIN units s ON s.id = f.unit_id
      WHERE units_fts MATCH ?${where}
      ORDER BY bm25(units_fts, 0.0, 1.0, 1.0, 0.6) LIMIT ? OFFSET ?`,
    expr,
    ...params,
    fetch,
    offset,
  ).map((row) => num(row.id));
}

function ftsCount(
  terms: readonly string[],
  op: 'AND' | 'OR',
  clauses: readonly string[],
  params: readonly SqlValue[],
): number {
  const expr = matchExpr(terms, op);
  if (!expr) return 0;
  const where = clauses.length ? ` AND ${clauses.join(' AND ')}` : '';
  const row = one<{ n: number }>(
    `SELECT COUNT(*) AS n FROM units_fts f JOIN units s ON s.id = f.unit_id
      WHERE units_fts MATCH ?${where}`,
    expr,
    ...params,
  );
  return row ? num(row.n) : 0;
}

/** 一种召回路径：取当前页的 id，以及同一路径下的总命中数。 */
interface RecallPlan {
  ids(fetch: number, offset: number): number[];
  count(): number;
}

function plainPlan(clauses: readonly string[], params: readonly SqlValue[]): RecallPlan {
  return {
    ids: (fetch, offset) => plainIds(clauses, params, fetch, offset),
    count: () => plainCount(clauses, params),
  };
}

function ftsPlan(
  terms: readonly string[],
  op: 'AND' | 'OR',
  clauses: readonly string[],
  params: readonly SqlValue[],
): RecallPlan {
  return {
    ids: (fetch, offset) => ftsIds(terms, op, clauses, params, fetch, offset),
    count: () => ftsCount(terms, op, clauses, params),
  };
}

const EMPTY_PLAN: RecallPlan = { ids: () => [], count: () => 0 };

/**
 * 选召回路径：FTS AND → FTS OR → 单字 LIKE 兜底 → 纯条件。
 * 用 `count()` 而不是「本页有没有结果」来决定降级，翻到超出末页时不会误判成 0 命中。
 */
function recallPlan(query: string, clauses: string[], params: SqlValue[]): RecallPlan {
  if (!query) return plainPlan(clauses, params);

  const { ftsTerms, likeTerms } = splitQuery(query);
  const textClauses = [...clauses];
  const textParams = [...params];
  appendLikeClauses(likeTerms, textClauses, textParams);

  if (!ftsTerms.length) {
    return likeTerms.length ? plainPlan(textClauses, textParams) : plainPlan(clauses, params);
  }

  const and = ftsPlan(ftsTerms, 'AND', textClauses, textParams);
  if (and.count() > 0) return and;

  const or = ftsPlan(ftsTerms, 'OR', textClauses, textParams);
  if (or.count() > 0) return or;

  if (ftsTerms.some((term) => term.length === 1)) {
    // 单字词可能只靠同义词命中 FTS；全空时用全部词做一次 LIKE 兜底（保留 AND 语义）。
    const fallbackClauses = [...textClauses];
    const fallbackParams = [...textParams];
    appendLikeClauses(ftsTerms, fallbackClauses, fallbackParams);
    return plainPlan(fallbackClauses, fallbackParams);
  }
  return EMPTY_PLAN;
}

/** 单字/切不出双字的词进不了 FTS 索引，作为 AND 条件叠加到所有召回路径。 */
function appendLikeClauses(
  terms: readonly string[],
  clauses: string[],
  params: SqlValue[],
): void {
  for (const term of terms) {
    const pattern = likePattern(term);
    clauses.push(
      `(COALESCE(s.description, '') LIKE ? ESCAPE '\\'
        OR COALESCE(s.ocr_text, '') LIKE ? ESCAPE '\\'
        OR EXISTS (SELECT 1 FROM unit_tags lut JOIN tags lt ON lt.id = lut.tag_id
                    WHERE lut.unit_id = s.id AND lt.name LIKE ? ESCAPE '\\'))`,
    );
    params.push(pattern, pattern, pattern);
  }
}

export function searchUnits(input: UnitFilter = {}): PagedResult<UnitRow> {
  const limit = clampLimit(input.limit, 30, 120);
  const offset = Math.max(0, Math.floor(input.offset ?? 0));
  const query = (input.q ?? '').trim();
  const { clauses, params } = unitFilter(input);

  const plan = recallPlan(query, clauses, params);
  const total = plan.count();
  const ids = plan.ids(limit + 1, offset);
  const items = unitsByIds(ids.slice(0, limit));
  return { items, hasMore: offset + items.length < total, total };
}

export function listUnitsOfAsset(
  assetId: number,
  input: { q?: string; tag?: string; limit?: number; offset?: number } = {},
): PagedResult<UnitRow> {
  const limit = clampLimit(input.limit, 48, 120);
  const offset = Math.max(0, Math.floor(input.offset ?? 0));
  const clauses: string[] = ['s.asset_id = ?'];
  const params: SqlValue[] = [assetId];
  const q = (input.q ?? '').trim();
  if (q) {
    const pattern = likePattern(q);
    clauses.push(
      `(COALESCE(s.description, '') LIKE ? ESCAPE '\\' OR COALESCE(s.ocr_text, '') LIKE ? ESCAPE '\\')`,
    );
    params.push(pattern, pattern);
  }
  if (input.tag) {
    clauses.push(
      `EXISTS (SELECT 1 FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id
                WHERE ut.unit_id = s.id AND t.name = ?)`,
    );
    params.push(input.tag);
  }
  const total = plainCount(clauses, params);
  const ids = plainIds(clauses, params, limit + 1, offset);
  const items = unitsByIds(ids.slice(0, limit));
  return { items, hasMore: offset + items.length < total, total };
}

export interface UnitMediaRef {
  id: number;
  asset_id: number;
  idx: number;
  start_time: number | null;
  end_time: number | null;
  duration: number | null;
  thumbnail_path: string | null;
  asset_path: string;
  asset_kind: string;
  asset_mime: string | null;
  asset_width: number;
  asset_duration: number | null;
  has_audio: number;
}

/** 媒体路由用的最小字段集（源文件路径 + 区间 + 缩略图）。 */
export function unitMedia(unitId: number): UnitMediaRef | null {
  const row = one<Record<string, unknown>>(
    `SELECT s.id, s.asset_id, s.idx, s.start_time, s.end_time, s.duration,
            s.thumbnail_path, a.path AS asset_path, a.kind AS asset_kind,
            a.mime AS asset_mime, a.width AS asset_width, a.duration AS asset_duration,
            a.has_audio
       FROM units s JOIN assets a ON a.id = s.asset_id
      WHERE s.id = ?`,
    unitId,
  );
  if (!row) return null;
  return {
    id: num(row.id),
    asset_id: num(row.asset_id),
    idx: num(row.idx),
    start_time: numOrNull(row.start_time),
    end_time: numOrNull(row.end_time),
    duration: numOrNull(row.duration),
    thumbnail_path: strOrNull(row.thumbnail_path),
    asset_path: str(row.asset_path),
    asset_kind: str(row.asset_kind),
    asset_mime: strOrNull(row.asset_mime),
    asset_width: num(row.asset_width),
    asset_duration: numOrNull(row.asset_duration),
    has_audio: num(row.has_audio),
  };
}

export interface AssetMediaRef {
  id: number;
  name: string;
  path: string;
  kind: string;
  mime: string | null;
}

export function assetMedia(assetId: number): AssetMediaRef | null {
  const row = one<Record<string, unknown>>(
    'SELECT id, name, path, kind, mime FROM assets WHERE id = ?',
    assetId,
  );
  if (!row) return null;
  return {
    id: num(row.id),
    name: str(row.name),
    path: str(row.path),
    kind: str(row.kind),
    mime: strOrNull(row.mime),
  };
}

/** 某资产内标签的使用次数（资产详情的标签快筛）。 */
export function assetTagCounts(assetId: number, limit = 24): TagInfo[] {
  return all<{ name: string; category: string; count: number }>(
    `SELECT t.name AS name, COALESCE(NULLIF(t.category, ''), '其他') AS category,
            COUNT(DISTINCT ut.unit_id) AS count
       FROM unit_tags ut
       JOIN tags t ON t.id = ut.tag_id
       JOIN units u ON u.id = ut.unit_id
      WHERE u.asset_id = ?
      GROUP BY t.id
     HAVING COUNT(DISTINCT ut.unit_id) > 0
      ORDER BY count DESC, t.name
      LIMIT ?`,
    assetId,
    limit,
  ).map((row) => ({ name: str(row.name), category: str(row.category), count: num(row.count) }));
}

export function getUnit(unitId: number): UnitDetail | null {
  const row = one<Record<string, unknown>>(
    `SELECT s.*, a.name AS asset_name, a.path AS asset_path, a.kind AS asset_kind,
            a.has_audio AS asset_has_audio
       FROM units s JOIN assets a ON a.id = s.asset_id
      WHERE s.id = ?`,
    unitId,
  );
  if (!row) return null;

  const base = mapUnit(row);
  const tags = unitTagsDetail([unitId]).get(unitId) ?? [];
  const ads = adUnitIds([unitId]);

  let features: Record<string, unknown> | null = null;
  if (row.features_json) {
    try {
      const parsed = JSON.parse(String(row.features_json));
      if (parsed && typeof parsed === 'object') features = parsed as Record<string, unknown>;
    } catch {
      features = null;
    }
  }

  const prev = one<{ id: number }>(
    'SELECT id FROM units WHERE asset_id = ? AND idx < ? ORDER BY idx DESC LIMIT 1',
    base.asset_id,
    base.idx,
  );
  const next = one<{ id: number }>(
    'SELECT id FROM units WHERE asset_id = ? AND idx > ? ORDER BY idx ASC LIMIT 1',
    base.asset_id,
    base.idx,
  );

  return {
    ...base,
    asset_path: str(row.asset_path),
    asset_has_audio: num(row.asset_has_audio) !== 0,
    shot_type: strOrNull(row.shot_type),
    content: strOrNull(row.content),
    pace: strOrNull(row.pace),
    audio: strOrNull(row.audio),
    suggested_use: strOrNull(row.suggested_use),
    valence: numOrNull(row.valence),
    arousal: numOrNull(row.arousal),
    emotion_model: strOrNull(row.emotion_model),
    description_model: strOrNull(row.description_model),
    description_at: strOrNull(row.description_at),
    text_lines: numOrNull(row.text_lines),
    subtitle_band: numOrNull(row.subtitle_band),
    features,
    role_score: numOrNull(row.role_score),
    role_margin: numOrNull(row.role_margin),
    role_second: strOrNull(row.role_second),
    neighbors: {
      prev: prev ? num(prev.id) : null,
      next: next ? num(next.id) : null,
    },
    tags,
    is_ad: ads.has(unitId),
  };
}
