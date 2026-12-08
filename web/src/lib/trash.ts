import fs from 'node:fs';
import path from 'node:path';
import { getDb } from './db.ts';

/**
 * 删除资产前的行级快照。只记录「从库里删掉」的数据，不复制源文件；
 * 撤销时把行按外键顺序插回去，缩略图/切片按需重新生成。
 */
export interface TableSnapshot {
  columns: string[];
  rows: unknown[][];
}

export interface AssetSnapshot {
  version: 1;
  createdAt: string;
  assetIds: number[];
  unitIds: number[];
  tables: Record<string, TableSnapshot>;
}

type SqlValue = string | number | bigint | null | Uint8Array;

function placeholders(count: number): string {
  return Array.from({ length: count }, () => '?').join(',');
}

function hasTable(name: string): boolean {
  try {
    return getDb()
      .prepare("SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?")
      .all(name).length > 0;
  } catch {
    return false;
  }
}

function selectRows(table: string, where: string, params: SqlValue[]): TableSnapshot {
  if (!params.length || !hasTable(table)) return { columns: [], rows: [] };
  const db = getDb();
  const rows = db
    .prepare(`SELECT * FROM ${table} WHERE ${where}`)
    .all(...(params as never[])) as Record<string, SqlValue>[];
  if (!rows.length) return { columns: [], rows: [] };
  const columns = Object.keys(rows[0]);
  return { columns, rows: rows.map((row) => columns.map((column) => row[column])) };
}

/** 抓取这些资产及其全部从属行；资产不存在时得到空表。 */
export function snapshotAssets(assetIds: readonly number[]): AssetSnapshot {
  const ids = [...new Set(assetIds.map((id) => Number(id)).filter((id) => Number.isInteger(id) && id > 0))];
  const db = getDb();
  const ph = placeholders(ids.length);
  const unitIds = ids.length
    ? (db.prepare(`SELECT id FROM units WHERE asset_id IN (${ph})`)
        .all(...(ids as never[])) as { id: number }[]).map((row) => Number(row.id))
    : [];
  const eventIds = ids.length
    ? (db.prepare(`SELECT id FROM events WHERE asset_id IN (${ph})`)
        .all(...(ids as never[])) as { id: number }[]).map((row) => Number(row.id))
    : [];
  const unitPh = placeholders(unitIds.length);
  const eventPh = placeholders(eventIds.length);

  const tables: Record<string, TableSnapshot> = {
    assets: selectRows('assets', `id IN (${ph})`, ids),
    units: selectRows('units', `asset_id IN (${ph})`, ids),
    unit_tags: selectRows('unit_tags', `unit_id IN (${unitPh})`, unitIds),
    embeddings: selectRows('embeddings', `unit_id IN (${unitPh})`, unitIds),
    units_fts: selectRows('units_fts', `unit_id IN (${unitPh})`, unitIds),
    events: selectRows('events', `asset_id IN (${ph})`, ids),
    event_units: selectRows('event_units', `unit_id IN (${unitPh})`, unitIds),
    event_evidence: selectRows('event_evidence', `event_id IN (${eventPh})`, eventIds),
  };

  return {
    version: 1,
    createdAt: new Date().toISOString(),
    assetIds: ids,
    unitIds,
    tables,
  };
}

export class UndoConflictError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'UndoConflictError';
  }
}

const RESTORE_ORDER = [
  'assets',
  'units',
  'unit_tags',
  'embeddings',
  'units_fts',
  'events',
  'event_units',
  'event_evidence',
] as const;

function existingIds(table: string, ids: readonly number[]): number[] {
  if (!ids.length) return [];
  const db = getDb();
  const rows = db
    .prepare(`SELECT id FROM ${table} WHERE id IN (${placeholders(ids.length)})`)
    .all(...(ids as never[])) as { id: number }[];
  return rows.map((row) => Number(row.id));
}

/**
 * 把快照写回库。资产的 id 已被新入库复用时会拒绝，避免覆盖别人刚分析的数据。
 * 返回写回的行数统计。
 */
export function restoreSnapshot(snapshot: AssetSnapshot): Record<string, number> {
  const db = getDb();
  const assetIds = snapshot.tables.assets?.rows.map((row) => {
    const idx = snapshot.tables.assets.columns.indexOf('id');
    return Number(row[idx]);
  }) ?? [];
  const unitIds = snapshot.tables.units?.rows.map((row) => {
    const idx = snapshot.tables.units.columns.indexOf('id');
    return Number(row[idx]);
  }) ?? [];

  const clashAssets = existingIds('assets', assetIds);
  if (clashAssets.length) {
    throw new UndoConflictError(`资产 id ${clashAssets.join(', ')} 已被新数据占用，无法撤销`);
  }
  const clashUnits = existingIds('units', unitIds);
  if (clashUnits.length) {
    throw new UndoConflictError(`单元 id ${clashUnits.join(', ')} 已被新数据占用，无法撤销`);
  }

  const counts: Record<string, number> = {};
  db.exec('BEGIN IMMEDIATE');
  try {
    if (unitIds.length) {
      db.prepare(`DELETE FROM units_fts WHERE unit_id IN (${placeholders(unitIds.length)})`)
        .run(...(unitIds as never[]));
    }
    for (const table of RESTORE_ORDER) {
      const part = snapshot.tables[table];
      if (!part || !part.rows.length || !hasTable(table)) continue;
      const columns = part.columns.map((column) => `"${column}"`).join(', ');
      const marks = placeholders(part.columns.length);
      const statement = db.prepare(`INSERT OR REPLACE INTO ${table} (${columns}) VALUES (${marks})`);
      for (const row of part.rows) statement.run(...(row as never[]));
      counts[table] = part.rows.length;
    }
    db.exec('COMMIT');
  } catch (error) {
    try {
      db.exec('ROLLBACK');
    } catch {
      /* 回滚失败时保留原始错误 */
    }
    throw error;
  }
  return counts;
}

export function removeFiles(files: readonly string[]): number {
  let removed = 0;
  for (const file of files) {
    try {
      fs.rmSync(file, { force: true });
      removed += 1;
    } catch {
      /* 单个文件删不掉不影响整体撤销 */
    }
  }
  return removed;
}

export function snapshotPath(dir: string, jobId: string): string {
  return path.join(dir, `${jobId}.undo.json`);
}
