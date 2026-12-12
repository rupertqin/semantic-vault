/**
 * node:sqlite 连接单例。
 *
 * 只连库、不建表：schema 与迁移归 Python 侧（semantic_vault.db）所有，
 * 这里多写一句 DDL 都可能与 `semantic-vault analyze` 的迁移逻辑打架。
 */
import fs from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import { dbExists, dbFile } from './env.ts';

export type SqlValue = string | number | bigint | null | Uint8Array;
export type Row = Record<string, unknown>;

export class DbMissingError extends Error {
  readonly code = 'DB_MISSING';
  readonly path: string;

  constructor(file: string) {
    super(`找不到数据库文件：${file}`);
    this.name = 'DbMissingError';
    this.path = file;
  }
}

let handle: DatabaseSync | null = null;

export function getDb(): DatabaseSync {
  if (handle) return handle;
  const file = dbFile();
  if (!dbExists()) throw new DbMissingError(file);
  if (!fs.existsSync(file)) throw new DbMissingError(file);
  const db = new DatabaseSync(file);
  // Python 侧开了 WAL；这里只需容忍并发写（analyze/retag 正在跑时）与保证外键。
  db.exec('PRAGMA busy_timeout = 5000');
  db.exec('PRAGMA foreign_keys = ON');
  handle = db;
  return db;
}

export function closeDb(): void {
  try {
    handle?.close();
  } catch {
    /* 已关闭/进程退出时忽略 */
  }
  handle = null;
}

/** 测试用：丢弃缓存连接，让下一次 getDb() 重新按环境变量打开。 */
export function resetDbForTests(): void {
  closeDb();
}

export function all<T = Row>(sql: string, ...params: SqlValue[]): T[] {
  return getDb().prepare(sql).all(...params) as unknown as T[];
}

export function one<T = Row>(sql: string, ...params: SqlValue[]): T | undefined {
  return getDb().prepare(sql).get(...params) as unknown as T | undefined;
}

export function run(sql: string, ...params: SqlValue[]): { changes: number; lastInsertRowid: number } {
  const result = getDb().prepare(sql).run(...params);
  return {
    changes: Number(result.changes ?? 0),
    lastInsertRowid: Number(result.lastInsertRowid ?? 0),
  };
}

/** SQLite 忙锁 -> 便于 API 映射成 409 的错误。 */
export class DbBusyError extends Error {
  readonly code = 'DB_BUSY';

  constructor(message = '数据库正被其他进程写入') {
    super(message);
    this.name = 'DbBusyError';
  }
}

export function isBusyError(error: unknown): boolean {
  const message = error instanceof Error ? `${error.name}: ${error.message}` : String(error);
  return /SQLITE_BUSY|database is locked|database table is locked/i.test(message);
}

export function withImmediateTx<T>(fn: () => T): T {
  const db = getDb();
  try {
    db.exec('BEGIN IMMEDIATE');
  } catch (error) {
    if (isBusyError(error)) throw new DbBusyError();
    throw error;
  }
  try {
    const result = fn();
    db.exec('COMMIT');
    return result;
  } catch (error) {
    try {
      db.exec('ROLLBACK');
    } catch {
      /* 事务可能已被 SQLite 自动回滚 */
    }
    if (isBusyError(error)) throw new DbBusyError();
    throw error;
  }
}
