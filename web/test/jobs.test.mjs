import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'sv-jobs-test-'));
const dbFile = path.join(dir, 'semantic_vault.db');
process.env.SEMANTIC_VAULT_DB = dbFile;
process.env.SEMANTIC_VAULT_OUTPUT = dir;

const { makeTestDb } = await import('./fixtures.mjs');
makeTestDb(dbFile);

const { ProgressTracker, buildJobCommand, JobError } = await import('../src/lib/jobs.ts');
const { snapshotAssets, restoreSnapshot } = await import('../src/lib/trash.ts');
const { closeDb } = await import('../src/lib/db.ts');

test.after(() => {
  closeDb();
  for (const name of ['semantic_vault.db', 'semantic_vault.db-wal', 'semantic_vault.db-shm']) {
    try {
      fs.rmSync(path.join(dir, name), { force: true });
    } catch {
      /* 忽略 */
    }
  }
  try {
    fs.rmdirSync(dir);
  } catch {
    /* 目录非空就留着 */
  }
});

test('ProgressTracker：批量 analyze 的文件与单元进度合并成总百分比', () => {
  const tracker = new ProgressTracker();
  tracker.observe('INFO semantic_vault.cli: ===== [2/4] b.mp4 =====');
  assert.equal(tracker.progress.percent, 25);
  tracker.observe('INFO semantic_vault.pipeline: 单元 50/100 (50%) 已用 0:10');
  // (1/4 + 0.5/4) * 100 = 37.5，取整交给 UI
  assert.equal(tracker.progress.percent, 37.5);
  assert.equal(tracker.progress.label, '单元 50/100');
});

test('ProgressTracker：单文件时直接用单元百分比', () => {
  const tracker = new ProgressTracker();
  tracker.observe('INFO semantic_vault.pipeline: 单元 10/40 (25%) 已用 0:01');
  assert.equal(tracker.progress.percent, 25);
});

test('ProgressTracker：补描述 / 回填 / 缩略图 / 产物', () => {
  const tracker = new ProgressTracker();
  tracker.observe('INFO semantic_vault.cli: 补描述 10/50 (20%) 已用 0:02, 预计还需 0:08');
  assert.equal(tracker.progress.percent, 20);

  tracker.observe('INFO semantic_vault.backfill: 回填 a.mp4: 3/6 (2 条已写)');
  assert.equal(tracker.progress.percent, 50);

  tracker.observe('INFO semantic_vault.gallery: 缩略图进度: 200');
  assert.equal(tracker.progress.done, 200);
  assert.equal(tracker.progress.percent, null);

  tracker.observe('已导出 12 个单元到 output/a/units.csv');
  assert.deepEqual(tracker.artifacts, ['output/a/units.csv']);
});

test('buildJobCommand：入库参数与开关', () => {
  const built = buildJobCommand({
    kind: 'analyze',
    inputs: ['/tmp/a.mp4', '/tmp/b/'],
    resume: true,
    noCaption: true,
    noClap: true,
    extract: true,
    jobs: 4,
  });
  assert.deepEqual(built.args, [
    'analyze', '/tmp/a.mp4', '/tmp/b/',
    '--resume', '--no-caption', '--no-clap', '--extract', '-j', '4',
  ]);
  assert.equal(built.undoable, true);
});

test('buildJobCommand：caption / ocr-facts / export', () => {
  assert.deepEqual(
    buildJobCommand({ kind: 'caption', assetId: 9, limit: 100, redo: true }).args,
    ['caption', '9', '--limit', '100', '--redo'],
  );
  assert.deepEqual(
    buildJobCommand({ kind: 'ocr-facts', assetId: 9, limit: 20, force: true, jobs: 2 }).args,
    ['ocr-facts', '9', '--limit', '20', '--force', '-j', '2'],
  );
  assert.deepEqual(
    buildJobCommand({ kind: 'export', assetId: 9, format: 'json', tag: '人物' }).args,
    ['export', '9', '--format', 'json', '--tag', '人物'],
  );
});

test('buildJobCommand：删除必须带 -y，dry-run 不提供撤销', () => {
  const real = buildJobCommand({ kind: 'delete', assetIds: [3, 5] });
  assert.deepEqual(real.args, ['delete', '3', '5', '-y']);
  assert.equal(real.undoable, true);

  const dry = buildJobCommand({ kind: 'delete', assetIds: [3], dryRun: true });
  assert.deepEqual(dry.args, ['delete', '3', '-y', '--dry-run']);
  assert.equal(dry.undoable, false);
});

test('buildJobCommand：非法输入抛 JobError', () => {
  assert.throws(() => buildJobCommand({ kind: 'analyze', inputs: [] }), JobError);
  assert.throws(() => buildJobCommand({ kind: 'export' }), JobError);
  assert.throws(() => buildJobCommand({ kind: 'nope' }), JobError);
});

test('trash：删除资产后可完整恢复资产/单元/标签/FTS', () => {
  const db = new DatabaseSync(dbFile);
  const before = {
    assets: db.prepare('SELECT COUNT(*) AS c FROM assets').get().c,
    units: db.prepare('SELECT COUNT(*) AS c FROM units').get().c,
    tags: db.prepare('SELECT COUNT(*) AS c FROM unit_tags WHERE unit_id IN (1,2,3)').get().c,
    fts: db.prepare('SELECT COUNT(*) AS c FROM units_fts WHERE unit_id IN (1,2,3)').get().c,
  };

  const snapshot = snapshotAssets([1]);
  assert.equal(snapshot.tables.units.rows.length, 3);

  db.exec(`
    DELETE FROM units_fts WHERE unit_id IN (1,2,3);
    DELETE FROM unit_tags WHERE unit_id IN (1,2,3);
    DELETE FROM units WHERE asset_id = 1;
    DELETE FROM assets WHERE id = 1;
  `);
  assert.equal(db.prepare('SELECT COUNT(*) AS c FROM assets WHERE id = 1').get().c, 0);

  restoreSnapshot(snapshot);
  const after = {
    assets: db.prepare('SELECT COUNT(*) AS c FROM assets').get().c,
    units: db.prepare('SELECT COUNT(*) AS c FROM units').get().c,
    tags: db.prepare('SELECT COUNT(*) AS c FROM unit_tags WHERE unit_id IN (1,2,3)').get().c,
    fts: db.prepare('SELECT COUNT(*) AS c FROM units_fts WHERE unit_id IN (1,2,3)').get().c,
  };
  assert.deepEqual(after, before);
  db.close();
});
