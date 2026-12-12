import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'sv-web-test-'));
const dbFile = path.join(dir, 'semantic_video.db');
process.env.SEMANTIC_VIDEO_DB = dbFile;
process.env.SEMANTIC_VIDEO_OUTPUT = dir;

const { makeTestDb } = await import('./fixtures.mjs');
makeTestDb(dbFile);

/** 直接读 tags 行（write.ts 的返回只有 tagId，维度键要自己核）。 */
function tagRow(tagId) {
  const conn = new DatabaseSync(dbFile, { readOnly: true });
  try {
    return conn
      .prepare('SELECT name, category, dimension_key FROM tags WHERE id = ?')
      .get(Number(tagId));
  } finally {
    conn.close();
  }
}

const Q = await import('../src/lib/queries.ts');
const W = await import('../src/lib/write.ts');
const { closeDb } = await import('../src/lib/db.ts');

test.after(() => {
  closeDb();
  for (const name of ['semantic_video.db', 'semantic_video.db-wal', 'semantic_video.db-shm']) {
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

test('stats：按类型统计资产与单元数', () => {
  const s = Q.stats();
  assert.equal(s.video, 1);
  assert.equal(s.audio, 1);
  assert.equal(s.image, 1);
  assert.equal(s.units, 5);
  assert.equal(s.ads, 1);
});

test('listAssets：类型过滤、标签 AND、has_more', () => {
  assert.equal(Q.listAssets({}).items.length, 3);
  const video = Q.listAssets({ kind: 'video' });
  assert.equal(video.items.length, 1);
  assert.equal(video.items[0].name, 'a.mp4');
  assert.equal(video.items[0].unit_count, 3);

  const byTag = Q.listAssets({ tags: ['夜晚'] });
  assert.deepEqual(byTag.items.map((item) => item.id), [1]);

  const page = Q.listAssets({ limit: 2 });
  assert.equal(page.items.length, 2);
  assert.equal(page.hasMore, true);
  // total 是「同筛选条件」的总数，与 limit/offset 无关（分页器算总页数用）
  assert.equal(page.total, 3);
  assert.equal(Q.listAssets({}).total, 3);
  assert.equal(Q.listAssets({ kind: 'audio' }).total, 1);
  assert.equal(Q.listAssets({ q: '不存在的东西' }).total, 0);
});

test('searchUnits：中文双字命中描述，并按 bm25 返回', () => {
  const result = Q.searchUnits({ q: '夜晚' });
  const ids = result.items.map((item) => item.id);
  assert.ok(ids.includes(1));
  assert.ok(result.items.every((item) => Array.isArray(item.tags)));
});

test('searchUnits：同义词扩展（深夜 -> 夜晚）', () => {
  const ids = Q.searchUnits({ q: '深夜' }).items.map((item) => item.id);
  assert.ok(ids.includes(1));
});

test('searchUnits：标签 AND、类型、时长与排除广告', () => {
  assert.deepEqual(Q.searchUnits({ tags: ['夜晚', '孤独'] }).items.map((i) => i.id), [1]);
  assert.deepEqual(Q.searchUnits({ tags: ['夜晚', '人物'] }).items.map((i) => i.id), [1]);
  assert.deepEqual(Q.searchUnits({ tags: ['夜晚', '森林'] }).items.map((i) => i.id), []);

  assert.deepEqual(Q.searchUnits({ kind: 'image' }).items.map((i) => i.id), [4]);
  assert.deepEqual(Q.searchUnits({ minDuration: 9 }).items.map((i) => i.id), [1, 3, 5]);

  const withAds = Q.searchUnits({}).items.map((i) => i.id);
  assert.ok(withAds.includes(2));
  const noAds = Q.searchUnits({ excludeAds: true }).items.map((i) => i.id);
  assert.ok(!noAds.includes(2));
});

test('searchUnits：分页多取一条判断 hasMore，并给出总数', () => {
  const first = Q.searchUnits({ limit: 2 });
  assert.equal(first.items.length, 2);
  assert.equal(first.hasMore, true);
  const second = Q.searchUnits({ limit: 2, offset: 4 });
  assert.equal(second.items.length, 1);
  assert.equal(second.hasMore, false);
  // 两页的 total 相同（总数与翻页无关），且等于不加 limit 时的条数
  assert.equal(first.total, 5);
  assert.equal(second.total, 5);
  assert.equal(Q.searchUnits({}).total, Q.searchUnits({}).items.length);
  // 命中 0 时 total 也是 0，分页器据此隐藏
  assert.equal(Q.searchUnits({ tags: ['夜晚', '森林'] }).total, 0);
});

test('searchUnits：FTS / 单字 LIKE 兜底路径的 total 与结果条数一致', () => {
  const fts = Q.searchUnits({ q: '夜晚' });
  assert.equal(fts.total, fts.items.length);
  assert.equal(fts.total, 1);

  // 只有单字时走 LIKE 兜底，count 必须走同一条路径
  const single = Q.searchUnits({ q: '夜' });
  assert.ok(single.total >= 1);
  assert.equal(single.total, single.items.length);

  // 兜底也没命中：total 0（不能因为 count 走别的路径而虚报）
  assert.equal(Q.searchUnits({ q: '雾' }).total, 0);
  // 同义词扩展后的 OR 路径
  assert.equal(Q.searchUnits({ q: '深夜' }).total, Q.searchUnits({ q: '深夜' }).items.length);
});

test('searchUnits：OCR 与标签也参与检索', () => {
  const ocr = Q.searchUnits({ q: 'SHANGHAI' }).items.map((i) => i.id);
  assert.ok(ocr.includes(1));
  const tag = Q.searchUnits({ q: '森林' }).items.map((i) => i.id);
  assert.ok(tag.includes(3));
});

test('searchUnits：单字走 LIKE 兜底', () => {
  const ids = Q.searchUnits({ q: '雾' }).items.map((i) => i.id);
  assert.deepEqual(ids, []);
  const hit = Q.searchUnits({ q: '夜' }).items.map((i) => i.id);
  assert.ok(hit.includes(1));
});

test('searchUnits：单字词与双字词混排时 LIKE 条件参与 AND', () => {
  // 「夜晚」走 FTS，「雾」只能 LIKE 兜底；两者必须同时满足（与 Python search_units 同口径）。
  assert.deepEqual(Q.searchUnits({ q: '夜晚 雾' }).items.map((i) => i.id), []);
  assert.ok(Q.searchUnits({ q: '夜晚 街道' }).items.map((i) => i.id).includes(1));
});

test('getUnit：详情含标签、特征与邻居', () => {
  const unit = Q.getUnit(1);
  assert.ok(unit);
  assert.equal(unit.asset_name, 'a.mp4');
  assert.equal(unit.tags.length, 3);
  assert.equal(unit.neighbors.prev, null);
  assert.equal(unit.neighbors.next, 2);
  assert.equal(unit.features?.brightness, 42.5);
  // 多帧证据透传到前端(抽屉用它渲染 "2/3"); 没有证据的标签保持 null, 不造假置信度
  const withEvidence = unit.tags.find((tag) => tag.supportCount === 2);
  assert.equal(withEvidence?.frameCount, 3);
  assert.ok(unit.tags.some((tag) => tag.supportCount === null));
});

test('listUnitsOfAsset：按标签过滤', () => {
  const result = Q.listUnitsOfAsset(1, { tag: '森林' });
  assert.deepEqual(result.items.map((i) => i.id), [3]);
  assert.equal(result.total, 1);
  assert.equal(Q.listUnitsOfAsset(1).total, 3);
  assert.equal(Q.listUnitsOfAsset(1, { limit: 1 }).hasMore, true);
});

test('addUserTag：写 source=user 并同步 FTS', () => {
  const result = W.addUserTag(1, '测试标签');
  assert.equal(result.source, 'user');
  const unit = Q.getUnit(1);
  assert.ok(unit.tags.some((tag) => tag.name === '测试标签' && tag.source === 'user'));
  const fts = Q.searchUnits({ q: '测试标签' }).items.map((i) => i.id);
  assert.ok(fts.includes(1));
});

test('removeUserTag：机器标签不可删，人工标签可删', () => {
  const machine = W.removeUserTag(1, '夜晚');
  assert.equal(machine.removed, false);
  assert.equal(machine.reason, 'machine');

  const user = W.removeUserTag(1, '测试标签');
  assert.equal(user.removed, true);
  const unit = Q.getUnit(1);
  assert.ok(!unit.tags.some((tag) => tag.name === '测试标签'));
});

test('updateUserDescription：写 user 来源、可重复修改并重建索引', () => {
  W.updateUserDescription(1, '人工描述 夜晚 街道');
  let unit = Q.getUnit(1);
  assert.equal(unit.description_source, 'user');
  assert.equal(unit.description, '人工描述 夜晚 街道');
  const hit = Q.searchUnits({ q: '人工描述' }).items.map((i) => i.id);
  assert.ok(hit.includes(1));

  W.updateUserDescription(1, '再改一次 孤独');
  unit = Q.getUnit(1);
  assert.equal(unit.description, '再改一次 孤独');
  assert.ok(Q.searchUnits({ q: '人工描述' }).items.map((i) => i.id).length === 0);
});

test('addUserTag：空名字/超长名字被拒绝', () => {
  assert.throws(() => W.addUserTag(1, '   '), /不能为空/);
  assert.throws(() => W.addUserTag(1, 'x'.repeat(40)), /过长/);
});

test('addUserTag：新标签落在单元所属素材的维度里（不留空 dimension_key）', () => {
  const probes = [
    [1, 'video.other'],   // 视频单元
    [4, 'image.other'],   // 图片单元
    [5, 'audio.other'],   // 音频单元
  ];
  for (const [unitId, expected] of probes) {
    const { tagId } = W.addUserTag(unitId, `维度测试${unitId}`);
    const row = tagRow(tagId);
    assert.equal(row.dimension_key, expected);
    assert.equal(row.category, '其他');
  }
});

test('addUserTag：同名标签按 scope 复用，不会挂到别的维度那一行', () => {
  // 「孤独」预置在 video.emotion；给音频单元加同名标签必须另建 audio.* 行
  const video = W.addUserTag(1, '孤独');
  const videoRow = tagRow(video.tagId);
  assert.equal(videoRow.dimension_key, 'video.emotion');

  const audio = W.addUserTag(5, '孤独');
  const audioRow = tagRow(audio.tagId);
  assert.notEqual(audio.tagId, video.tagId);
  assert.match(audioRow.dimension_key, /^audio\./);
});
