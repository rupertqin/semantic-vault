import test from 'node:test';
import assert from 'node:assert/strict';

const { summarizePrevalence, DEFAULT_PRIOR } = await import('../src/lib/tagstats.ts');

const close = (actual, expected, eps = 1e-9) =>
  assert.ok(Math.abs(actual - expected) < eps, `${actual} != ${expected}`);

test('summarizePrevalence：空输入全为 0，不产生 NaN', () => {
  const result = summarizePrevalence([], 1000);
  assert.deepEqual(result, {
    unitCount: 0,
    assetCount: 0,
    unitPrevalence: 0,
    assetMeanPrevalence: 0,
    shrunkPrevalence: 0,
  });
});

test('summarizePrevalence：scope 为 0 时不除零', () => {
  const result = summarizePrevalence([{ k: 3, n: 3 }], 0);
  assert.equal(result.unitPrevalence, 0);
  assert.equal(result.shrunkPrevalence, 0);
});

test('summarizePrevalence：单资产时三个口径都等于真实比例', () => {
  // 5/20 = 0.25，p0 也等于 0.25，收缩后不变
  const result = summarizePrevalence([{ k: 5, n: 20 }], 20);
  assert.equal(result.unitCount, 5);
  assert.equal(result.assetCount, 1);
  close(result.unitPrevalence, 0.25);
  close(result.assetMeanPrevalence, 0.25);
  close(result.shrunkPrevalence, 0.25);
});

test('summarizePrevalence：单单元素材的 100% 会被收缩拉回全局基准', () => {
  // 全局基准 1/1000 = 0.1%，一个只有 1 个单元且命中的短素材
  const p0 = 1 / 1000;
  const result = summarizePrevalence([{ k: 1, n: 1 }], 1000);
  close(result.assetMeanPrevalence, 1);
  const expected = (1 + DEFAULT_PRIOR * p0) / (1 + DEFAULT_PRIOR);
  close(result.shrunkPrevalence, expected);
  assert.ok(result.shrunkPrevalence < 0.2, '收缩后应远小于 100%');
});

test('summarizePrevalence：长片几乎不被收缩，短素材被明显收缩', () => {
  const rows = [
    { k: 300, n: 1000 }, // 长片 30%
    { k: 1, n: 2 }, // 短素材 50%
  ];
  const scopeUnits = 1002;
  const result = summarizePrevalence(rows, scopeUnits);
  const p0 = 301 / 1002;
  const long = (300 + DEFAULT_PRIOR * p0) / (1000 + DEFAULT_PRIOR);
  const short = (1 + DEFAULT_PRIOR * p0) / (2 + DEFAULT_PRIOR);
  close(result.shrunkPrevalence, (long + short) / 2);
  assert.ok(Math.abs(long - 0.3) < 0.002, '长片收缩幅度应可忽略');
  close(result.assetMeanPrevalence, (0.3 + 0.5) / 2);
});

test('summarizePrevalence：α 越大越贴近全局基准', () => {
  const rows = [
    { k: 1, n: 1 },
    { k: 0, n: 200 },
  ];
  const scopeUnits = 201;
  const p0 = 1 / 201;
  const small = summarizePrevalence(rows, scopeUnits, 1).shrunkPrevalence;
  const large = summarizePrevalence(rows, scopeUnits, 50).shrunkPrevalence;
  assert.ok(Math.abs(large - p0) < Math.abs(small - p0), 'α 越大越接近基准');
});

test('summarizePrevalence：α=0 时退化为裸平均，不出现 NaN', () => {
  const rows = [
    { k: 1, n: 4 },
    { k: 0, n: 4 },
  ];
  const result = summarizePrevalence(rows, 8, 0);
  close(result.shrunkPrevalence, result.assetMeanPrevalence);
  assert.ok(Number.isFinite(summarizePrevalence([{ k: 0, n: 0 }], 8, 0).shrunkPrevalence));
});

test('summarizePrevalence：unitCount 是各资产之和（单元只属于一个资产）', () => {
  const result = summarizePrevalence(
    [
      { k: 2, n: 5 },
      { k: 3, n: 7 },
    ],
    12,
  );
  assert.equal(result.unitCount, 5);
  assert.equal(result.assetCount, 2);
  close(result.unitPrevalence, 5 / 12);
});
