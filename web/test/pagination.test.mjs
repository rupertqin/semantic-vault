import test from 'node:test';
import assert from 'node:assert/strict';

const { pageCount, pageOverflow, applyParams, href } = await import('../src/lib/url.ts');

test('pageCount：按总数与每页条数算总页数，至少 1 页', () => {
  assert.equal(pageCount(0, 24), 1);
  assert.equal(pageCount(1, 24), 1);
  assert.equal(pageCount(24, 24), 1);
  assert.equal(pageCount(25, 24), 2);
  assert.equal(pageCount(240, 24), 10);
  assert.equal(pageCount(241, 24), 11);
  // 非法 pageSize 不产生 0/Infinity
  assert.equal(pageCount(10, 0), 10);
  // 负总数容错
  assert.equal(pageCount(-5, 24), 1);
});

test('pageOverflow：只有越过末页才返回应跳转的页码', () => {
  assert.equal(pageOverflow(1, 240, 24), null);
  assert.equal(pageOverflow(10, 240, 24), null);
  assert.equal(pageOverflow(11, 240, 24), 10);
  assert.equal(pageOverflow(999, 240, 24), 10);
  // 空结果只有第 1 页
  assert.equal(pageOverflow(1, 0, 30), null);
  assert.equal(pageOverflow(3, 0, 30), 1);
});

test('page 跳转链接保留筛选条件、只改 page', () => {
  const params = new URLSearchParams('q=夜晚&tag=%E6%A3%AE%E6%9E%97&page=9');
  const next = applyParams(params, { page: '2' }, { resetPage: false });
  assert.equal(href('/', next), '/?q=%E5%A4%9C%E6%99%9A&tag=%E6%A3%AE%E6%9E%97&page=2');
  // 首页回到干净 URL（page=1 仍会保留，但不会影响结果）
  const first = applyParams(params, { page: '1' }, { resetPage: false });
  assert.equal(href('/', first), '/?q=%E5%A4%9C%E6%99%9A&tag=%E6%A3%AE%E6%9E%97&page=1');
  // 筛选变更默认清掉 page，回到第一页
  const filtered = applyParams(params, { kind: 'video' });
  assert.equal(filtered.get('page'), null);
  assert.equal(filtered.get('q'), '夜晚');
});
