import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const { mediaKind, expandPath, listDir, fsRoots } = await import('../src/lib/files.ts');
const { repoRoot } = await import('../src/lib/env.ts');

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'sv-files-test-'));

test.after(() => {
  fs.rmSync(dir, { recursive: true, force: true });
});

/** 造一棵固定的小目录树：2 个子目录 + 3 个媒体文件 + 1 个文本 + 1 个隐藏文件。 */
function fixture() {
  const root = fs.mkdtempSync(path.join(dir, 'tree-'));
  fs.mkdirSync(path.join(root, 'b-sub'));
  fs.mkdirSync(path.join(root, 'a-sub'));
  fs.writeFileSync(path.join(root, '10-clip.mp4'), 'x');
  fs.writeFileSync(path.join(root, '2-clip.MOV'), 'xx');
  fs.writeFileSync(path.join(root, 'note.txt'), 'x');
  fs.writeFileSync(path.join(root, '.hidden.mp4'), 'x');
  return root;
}

test('mediaKind：与 media.py 的扩展名表一致，大小写不敏感', () => {
  assert.equal(mediaKind('a.mp4'), 'video');
  assert.equal(mediaKind('a.MOV'), 'video');
  assert.equal(mediaKind('a.m4a'), 'audio');
  assert.equal(mediaKind('a.HEIC'), 'image');
  assert.equal(mediaKind('a.txt'), null);
  assert.equal(mediaKind('noext'), null);
});

test('expandPath：~ 展开到主目录，相对路径按仓库根解析', () => {
  assert.equal(expandPath('~'), os.homedir());
  assert.equal(expandPath('~/Movies'), path.join(os.homedir(), 'Movies'));
  assert.equal(expandPath('output'), path.join(repoRoot(), 'output'));
  assert.equal(expandPath('  /tmp/  '), '/tmp');
});

test('listDir：目录在前、自然排序、只留媒体文件、跳过隐藏项', () => {
  const root = fixture();
  const listing = listDir(root);

  assert.equal(listing.dir, root);
  assert.equal(listing.parent, dir);
  assert.deepEqual(
    listing.entries.map((entry) => entry.name),
    ['a-sub', 'b-sub', '2-clip.MOV', '10-clip.mp4'],
  );
  assert.equal(listing.entries[0].kind, 'dir');
  assert.equal(listing.entries[0].sizeLabel, '');
  assert.equal(listing.entries[2].kind, 'video');
  assert.equal(listing.entries[2].sizeLabel, '2 B');
  assert.equal(listing.skippedFiles, 1, 'note.txt 应被计数但不出现');
  assert.equal(listing.truncated, false);
});

test('listDir：showHidden 才显示点文件', () => {
  const root = fixture();
  const names = listDir(root, { showHidden: true }).entries.map((entry) => entry.name);
  assert.ok(names.includes('.hidden.mp4'));
});

test('listDir：传入文件路径时落到它的父目录', () => {
  const root = fixture();
  const listing = listDir(path.join(root, '10-clip.mp4'));
  assert.equal(listing.dir, root);
  assert.ok(listing.entries.some((entry) => entry.name === '10-clip.mp4'));
});

test('listDir：~ 与相对路径可用', () => {
  assert.equal(listDir('~').dir, os.homedir());
  const listing = listDir('web/src/lib');
  assert.ok(listing.dir.endsWith(path.join('web', 'src', 'lib')));
});

test('listDir：超过 limit 时标记 truncated 并截断', () => {
  const root = fixture();
  const listing = listDir(root, { limit: 2 });
  assert.equal(listing.entries.length, 2);
  assert.equal(listing.truncated, true);
});

test('listDir：目录不存在 / 不是目录时给出可读错误', () => {
  assert.throws(() => listDir(path.join(dir, 'missing')), /目录不存在/);
  const file = path.join(dir, 'plain.txt');
  fs.writeFileSync(file, 'x');
  // 文件路径会退回父目录，不会报错；不存在的路径才报错
  assert.equal(listDir(file).dir, dir);
});

test('fsRoots：只返回存在的起点', () => {
  const roots = fsRoots();
  assert.ok(roots.length > 0);
  for (const root of roots) {
    assert.ok(fs.existsSync(root.path), `${root.label} 指向不存在的路径`);
    assert.ok(root.label.length > 0);
  }
  assert.ok(roots.some((root) => root.label === '主目录'));
});
