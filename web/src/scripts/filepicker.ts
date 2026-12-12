/**
 * 入库文件选择器：服务端列目录（/api/fs），选中的绝对路径追加进 analyze 的
 * inputs 文本域。浏览器原生 <input type="file"> 拿不到绝对路径，所以自己做一个。
 */
import { toast } from './shell.ts';

interface FsEntry {
  name: string;
  path: string;
  kind: 'dir' | 'video' | 'audio' | 'image';
  sizeLabel: string;
}

interface FsListing {
  dir: string;
  parent: string | null;
  entries: FsEntry[];
  truncated: boolean;
  skippedFiles: number;
  roots: { label: string; path: string }[];
}

const KIND_LABEL: Record<string, string> = {
  video: '视频',
  audio: '音频',
  image: '图片',
};

const dialog = document.querySelector<HTMLDialogElement>('[data-picker]');
const textarea = document.querySelector<HTMLTextAreaElement>('[data-job-form] [name="inputs"]');
const openButton = document.querySelector<HTMLButtonElement>('[data-pick-open]');

const pathInput = dialog?.querySelector<HTMLInputElement>('[data-picker-path]') ?? null;
const pathForm = dialog?.querySelector<HTMLFormElement>('[data-picker-form]') ?? null;
const rootsBox = dialog?.querySelector<HTMLElement>('[data-picker-roots]') ?? null;
const crumbBox = dialog?.querySelector<HTMLElement>('[data-picker-crumb]') ?? null;
const listBox = dialog?.querySelector<HTMLUListElement>('[data-picker-list]') ?? null;
const statusLine = dialog?.querySelector<HTMLElement>('[data-picker-status]') ?? null;
const pickedLine = dialog?.querySelector<HTMLElement>('[data-picker-picked]') ?? null;
const addButton = dialog?.querySelector<HTMLButtonElement>('[data-picker-add]') ?? null;
const addDirButton = dialog?.querySelector<HTMLButtonElement>('[data-picker-add-dir]') ?? null;
const clearButton = dialog?.querySelector<HTMLButtonElement>('[data-picker-clear]') ?? null;
const hiddenToggle = dialog?.querySelector<HTMLInputElement>('[data-picker-hidden]') ?? null;

/** 已选路径 → 显示名（跨目录翻页时保留）。 */
const picked = new Map<string, string>();
let currentDir: string | null = null;
let loading = false;

function setStatus(text: string): void {
  if (statusLine) statusLine.textContent = text;
}

function renderPicked(): void {
  const count = picked.size;
  if (pickedLine) pickedLine.textContent = count ? `已选 ${count} 项` : '未选择';
  if (addButton) addButton.disabled = count === 0;
  if (clearButton) clearButton.disabled = count === 0;
}

function toggle(entry: FsEntry, on: boolean): void {
  if (on) picked.set(entry.path, entry.name);
  else picked.delete(entry.path);
  renderPicked();
}

function rowFor(entry: FsEntry): HTMLLIElement {
  const row = document.createElement('li');
  row.className = 'picker__row';
  row.dataset.path = entry.path;

  const check = document.createElement('input');
  check.type = 'checkbox';
  check.className = 'picker__check';
  check.checked = picked.has(entry.path);
  check.setAttribute('aria-label', `选择 ${entry.name}`);
  if (check.checked) row.classList.add('is-picked');

  const name = document.createElement('button');
  name.type = 'button';
  name.className = entry.kind === 'dir' ? 'picker__enter picker__enter--dir' : 'picker__enter';
  name.textContent = entry.kind === 'dir' ? `${entry.name}/` : entry.name;
  name.title = entry.path;

  const meta = document.createElement('span');
  meta.className = 'picker__meta';
  meta.textContent =
    entry.kind === 'dir' ? '目录' : `${KIND_LABEL[entry.kind] ?? ''} · ${entry.sizeLabel}`;

  const sync = (on: boolean) => {
    check.checked = on;
    row.classList.toggle('is-picked', on);
    toggle(entry, on);
  };

  if (entry.kind === 'dir') {
    name.addEventListener('click', () => void load(entry.path));
  } else {
    // 文件行点名字等同于勾选，少一次精准点击
    name.addEventListener('click', () => sync(!check.checked));
  }
  check.addEventListener('change', () => sync(check.checked));

  row.append(check, name, meta);
  return row;
}

function crumbButton(label: string, target: string): HTMLButtonElement {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'picker__crumb-item';
  button.textContent = label;
  button.title = target;
  button.addEventListener('click', () => void load(target));
  return button;
}

function renderCrumb(listing: FsListing): void {
  if (!crumbBox) return;
  crumbBox.textContent = '';
  if (listing.parent) crumbBox.appendChild(crumbButton('↑ 上级', listing.parent));

  if (listing.dir.startsWith('/')) crumbBox.appendChild(crumbButton('/', '/'));

  const parts = listing.dir.split('/').filter(Boolean);
  let acc = '';
  for (const part of parts) {
    acc += `/${part}`;
    const sep = document.createElement('span');
    sep.className = 'picker__crumb-sep';
    sep.textContent = '/';
    crumbBox.appendChild(sep);
    crumbBox.appendChild(crumbButton(part, acc));
  }
}

function renderRoots(listing: FsListing): void {
  if (!rootsBox) return;
  rootsBox.textContent = '';
  for (const root of listing.roots) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'picker__root';
    button.textContent = root.label;
    button.title = root.path;
    button.disabled = root.path === listing.dir;
    button.addEventListener('click', () => void load(root.path));
    rootsBox.appendChild(button);
  }
}

function renderListing(listing: FsListing): void {
  currentDir = listing.dir;
  if (pathInput) pathInput.value = listing.dir;
  renderRoots(listing);
  renderCrumb(listing);

  if (listBox) {
    listBox.textContent = '';
    if (!listing.entries.length) {
      const empty = document.createElement('li');
      empty.className = 'picker__empty';
      empty.textContent = '这个目录里没有子目录或媒体文件';
      listBox.appendChild(empty);
    } else {
      for (const entry of listing.entries) listBox.appendChild(rowFor(entry));
    }
  }

  const dirCount = listing.entries.filter((entry) => entry.kind === 'dir').length;
  const fileCount = listing.entries.length - dirCount;
  const notes = [`${dirCount} 个目录`, `${fileCount} 个媒体文件`];
  if (listing.skippedFiles) notes.push(`${listing.skippedFiles} 个非媒体文件已隐藏`);
  if (listing.truncated) notes.push('条目过多，只显示前 800 项');
  setStatus(notes.join(' · '));
}

async function load(dir?: string | null): Promise<void> {
  if (!dialog || loading) return;
  loading = true;
  setStatus('读取中…');
  try {
    const params = new URLSearchParams();
    if (dir) params.set('dir', dir);
    if (hiddenToggle?.checked) params.set('hidden', '1');
    const query = params.toString();
    const response = await fetch(`/api/fs${query ? `?${query}` : ''}`, { cache: 'no-store' });
    const data = (await response.json().catch(() => ({}))) as Partial<FsListing> & { error?: string };
    if (!response.ok || !data.dir) {
      setStatus(data.error ?? '读取目录失败');
      return;
    }
    renderListing(data as FsListing);
  } catch (error) {
    setStatus(`读取目录失败：${error instanceof Error ? error.message : String(error)}`);
  } finally {
    loading = false;
  }
}

/** 打开时优先落在文本域里已有的路径上，其次是上次浏览的位置。 */
function guessStart(): string | null {
  const lines = (textarea?.value ?? '')
    .split(/\n+/)
    .map((line) => line.trim())
    .filter(Boolean);
  const fromText = lines.find((line) => line.startsWith('/') || line.startsWith('~'));
  return fromText ?? currentDir;
}

/** 把路径追加进 inputs：去重、保留用户手工写的行。 */
function appendInputs(paths: string[]): number {
  if (!textarea) return 0;
  const existing = new Set(
    textarea.value
      .split(/\n+/)
      .map((line) => line.trim())
      .filter(Boolean),
  );
  let added = 0;
  const lines = textarea.value.trim() ? textarea.value.replace(/\s+$/, '').split('\n') : [];
  for (const target of paths) {
    if (existing.has(target)) continue;
    existing.add(target);
    lines.push(target);
    added += 1;
  }
  if (added) textarea.value = lines.join('\n');
  return added;
}

function openPicker(): void {
  if (!dialog) return;
  renderPicked();
  if (typeof dialog.showModal === 'function') dialog.showModal();
  else dialog.setAttribute('open', 'open');
  void load(guessStart());
}

openButton?.addEventListener('click', openPicker);

dialog?.querySelector('[data-picker-close]')?.addEventListener('click', () => dialog.close());

pathForm?.addEventListener('submit', (event) => {
  event.preventDefault();
  void load(pathInput?.value ?? '');
});

addButton?.addEventListener('click', () => {
  const added = appendInputs([...picked.keys()]);
  if (!added) {
    toast('这些路径已经在列表里了', { kind: 'error' });
    return;
  }
  toast(`已添加 ${added} 个路径`, { kind: 'ok' });
  dialog?.close();
});

addDirButton?.addEventListener('click', () => {
  if (!currentDir) return;
  const added = appendInputs([currentDir]);
  if (!added) {
    toast('这个目录已经在列表里了', { kind: 'error' });
    return;
  }
  toast('已添加目录（整个目录会被递归入库）', { kind: 'ok' });
  dialog?.close();
});

hiddenToggle?.addEventListener('change', () => {
  void load(currentDir);
});

clearButton?.addEventListener('click', () => {
  picked.clear();
  if (listBox) {
    for (const row of Array.from(listBox.querySelectorAll<HTMLElement>('.picker__row'))) {
      row.classList.remove('is-picked');
      const check = row.querySelector<HTMLInputElement>('input[type="checkbox"]');
      if (check) check.checked = false;
    }
  }
  renderPicked();
});
