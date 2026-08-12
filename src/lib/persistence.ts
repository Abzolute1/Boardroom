import { BaseDirectory, exists, mkdir, readTextFile, remove, rename, writeTextFile } from "@tauri-apps/plugin-fs";

/**
 * JSON file persistence in the Tauri app data dir (§9).
 * Corruption handling: an unparseable file is renamed to `{name}.broken.json`
 * and the caller gets `null` — the app starts fresh, never crashes.
 */

const DIR = BaseDirectory.AppData;

async function ensureDir(): Promise<void> {
  try {
    await mkdir("", { baseDir: DIR, recursive: true });
  } catch {
    // already exists
  }
}

export async function readJson<T>(name: string): Promise<T | null> {
  try {
    if (!(await exists(name, { baseDir: DIR }))) return null;
    const text = await readTextFile(name, { baseDir: DIR });
    return JSON.parse(text) as T;
  } catch (e) {
    console.warn(`[persistence] ${name} unreadable, backing up as broken`, e);
    try {
      await rename(name, `${name}.broken.json`, { oldPathBaseDir: DIR, newPathBaseDir: DIR });
    } catch {
      // best effort
    }
    return null;
  }
}

export async function writeJson(name: string, value: unknown): Promise<void> {
  await ensureDir();
  await writeTextFile(name, JSON.stringify(value, null, 2), { baseDir: DIR });
}

export async function appendJsonArray<T>(name: string, entry: T): Promise<void> {
  const existing = (await readJson<T[]>(name)) ?? [];
  existing.push(entry);
  await writeJson(name, existing);
}

export async function deleteFile(name: string): Promise<void> {
  try {
    await remove(name, { baseDir: DIR });
  } catch {
    // didn't exist
  }
}

/** Simple trailing-edge debounce for write-on-change (500ms per §9). */
export function debounce<A extends unknown[]>(fn: (...args: A) => void, ms: number): (...args: A) => void {
  let timer: ReturnType<typeof setTimeout> | undefined;
  return (...args: A) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
}
