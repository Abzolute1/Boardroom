import { beforeEach, describe, expect, it } from "vitest";
import { DEBUG_BUFFER_CAP, reportDebug, useDebugStore } from "../lib/debug";

/**
 * Debug store unit tests: ring-buffer cap, disabled no-op, live search stats.
 * The store is import-safe with no mocks (no Tauri / engine dependencies).
 */

describe("debug store", () => {
  beforeEach(() => {
    useDebugStore.getState().clear();
    useDebugStore.getState().setEnabled(false);
  });

  it("reportDebug is a no-op while debug mode is off", () => {
    reportDebug({ category: "system", summary: "should not be recorded" });
    expect(useDebugStore.getState().entries).toEqual([]);
  });

  it("appends entries with a timestamp when enabled", () => {
    useDebugStore.getState().setEnabled(true);
    const before = Date.now();
    reportDebug({ category: "maia", summary: "Maia running on CUDA", detail: { device: "cuda" } });
    const entries = useDebugStore.getState().entries;
    expect(entries).toHaveLength(1);
    expect(entries[0].category).toBe("maia");
    expect(entries[0].summary).toBe("Maia running on CUDA");
    expect(entries[0].detail).toEqual({ device: "cuda" });
    expect(entries[0].ts).toBeGreaterThanOrEqual(before);
  });

  it("stops recording again when disabled", () => {
    useDebugStore.getState().setEnabled(true);
    reportDebug({ category: "timing", summary: "one" });
    useDebugStore.getState().setEnabled(false);
    reportDebug({ category: "timing", summary: "two" });
    const entries = useDebugStore.getState().entries;
    expect(entries).toHaveLength(1);
    expect(entries[0].summary).toBe("one");
  });

  it("caps the ring buffer at 200 entries, dropping the oldest", () => {
    useDebugStore.getState().setEnabled(true);
    for (let i = 0; i < DEBUG_BUFFER_CAP + 25; i++) {
      reportDebug({ category: "stockfish", summary: `entry ${i}` });
    }
    const entries = useDebugStore.getState().entries;
    expect(entries).toHaveLength(DEBUG_BUFFER_CAP);
    // Oldest entries were evicted; the buffer holds the newest 200.
    expect(entries[0].summary).toBe("entry 25");
    expect(entries.at(-1)!.summary).toBe(`entry ${DEBUG_BUFFER_CAP + 24}`);
  });

  it("tracks live search stats per engine", () => {
    useDebugStore.getState().setLatest("play", { depth: 18, scoreCp: 42, mateIn: null, nodes: 1_250_000, nps: 850_000 });
    useDebugStore.getState().setLatest("analysis", { depth: 14, scoreCp: null, mateIn: 3 });
    const { latest } = useDebugStore.getState();
    expect(latest.play).toMatchObject({ depth: 18, scoreCp: 42, mateIn: null, nodes: 1_250_000, nps: 850_000 });
    expect(latest.analysis).toMatchObject({ depth: 14, scoreCp: null, mateIn: 3 });
    expect(latest.play!.updatedAt).toBeGreaterThan(0);
    // Updating one side leaves the other intact.
    useDebugStore.getState().setLatest("play", { depth: 19, scoreCp: 40, mateIn: null });
    const after = useDebugStore.getState().latest;
    expect(after.play!.depth).toBe(19);
    expect(after.analysis!.mateIn).toBe(3);
  });

  it("clear empties entries and live stats", () => {
    useDebugStore.getState().setEnabled(true);
    reportDebug({ category: "book", summary: "book hit" });
    useDebugStore.getState().setLatest("play", { depth: 5, scoreCp: 0, mateIn: null });
    useDebugStore.getState().clear();
    const s = useDebugStore.getState();
    expect(s.entries).toEqual([]);
    expect(s.latest).toEqual({ analysis: null, play: null });
  });
});
