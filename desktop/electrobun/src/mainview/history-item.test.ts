import { describe, expect, test } from "bun:test";

import { renderHistoryItem, type TranscriptHistoryItem } from "./history-item";

function historyItem(metadata: Record<string, unknown>): TranscriptHistoryItem {
  return {
    id: "tx-1",
    completed_at: 1_765_000_000,
    payload: {
      schema_version: 1,
      transcript: "The words before the cut",
      device: "dgpu",
      metadata,
    },
  };
}

// F2: a history entry whose decode was cut off carries a visible marker and
// keeps its partial text and copy button; a complete entry has no marker.
describe("history item", () => {
  test("marks a cut-off transcript and keeps its partial text", () => {
    const html = renderHistoryItem(
      historyItem({ backend: "cohere", truncated: "output truncated (status 18)" }),
      false,
    );

    expect(html).toContain("Cut off");
    expect(html).toContain("The words before the cut");
    expect(html).toContain('data-copy="The%20words%20before%20the%20cut"');
  });

  test("shows the bridge's warning about missing text", () => {
    const html = renderHistoryItem(
      historyItem({ backend: "willow", warning: "Text may be missing. Recording kept: /a<b.wav" }),
      false,
    );

    expect(html).toContain(">Text may be missing. Recording kept: /a&lt;b.wav</div>");
  });

  test("does not mark a complete transcript", () => {
    const html = renderHistoryItem(historyItem({ backend: "cohere" }), false);

    expect(html).not.toContain("Cut off");
  });
});
