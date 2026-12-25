import assert from "node:assert/strict";
import { test } from "node:test";
import { extractSummaryMarkdown } from "../src/summary-markdown.ts";

const source = "https://youtu.be/abc";
const wrap = (body, from = source) => `# Summary for: ${from}\n\nGenerated on: 2026-01-02 03:04:05\n\n${body}`;

test("returns tables, code, Mermaid and blank lines byte for byte", () => {
  const body = [
    "\n# Title",
    "| a | b |\n|---|---|\n| 1 | 2 |",
    "```python\ndef f():\n    x = 1\n\n\n\n    return x\n```",
    "```mermaid\ngraph TD\nA-->B\n```",
    "soft\nwrapped  \nline\r\nend\n",
  ].join("\n\n");
  assert.equal(extractSummaryMarkdown(wrap(body), source), body);
});

test("removes only the server's own header", () => {
  const body = wrap("nested");
  assert.equal(extractSummaryMarkdown(wrap(body), source), body);
});

test("does not parse a summary that is itself JSON", () => {
  const body = '{"summary": "inner"}';
  assert.equal(extractSummaryMarkdown(wrap(body), source), body);
});

test("handles a source spanning several lines", () => {
  const multiline = "first\n\nsecond";
  assert.equal(extractSummaryMarkdown(wrap("Body", multiline), multiline), "Body");
});

test("leaves output without the server header unchanged", () => {
  for (const output of ["", "Body\n", "# Summary for: something else\n\nBody"]) {
    assert.equal(extractSummaryMarkdown(output, source), output);
  }
});
