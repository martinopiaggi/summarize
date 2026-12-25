import { randomBytes } from "node:crypto";
import { useEffect, useState } from "react";
import { Action, ActionPanel, Clipboard, Detail, getPreferenceValues, Icon, LocalStorage, showToast, Toast } from "@raycast/api";
import { saveSummaryPdf } from "./pdf";
import { extractSummaryMarkdown } from "./summary-markdown";

interface Preferences {
  apiEndpoint: string;
  provider?: string;
  promptType?: string;
  sidecar?: string;
  sidecarOrder?: string;
}

interface SummarizeResponse {
  success: boolean;
  incomplete?: boolean;
  source: string;
  summary: string;
  format: string;
  model?: string;
  prompt_type?: string;
  processing_time_seconds: number;
  error?: string;
  error_type?: string;
}

type Source = { url: string } | { clipboard: true };

export default function SummaryView(props: Source) {
  const url = "url" in props ? props.url : undefined;
  const fromClipboard = "clipboard" in props;
  const [markdown, setMarkdown] = useState(fromClipboard ? "Reading clipboard..." : "Preparing...");
  const [result, setResult] = useState<SummarizeResponse | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const { apiEndpoint, provider, promptType, sidecar, sidecarOrder } = getPreferenceValues<Preferences>();
  const endpoint = (apiEndpoint || "http://localhost:8000").replace(/\/$/, "");

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;

    async function run() {
      setIsLoading(true);
      setResult(null);
      try {
        const source = (fromClipboard ? await Clipboard.readText() : url)?.trim();
        if (signal.aborted) return;
        if (!source) {
          setMarkdown(
            fromClipboard
              ? "# No URL in clipboard\n\nCopy a video URL to summarize."
              : "# No URL provided\n\nType or paste a video URL when running this command.",
          );
          return;
        }
        setMarkdown(`Sending to ${endpoint}/summarize...`);
        // Node fetch has no cookie jar. Give each configured server a private reuse session.
        const sessionKey = `session:${new URL(endpoint).origin}`;
        let session = await LocalStorage.getItem<string>(sessionKey);
        if (!session) {
          session = randomBytes(32).toString("hex");
          await LocalStorage.setItem(sessionKey, session);
        }
        const response = await fetch(`${endpoint}/summarize`, {
          signal,
          method: "POST",
          headers: { "Content-Type": "application/json", Cookie: `summarize_session=${session}` },
          body: JSON.stringify({
            source,
            output_format: "markdown",
            provider: provider || undefined,
            prompt_type: promptType || undefined,
            sidecar: sidecar && sidecar !== "default" ? sidecar : undefined,
            sidecar_order: sidecarOrder && sidecarOrder !== "default" ? sidecarOrder : undefined,
          }),
        });

        if (!response.ok) {
          throw new Error(`HTTP ${response.status}: ${await response.text()}`);
        }
        const data = (await response.json()) as SummarizeResponse;
        if (signal.aborted) return;
        if (!data.success) throw new Error(data.error || "Summarization failed");

        // Display, Copy, Paste and PDF all use this same string.
        const summary = extractSummaryMarkdown(data.summary, data.source);
        setResult({ ...data, summary });
        setMarkdown(summary);
      } catch (error) {
        if (signal.aborted) return;
        const message = error instanceof Error ? error.message : String(error);
        setMarkdown(`# Error\n\n${message}`);
        await showToast({ style: Toast.Style.Failure, title: "Summarization failed", message });
      } finally {
        if (!signal.aborted) setIsLoading(false);
      }
    }

    run();
    return () => controller.abort();
  }, [url, fromClipboard, endpoint, provider, promptType, sidecar, sidecarOrder]);

  return (
    <Detail
      markdown={markdown}
      isLoading={isLoading}
      metadata={
        result ? (
          <Detail.Metadata>
            <Detail.Metadata.Label title="Source" text={result.source} />
            {result.incomplete ? <Detail.Metadata.Label title="Status" text="Incomplete" /> : null}
            {result.model ? <Detail.Metadata.Label title="Model" text={result.model} /> : null}
            {result.prompt_type ? <Detail.Metadata.Label title="Style" text={result.prompt_type} /> : null}
            <Detail.Metadata.Label title="Processed in" text={`${result.processing_time_seconds}s`} />
          </Detail.Metadata>
        ) : undefined
      }
      actions={
        <ActionPanel>
          <Action.CopyToClipboard title="Copy Summary" content={markdown} icon={Icon.Clipboard} />
          <Action.Paste title="Paste Summary" content={markdown} icon={Icon.Text} />
          {result ? (
            <Action
              title="Save as PDF"
              icon={Icon.Print}
              shortcut={{ macOS: { modifiers: ["cmd"], key: "p" }, Windows: { modifiers: ["ctrl"], key: "p" } }}
              onAction={() =>
                saveSummaryPdf(endpoint, {
                  markdown: result.summary,
                  source: result.source,
                  model: result.model,
                  prompt_type: result.prompt_type,
                })
              }
            />
          ) : null}
        </ActionPanel>
      }
    />
  );
}
