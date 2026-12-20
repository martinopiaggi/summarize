import { useEffect, useState } from "react";
import { Action, ActionPanel, Clipboard, Detail, getPreferenceValues, Icon, showToast, Toast } from "@raycast/api";
import { saveSummaryPdf } from "./pdf";

interface Preferences {
  apiEndpoint: string;
  provider?: string;
  promptType?: string;
  sidecar?: string;
  sidecarOrder?: string;
}

interface SummarizeResponse {
  success: boolean;
  source: string;
  summary: string;
  format: string;
  model?: string;
  prompt_type?: string;
  processing_time_seconds: number;
  error?: string;
  error_type?: string;
}

function normalizeForRaycast(text: string): string {
  if (!text) return "";

  let s = text.replace(/\r\n/g, "\n").trim();

  s = s.replace(/\n{3,}/g, "\n\n");

  s = s.replace(/([^\n])\n(?!\s|[-*+]\s|\d+\.\s|#{1,6}\s|`|>|~~~)/g, "$1\n\n");

  return s;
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
        const response = await fetch(`${endpoint}/summarize`, {
          signal,
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            source,
            output_format: "json",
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

        // JSON responses wrap the original Markdown; keep it unmodified for PDF export.
        let summary = data.summary;
        if (data.format === "json") {
          try {
            summary = JSON.parse(data.summary).summary ?? data.summary;
          } catch {
            summary = data.summary;
          }
        }
        setResult({ ...data, summary });
        setMarkdown(normalizeForRaycast(summary));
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
