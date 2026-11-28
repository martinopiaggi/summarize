import { open, showToast, Toast } from "@raycast/api";
import { writeFile } from "fs/promises";
import { homedir } from "os";
import { basename, join } from "path";

export interface PrintableSummary {
  markdown: string;
  source: string;
  model?: string;
  prompt_type?: string;
}

/** Ask the Summarize API for a printable PDF of the summary, save it to Downloads and open it. */
export async function saveSummaryPdf(endpoint: string, summary: PrintableSummary): Promise<void> {
  const toast = await showToast({ style: Toast.Style.Animated, title: "Printing PDF…" });
  try {
    const response = await fetch(`${endpoint}/pdf`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(summary),
    });
    if (!response.ok) {
      throw new Error(await errorDetail(response));
    }
    // The server names the file after the source, e.g. watch_20260101_120000.pdf.
    const disposition = response.headers.get("content-disposition") ?? "";
    const name = basename(/filename="([^"]+)"/.exec(disposition)?.[1] ?? "summary.pdf");
    const path = join(homedir(), "Downloads", name);
    await writeFile(path, Buffer.from(await response.arrayBuffer()));
    toast.style = Toast.Style.Success;
    toast.title = "PDF saved";
    toast.message = path;
    await open(path);
  } catch (error) {
    toast.style = Toast.Style.Failure;
    toast.title = "Could not print the PDF";
    toast.message = error instanceof Error ? error.message : String(error);
  }
}

async function errorDetail(response: Response): Promise<string> {
  const text = await response.text().catch(() => "");
  try {
    // e.g. 501 when the server lacks the pdf extra, with the install command
    const detail = JSON.parse(text).detail;
    if (typeof detail === "string") {
      return detail;
    }
  } catch {
    // not JSON: fall through to the raw body
  }
  return `HTTP ${response.status}: ${text || response.statusText}`;
}
