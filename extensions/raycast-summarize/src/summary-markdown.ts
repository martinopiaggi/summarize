/**
 * Extract the original summary from the API's Markdown output, which prefixes it with
 * "# Summary for: <source>" and "Generated on: <date>". The body is returned unchanged.
 */
export function extractSummaryMarkdown(output: string, source: string): string {
  const heading = `# Summary for: ${source}\n\n`;
  if (!output.startsWith(heading)) return output;
  return output.slice(heading.length).replace(/^Generated on: [^\n]*\n\n/, "");
}
