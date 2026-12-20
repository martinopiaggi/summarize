import type { LaunchProps } from "@raycast/api";
import SummaryView from "./summary-view";

export default function SummarizeCommand(props: LaunchProps<{ arguments: { url: string } }>) {
  return <SummaryView url={props.arguments.url} />;
}
