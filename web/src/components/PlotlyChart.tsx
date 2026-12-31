import { useEffect, useRef } from "react";
// @ts-expect-error plotly.js-dist-min ships untyped UMD bundle
import Plotly from "plotly.js-dist-min";

interface Props {
  data: Record<string, unknown>[];
  layout: Record<string, unknown>;
  height?: number;
}

export function PlotlyChart({ data, layout, height = 340 }: Props) {
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    Plotly.react(
      el,
      data,
      {
        margin: { l: 58, r: 24, t: 36, b: 48 },
        paper_bgcolor: "#ffffff",
        plot_bgcolor: "#fafafa",
        font: { family: "system-ui, -apple-system, sans-serif", size: 12 },
        ...layout,
      },
      { responsive: true, displaylogo: false }
    );
    return () => {
      Plotly.purge(el);
    };
  }, [data, layout]);

  return <div ref={ref} style={{ width: "100%", height }} />;
}
