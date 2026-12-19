import { CartesianGrid, Legend, Line, LineChart, XAxis, YAxis } from "recharts";
import type { ResultEvent } from "../../api/client";
import { fr } from "../../i18n/fr";

export function ForecastChart({ result }: { result: ResultEvent }) {
  const data = result.actual.map((actual, index) => ({
    step: index + 1,
    actual,
    predicted: result.predicted[index],
  }));

  return (
    <figure>
      <figcaption>{fr.chartTitle}</figcaption>
      <LineChart width={520} height={320} data={data}>
        <CartesianGrid strokeDasharray="3 3" />
        <XAxis dataKey="step" label={{ value: fr.xAxis, position: "insideBottom", offset: -4 }} />
        <YAxis domain={[0, 1]} label={{ value: fr.yAxis, angle: -90, position: "insideLeft" }} />
        <Legend />
        <Line dataKey="actual" name={fr.actual} stroke="#2563eb" isAnimationActive={false} />
        <Line dataKey="predicted" name={fr.predicted} stroke="#dc2626" isAnimationActive={false} />
      </LineChart>
    </figure>
  );
}
