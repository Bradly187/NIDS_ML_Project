import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { models } from "@/data/metrics";

interface ModelComparisonChartProps {
  task: "binary" | "multi";
}

export function ModelComparisonChart({ task }: ModelComparisonChartProps) {
  const data = models.flatMap((model) => {
    const metrics = model[task];
    if (!metrics) return []; // model not evaluated on this task
    return [
      {
        name: model.name,
        Accuracy: +(metrics.accuracy * 100).toFixed(1),
        Precision: +(metrics.precision * 100).toFixed(1),
        Recall: +(metrics.recall * 100).toFixed(1),
        F1: +(metrics.f1 * 100).toFixed(1),
      },
    ];
  });

  const title = task === "binary" ? "Binary Classification" : "Multi-class Classification";
  const description =
    task === "binary"
      ? "Normal vs Attack detection"
      : "Normal, DoS, Probe, R2L, U2R";

  return (
    <Card>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
        <CardDescription>{description}</CardDescription>
      </CardHeader>
      <CardContent>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={data} margin={{ top: 5, right: 30, left: 20, bottom: 5 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
            <XAxis dataKey="name" stroke="var(--muted-foreground)" fontSize={12} />
            <YAxis
              stroke="var(--muted-foreground)"
              fontSize={12}
              domain={[0, 100]}
              tickFormatter={(v) => `${v}%`}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "var(--card)",
                border: "1px solid var(--border)",
                borderRadius: "var(--radius)",
                color: "var(--card-foreground)",
              }}
              formatter={(value) => [`${value}%`]}
            />
            <Legend />
            <Bar dataKey="Accuracy" fill="var(--chart-1)" radius={[4, 4, 0, 0]} />
            <Bar dataKey="Precision" fill="var(--chart-2)" radius={[4, 4, 0, 0]} />
            <Bar dataKey="Recall" fill="var(--chart-3)" radius={[4, 4, 0, 0]} />
            <Bar dataKey="F1" fill="var(--chart-4)" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </CardContent>
    </Card>
  );
}
