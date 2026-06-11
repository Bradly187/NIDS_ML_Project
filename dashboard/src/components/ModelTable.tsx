import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { models, type ModelEntry } from "@/data/metrics";

const categoryColors: Record<ModelEntry["category"], "default" | "secondary" | "outline"> = {
  classical: "secondary",
  "deep-learning": "default",
  quantum: "outline",
};

interface ModelTableProps {
  task: "binary" | "multi";
}

export function ModelTable({ task }: ModelTableProps) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Model Details</CardTitle>
        <CardDescription>
          {task === "binary" ? "Binary" : "Multi-class"} classification metrics
        </CardDescription>
      </CardHeader>
      <CardContent>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-border">
                <th className="text-left py-3 px-2 font-medium text-muted-foreground">Model</th>
                <th className="text-left py-3 px-2 font-medium text-muted-foreground">Type</th>
                <th className="text-right py-3 px-2 font-medium text-muted-foreground">Accuracy</th>
                <th className="text-right py-3 px-2 font-medium text-muted-foreground">Precision</th>
                <th className="text-right py-3 px-2 font-medium text-muted-foreground">Recall</th>
                <th className="text-right py-3 px-2 font-medium text-muted-foreground">F1</th>
              </tr>
            </thead>
            <tbody>
              {models.map((model) => {
                const metrics = model[task];
                return (
                  <tr key={model.name} className="border-b border-border last:border-0">
                    <td className="py-3 px-2 font-medium">{model.name}</td>
                    <td className="py-3 px-2">
                      <Badge variant={categoryColors[model.category]}>
                        {model.category}
                      </Badge>
                    </td>
                    {(["accuracy", "precision", "recall", "f1"] as const).map((key) => (
                      <td key={key} className="text-right py-3 px-2 tabular-nums">
                        {metrics ? `${(metrics[key] * 100).toFixed(1)}%` : "—"}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </CardContent>
    </Card>
  );
}
