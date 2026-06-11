import { useState } from "react";
import { Activity, Brain, Cpu, Atom } from "lucide-react";
import { MetricsCard } from "@/components/MetricsCard";
import { ModelComparisonChart } from "@/components/ModelComparisonChart";
import { ModelTable } from "@/components/ModelTable";
import { QuantumConfigCard } from "@/components/QuantumConfigCard";
import { models } from "@/data/metrics";

function App() {
  const [task, setTask] = useState<"binary" | "multi">("binary");

  const bestModel = models.reduce((best, model) =>
    (model[task]?.f1 ?? -1) > (best[task]?.f1 ?? -1) ? model : best
  );

  return (
    <div className="min-h-screen bg-background">
      {/* Header */}
      <header className="border-b border-border">
        <div className="mx-auto max-w-7xl px-6 py-4">
          <div className="flex items-center justify-between">
            <div>
              <h1 className="text-xl font-bold tracking-tight">
                NIDS ML Benchmarking
              </h1>
              <p className="text-sm text-muted-foreground">
                Classical vs. Quantum Machine Learning for Network Intrusion Detection
              </p>
            </div>
            {/* Task toggle */}
            <div className="flex items-center gap-1 rounded-lg bg-muted p-1">
              <button
                onClick={() => setTask("binary")}
                className={`rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${
                  task === "binary"
                    ? "bg-background text-foreground shadow-sm"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                Binary
              </button>
              <button
                onClick={() => setTask("multi")}
                className={`rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${
                  task === "multi"
                    ? "bg-background text-foreground shadow-sm"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                Multi-class
              </button>
            </div>
          </div>
        </div>
      </header>

      {/* Main content */}
      <main className="mx-auto max-w-7xl px-6 py-6 space-y-6">
        {/* KPI cards */}
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <MetricsCard
            title="Best F1 Score"
            value={`${((bestModel[task]?.f1 ?? 0) * 100).toFixed(1)}%`}
            description={`${bestModel.name} — ${task} classification`}
            icon={<Activity className="h-4 w-4 text-muted-foreground" />}
          />
          <MetricsCard
            title="Models Evaluated"
            value={String(models.length)}
            description="Classical, Deep Learning, Quantum"
            icon={<Brain className="h-4 w-4 text-muted-foreground" />}
          />
          <MetricsCard
            title="Dataset"
            value="NSL-KDD"
            description="125,973 train / 22,544 test records"
            icon={<Cpu className="h-4 w-4 text-muted-foreground" />}
          />
          <MetricsCard
            title="Quantum Qubits"
            value="4–6"
            description="6-qubit VQC + 4-qubit transfer learning"
            icon={<Atom className="h-4 w-4 text-muted-foreground" />}
          />
        </div>

        {/* Charts */}
        <div className="grid gap-6 lg:grid-cols-2">
          <ModelComparisonChart task={task} />
          <QuantumConfigCard />
        </div>

        {/* Table */}
        <ModelTable task={task} />
      </main>

      {/* Footer */}
      <footer className="border-t border-border mt-8">
        <div className="mx-auto max-w-7xl px-6 py-4">
          <p className="text-xs text-muted-foreground">
            CSCI 459 — AI Enhanced Security · Texas A&M University · NSL-KDD Dataset
          </p>
        </div>
      </footer>
    </div>
  );
}

export default App;
