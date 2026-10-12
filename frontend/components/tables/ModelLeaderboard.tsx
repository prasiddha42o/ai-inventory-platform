import { cn } from "@/lib/utils";
import type { LeaderboardRow } from "@/lib/types";

/**
 * Every candidate model's mean CV metrics, always including the
 * seasonal_naive/moving_average baselines (they run on every job, whether
 * requested or not -- app.ml.bench.BASELINE_MODELS). Sorted by RMSE, the
 * same metric app.ml.bench.pick_best_model uses to choose a winner.
 *
 * MASE is scaled so that 1.0 means "exactly as accurate as repeating
 * last week was, on its own training fold" -- below 1 beats that baseline,
 * above 1 is worse. The marker column makes that reference point visible
 * per row rather than asking someone to remember what "1.0" means.
 */
export function ModelLeaderboard({ rows, bestModel }: { rows: LeaderboardRow[]; bestModel: string | null }) {
  if (rows.length === 0) {
    return <p className="text-sm text-muted-foreground">No leaderboard data for this job yet.</p>;
  }

  const sorted = [...rows].sort((a, b) => a.metrics.rmse - b.metrics.rmse);

  return (
    <div className="overflow-x-auto">
      <table className="w-full whitespace-nowrap text-sm">
        <thead>
          <tr className="border-b border-border text-left text-xs uppercase text-muted-foreground">
            <th className="py-2 pr-4 font-medium">Model</th>
            <th className="py-2 pr-4 font-medium">RMSE</th>
            <th className="py-2 pr-4 font-medium">MAE</th>
            <th className="py-2 pr-4 font-medium">sMAPE</th>
            <th className="py-2 pr-4 font-medium">MASE</th>
            <th className="py-2 font-medium">Folds</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((row) => {
            const isWinner = row.model_name === bestModel;
            const isBaseline = row.model_name === "seasonal_naive" || row.model_name === "moving_average";
            const mase = row.metrics.mase;
            return (
              <tr
                key={row.model_name}
                className={cn("border-b border-border last:border-0", isWinner && "bg-optimal/5")}
              >
                <td className="py-2 pr-4 font-medium">
                  {row.model_name}
                  {isWinner && <span className="ml-2 text-xs font-normal text-optimal">winner</span>}
                  {isBaseline && <span className="ml-2 text-xs font-normal text-muted-foreground">baseline</span>}
                </td>
                <td className="py-2 pr-4 tabular-nums">{row.metrics.rmse.toFixed(2)}</td>
                <td className="py-2 pr-4 tabular-nums">{row.metrics.mae.toFixed(2)}</td>
                <td className="py-2 pr-4 tabular-nums">{row.metrics.smape.toFixed(1)}%</td>
                <td className="py-2 pr-4 tabular-nums">
                  {mase === null ? (
                    <span className="text-muted-foreground">n/a</span>
                  ) : (
                    <span
                      className={mase < 1 ? "text-optimal" : "text-warning"}
                      title="1.0 = exactly as accurate as repeating last week was over the training history"
                    >
                      {mase.toFixed(2)}
                      {mase < 1 ? " (beats naive)" : " (worse than naive)"}
                    </span>
                  )}
                </td>
                <td className="py-2 tabular-nums text-muted-foreground">{row.folds}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
