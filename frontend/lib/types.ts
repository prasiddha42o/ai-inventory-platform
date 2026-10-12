export interface Product {
  id: string;
  sku: string;
  name: string;
  category: string | null;
  brand: string | null;
  supplier: string | null;
  // decimals arrive as strings, to keep them exact
  purchase_price: string;
  selling_price: string;
  current_stock: number;
  min_stock: number;
  max_stock: number;
  lead_time_days: number;
  unit: string;
}

export interface ModelMetrics {
  mae: number;
  rmse: number;
  mape: number | null;
  smape: number;
  // null when the training fold had no usable seasonal-naive scale (too
  // little history, or a perfectly flat training window) -- see
  // app.ml.metrics.seasonal_naive_scale. 1.0 = exactly as accurate as the
  // seasonal-naive baseline on its own training fold; below 1 beats it.
  mase: number | null;
}

export interface LeaderboardRow {
  model_name: string;
  metrics: ModelMetrics;
  folds: number;
}

export interface ProductTrainingSummary {
  best_model: string;
  metrics: ModelMetrics;
  // per-day forecast error behind this product's safety stock; null when
  // there were too few folds to measure it
  residual_std: number | null;
  leaderboard: LeaderboardRow[];
}

export interface TrainingJob {
  id: string;
  status: "PENDING" | "RUNNING" | "COMPLETED" | "FAILED";
  selected_models: string[];
  best_model_name: string | null;
  metrics_summary: Record<string, ProductTrainingSummary> | null;
  // on a COMPLETED job: which products were skipped, and why
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface ForecastResult {
  id: string;
  forecast_date: string;
  predicted_quantity: number;
  confidence_lower: number | null;
  confidence_upper: number | null;
  model_used: string;
}

export type UrgencyStatus = "CRITICAL" | "WARNING" | "OPTIMAL" | "OVERSTOCKED";

export interface InventoryRecommendation {
  id: string;
  product_id: string;
  generated_at: string;
  forecast_horizon_days: number;
  predicted_demand: number;
  current_stock: number;
  safety_stock: number;
  reorder_point: number;
  recommended_purchase_qty: number;
  urgency_status: UrgencyStatus;
  demand_std_source: "model_residual" | "historical_fallback";
}

export interface FeatureContribution {
  feature: string;
  value: number;
  contribution: number;
}

export interface ForecastExplanation {
  product_id: string;
  model_used: string;
  horizon_days: number;
  baseline: number;
  predicted_total: number;
  contributions: FeatureContribution[];
}

export interface ScenarioResult {
  baseline_avg_daily_demand: number;
  adjusted_avg_daily_demand: number;
  adjusted_lead_time_days: number;
  safety_stock: number;
  reorder_point: number;
  recommended_order_qty: number;
  days_of_supply: number | null;
  urgency_status: UrgencyStatus;
}

export interface ColumnMapping {
  canonical_field: string;
  source_column: string | null;
  confidence: number;
  needs_manual_review: boolean;
}

export interface CsvPreviewResponse {
  upload_token: string;
  headers: string[];
  sample_rows: Record<string, string | number>[];
  mappings: ColumnMapping[];
  unresolved_required_fields: string[];
}

export interface CsvCommitResponse {
  rows_received: number;
  rows_inserted: number;
  rows_rejected: number;
  rejected_reasons: string[];
  rows_already_present: number;
  duplicates_removed: number;
  outliers_flagged: number;
  warnings: string[];
}

export interface SalesRecord {
  id: string;
  record_date: string;
  quantity_sold: number;
}

export interface PredictionResponse {
  model_used: string;
  forecast_date: string;
  predicted_quantity: number;
  features_used: Record<string, number | boolean>;
}
