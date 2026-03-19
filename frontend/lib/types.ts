export interface Product {
  id: string;
  sku: string;
  name: string;
  category: string | null;
  brand: string | null;
  supplier: string | null;
  purchase_price: number;
  selling_price: number;
  current_stock: number;
  min_stock: number;
  max_stock: number;
  lead_time_days: number;
  unit: string;
}

export interface TrainingJob {
  id: string;
  status: "PENDING" | "RUNNING" | "COMPLETED" | "FAILED";
  selected_models: string[];
  best_model_name: string | null;
  metrics_summary: Record<string, { best_model: string; metrics: Record<string, number> }> | null;
  error_message: string | null;
  started_at: string | null;
  completed_at: string | null;
}

export interface ForecastResult {
  id: string;
  forecast_date: string;
  predicted_quantity: number;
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
}

export interface FeatureContribution {
  feature: string;
  value: number;
  contribution: number;
}

export interface ForecastExplanation {
  product_id: string;
  model_used: string;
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
}

export interface PredictionRequest {
  model_name: string;
  forecast_date: string;
  unit_price?: number;
  promo_active?: boolean;
  discount_percentage?: number;
  is_holiday?: boolean;
  weather_condition?: string;
  temperature_celsius?: number;
}

export interface PredictionResponse {
  model_used: string;
  forecast_date: string;
  predicted_quantity: number;
  features_used: Record<string, number | boolean>;
}
