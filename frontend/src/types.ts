export type Label = "defective" | "good";

export interface Sample {
  file: string;
  category: string;
  label: Label;
}

export interface CategoryScore {
  auc: number | null;
  defect_recall: number | null;
  test_images: number;
}

export interface Report {
  dataset: string;
  model: string;
  image_size: number;
  threshold: number;
  images: { train: number; val: number; test: number };
  test: {
    auc: number | null;
    accuracy: number;
    defect_recall: number;
    defect_precision: number;
    confusion: {
      good_as_good: number;
      good_as_defective: number;
      defective_as_good: number;
      defective_as_defective: number;
    };
  };
  per_category: Record<string, CategoryScore>;
}

export interface Info {
  model_connected: boolean;
  threshold: number;
  report: Report | null;
  samples: Sample[];
  limits: { max_upload_mb: number; checks_per_hour: number };
}

export interface Result {
  probability: number;
  defective: boolean;
  threshold: number;
  heatmap: number[][];
  model_ms: number;
  truth: Label | null;
}
