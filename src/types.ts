export interface UserData {
  User_ID: number;
  Watch_Time_Hrs: number;
  Monthly_Cost: number;
  Support_Tickets: number;
  Churn: number; // 0 = Retained, 1 = Churned
  Reason_for_Leaving: string;
  Last_Activity_Days_Ago: number;
  Age: number;
  Device_Type: string;
  Preferred_Genre: string;
  Subscription_Tier: string;
}

export interface ConfusionMatrix {
  tp: number; // True Positive: predicted Churn, was Churn
  fp: number; // False Positive: predicted Churn, was Retained
  fn: number; // False Negative: predicted Retained, was Churn
  tn: number; // True Negative: predicted Retained, was Retained
}

export interface MetricScore {
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  trainingTimeMs: number;
  confusionMatrix: ConfusionMatrix;
  coefficients: { name: string; weight: number }[];
  lossHistory: { epoch: number; loss: number }[];
  bias?: number;
  stdInfo?: {
    means: number[];
    stds: number[];
  };
  trees?: any[];
  F0?: number;
  nEstimators?: number;
  lr?: number;
}

export interface LRHyperparams {
  learningRate: number;
  epochs: number;
  l2Reg: number;
}

export interface SVMHyperparams {
  c: number; // Regularization hyperparameter C
  epochs: number;
  learningRate: number;
}

export interface GBHyperparams {
  nEstimators: number; // Number of boosting rounds
  learningRate: number;
  maxDepth: number; // Depth of stumps/trees
}

export interface ModelCollection {
  logisticRegression: MetricScore | null;
  svm: MetricScore | null;
  gradientBoosting: MetricScore | null;
}
