export interface LiveNoise {
  state: "favorable" | "noise" | "adverse" | "unknown";
  adverse_atr?: number | null;
  band_atr?: number;
}

export interface LiveMtm {
  r_multiple: number;
  progress_tp: number;
  progress_sl: number;
  distance_to_tp?: number | null;
  distance_to_sl?: number | null;
  side: "long" | "short";
}

export interface RerouteCandidate {
  state: "suggested";
  from_direction: number;
  to_direction: number;
  confirmation_signal_id: number;
  confirmation_pattern: string;
  confirmation_bar_time: string;
  r_multiple: number;
  created_at: string;
}

export interface LiveStatus {
  ok: boolean;
  ts?: string;
  signal_id?: number | string;
  pair?: string;
  timeframe?: string;
  direction?: number;
  entry?: number;
  sl?: number;
  tp?: number;
  outcome?: string;
  closed?: boolean;
  error?: string | null;
  current_price?: number;
  atr?: number | null;
  trend?: number;
  sr_score?: number;
  volatility?: string;
  last_bar_time?: string;
  prob_win?: number | null;
  prev_prob_win?: number | null;
  conviction?: "rising" | "falling" | "flat" | "unknown";
  adjusted_score?: number | null;
  anomaly?: boolean;
  ml_note?: string;
  mtm?: LiveMtm;
  noise?: LiveNoise;
  time_in_trade_hours?: number | null;
  prob_history?: Array<{ ts: string; prob_win: number }>;
  reroute_candidate?: RerouteCandidate;
  verdict?: TradeVerdict;
  verdict_label?: string;
  verdict_reasons?: string[];
  exit_reason?: string;
  advisory_tp_hit?: boolean;
  peak_r_multiple?: number;
  profit_exit?: {
    eligible: boolean;
    reason?: string | null;
    r_multiple: number;
    age_hours?: number | null;
    remaining_hours?: number | null;
    confirmations: number;
    required_confirmations: number;
    confidence_below_threshold: boolean;
    confidence_rising: boolean;
  };
  exit_policy?: {
    max_hold_hours: number;
    confidence_threshold: number;
    required_confirmations: number;
    take_profit_role: "advisory";
  };
}

export interface ExitValidationReport {
  ok: boolean;
  status: "ready" | "needs_review";
  passed: number;
  total: number;
  pass_rate: number;
  policy: {
    max_hold_hours: number;
    profit_exit_probability: number;
    required_confirmations: number;
    take_profit_role: "advisory";
  };
  cases: Array<{
    name: string;
    description: string;
    passed: boolean;
    expected: { reason: string | null; outcome: string | null };
    actual: { reason: string | null; outcome: string | null };
  }>;
  production: {
    closed_with_exit_metadata: number;
    wins: number;
    losses: number;
    win_rate: number | null;
    average_final_r: number | null;
    expectancy_r: number | null;
    win_rate_ci_95: [number, number] | null;
    model_profit_exits: number;
    model_profit_exit_wins: number;
    sample_confidence: string;
    message: string;
  };
}

/** Monitor verdict: what to do about an open trade right now. */
export type TradeVerdict =
  | "ACT_NOW"
  | "RUNNING"
  | "WATCH"
  | "CAUTION"
  | "EXIT_WARNING"
  | "REROUTE_CANDIDATE"
  | "SCORING"
  | "CLOSED";

export interface Signal {
  id: number;
  ts: string;
  pair: string;
  timeframe: string;
  bar_time: string;
  pattern: string;
  direction: number;
  raw_score: number;
  final_score: number;
  fired: boolean;
  entry: number;
  sl: number;
  tp: number;
  risk: number;
  rr: number;
  trend: number;
  sr_score: number;
  volatility: string;
  outcome: string | null;
  alerted: boolean;
  meta?: Record<string, unknown>;
  created_at?: string;
  second_opinion?: SecondOpinion | null;
  /** Persisted live monitor snapshot (re-scored while outcome is pending). */
  live_status?: LiveStatus | null;
  live_prob_win?: number | null;
  live_conviction?: "rising" | "falling" | "flat" | "unknown";
  live_noise?: string | null;
  live_r_multiple?: number | null;
  live_time_in_trade_hours?: number | null;
  verdict?: TradeVerdict;
  verdict_label?: string;
  verdict_level?: "go" | "info" | "neutral" | "warn" | "danger";
  verdict_reasons?: string[];
  verdict_priority?: number;
  ml_prob_win?: number | null;
  ml_adjusted_score?: number | null;
  ml_anomaly?: boolean;
  ml_note?: string;
}
export interface SecondOpinion {
  final_verdict: "CONFIRM" | "CAUTION" | "VETO";
  combined_score: number;
  rationale: string;
  source?: string;
}

export interface PairBias {
  pair: string;
  label: string;
  bias: string;
  score: number;
  htf_bias?: string;
  stf_bias?: string;
  aligned?: boolean;
  structure?: string;
  zone?: string;
  cot_score?: number | null;
  sentiment_score?: number | null;
  divergence_label?: string;
}

export interface LiveCommand {
  act_now: Signal[];
  watch: Signal[];
  firing?: Signal[];
  forecasted?: Signal[];
  noise?: Signal[];
  stats?: Stats;
  pair_bias?: PairBias[];
  bias?: { longs: number; shorts: number; net: number };
  ts?: string;
}

export interface Stats {
  total: number;
  wins: number;
  losses: number;
  pending: number;
  win_rate: number;
  expectancy?: number;
}

export interface MlStatus {
  health: string;
  available?: boolean;
  trained?: boolean;
  training?: boolean;
  factory_generating?: boolean;
  loading?: boolean;
  health_detail?: {
    state: string;
    detail?: unknown;
    learning_paused?: boolean;
    explore_mode?: boolean;
    hyper_mode?: string;
    recommendation?: string;
  } | null;
  n_samples?: number;
  n_live?: number;
  n_paper?: number;
  n_broker?: number;
  n_imported?: number;
  paper_only_walk_forward?: {
    available?: boolean;
    accuracy?: number;
    n_labels?: number;
    n_tested?: number;
    reason?: string;
  };
  broker_only_walk_forward?: {
    available?: boolean;
    accuracy?: number;
    n_labels?: number;
    n_tested?: number;
    reason?: string;
  };
  n_factory?: number;
  train_acc?: number;
  walk_forward?: number;
  walk_forward_detail?: {
    available?: boolean;
    n_folds?: number;
    accuracy?: number;
    [k: string]: unknown;
  } | null;
  last_train?: string;
  paused?: boolean;
  explore?: boolean;
  message?: string;
}

export interface AutoScanStatus {
  enabled: boolean;
  running: boolean;
  last_started?: string | null;
  last_finished?: string | null;
  last_ok?: boolean | null;
  last_error?: string | null;
  next_due?: string | null;
  interval_sec: number;
}

export interface Order {
  id?: string;
  ts: string;
  pair: string;
  side: string;
  units?: number;
  entry?: number;
  sl?: number;
  tp?: number;
  status: string;
  dry_run?: boolean;
  signal_id?: number;
  reason?: string;
}

export interface Candle {
  t: string;
  o: number;
  h: number;
  l: number;
  c: number;
  v: number;
}

export type TvTheme = "dark" | "black" | "light";
export type DrawTool = "cursor" | "hline" | "trend" | "fib";
export type MobilePane = "watch" | "chart" | "triage";

export interface ChartDrawing {
  id: string;
  tool: "hline" | "trend" | "fib";
  i1: number;
  p1: number;
  i2?: number;
  p2?: number;
}

export interface PatternHitRate {
  n: number;
  wins: number;
  win_rate: number;
}
