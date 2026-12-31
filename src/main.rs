use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, HeaderName, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::Serialize;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, VecDeque},
    env,
    str::FromStr,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

#[derive(Clone, Serialize, Default)]
struct Totals {
    requests: u64,
    errors: u64,
    prompt_tokens: u64,
    cache_hit_tokens: u64,
    cache_miss_tokens: u64,
    reasoning_tokens: u64,
    completion_tokens: u64,
    estimated_cost_usd: f64,
}

#[derive(Clone, Serialize, Default)]
struct PrefixStat {
    calls: u64,
    cache_hit_tokens: u64,
    cache_miss_tokens: u64,
}

struct PrefixStore {
    map: HashMap<String, PrefixStat>,
    order: VecDeque<String>,
    max_entries: usize,
}

impl PrefixStore {
    fn new(max_entries: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            max_entries,
        }
    }

    fn update(&mut self, key: Option<&str>, hit: u64, miss: u64) {
        let Some(k) = key else { return };

        if self.map.contains_key(k) {
            if let Some(pos) = self.order.iter().position(|x| x.as_str() == k) {
                let _ = self.order.remove(pos);
            }
            self.order.push_back(k.to_string());
        } else {
            self.map.insert(k.to_string(), PrefixStat::default());
            self.order.push_back(k.to_string());
        }

        if let Some(st) = self.map.get_mut(k) {
            st.calls += 1;
            st.cache_hit_tokens += hit;
            st.cache_miss_tokens += miss;
        }

        while self.map.len() > self.max_entries {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            } else {
                break;
            }
        }
    }
}

struct AppState {
    api_key: String,
    api_url: String,
    default_token_budget: i64,
    max_output_chat: i64,
    max_output_reasoner: i64,
    default_reasoning_effort: String,
    price_hit: f64,
    price_miss: f64,
    price_out: f64,
    client: reqwest::Client,
    totals: Mutex<Totals>,
    static_prefixes: Mutex<PrefixStore>,
    request_prefixes: Mutex<PrefixStore>,
    latencies_ms: Mutex<VecDeque<f64>>,
}

enum AppError {
    BadRequest(String),
    Unprocessable(String),
    Upstream(StatusCode, Value),
    Internal(String),
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        match self {
            AppError::BadRequest(msg) => {
                (StatusCode::BAD_REQUEST, Json(json!({"detail": msg}))).into_response()
            }
            AppError::Unprocessable(msg) => (
                StatusCode::from_u16(422).unwrap_or(StatusCode::BAD_REQUEST),
                Json(json!({"detail": msg})),
            )
                .into_response(),
            AppError::Upstream(status, val) => (status, Json(val)).into_response(),
            AppError::Internal(msg) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"detail": msg})),
            )
                .into_response(),
        }
    }
}

fn env_i64(name: &str, default: i64) -> i64 {
    env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_f64(name: &str, default: f64) -> f64 {
    env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn estimate_tokens(obj: &Value) -> i64 {
    let text = match obj {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    };
    let bytes = text.len() as i64;
    std::cmp::max(1, (bytes + 2) / 3)
}

fn short_sha256(raw: &str) -> String {
    let digest = Sha256::digest(raw.as_bytes());
    digest
        .iter()
        .take(8)
        .map(|b| format!("{:02x}", b))
        .collect::<Vec<_>>()
        .join("")
}

fn static_prefix_hash(body: &Map<String, Value>) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    let model = body.get("model").and_then(|v| v.as_str()).unwrap_or("");
    parts.push(format!("model:{}", model));

    if let Some(msgs) = body.get("messages").and_then(|v| v.as_array()) {
        for msg in msgs {
            if let Some(m) = msg.as_object() {
                if m.get("role").and_then(|r| r.as_str()) == Some("system") {
                    let content = m.get("content").unwrap_or(&Value::Null);
                    match content {
                        Value::String(s) => parts.push(s.clone()),
                        other => parts.push(serde_json::to_string(other).unwrap_or_default()),
                    }
                }
            }
        }
    }

    for key in ["tools", "response_format"] {
        if let Some(v) = body.get(key) {
            if !v.is_null() {
                parts.push(serde_json::to_string(v).unwrap_or_default());
            }
        }
    }

    if parts.len() == 1 {
        return None;
    }
    Some(short_sha256(&parts.join("\n---\n")))
}

fn request_prefix_hash(body: &Map<String, Value>) -> String {
    let mut parts: Vec<String> = Vec::new();
    let model = body.get("model").and_then(|v| v.as_str()).unwrap_or("");
    parts.push(format!("model:{}", model));

    if let Some(msgs) = body.get("messages").and_then(|v| v.as_array()) {
        for msg in msgs {
            parts.push(serde_json::to_string(msg).unwrap_or_default());
        }
    }

    for key in ["tools", "response_format"] {
        if let Some(v) = body.get(key) {
            if !v.is_null() {
                parts.push(serde_json::to_string(v).unwrap_or_default());
            }
        }
    }

    short_sha256(&parts.join("\n---\n"))
}

fn apply_router_policy(
    body: &mut Map<String, Value>,
    complexity: Option<&str>,
    default_reasoning_effort: &str,
) -> Result<(), AppError> {
    if let Some(c_raw) = complexity {
        let c = c_raw.trim().to_lowercase();
        if !matches!(c.as_str(), "simple" | "complex" | "critical") {
            return Err(AppError::BadRequest(
                "X-Task-Complexity must be one of: simple, complex, critical".into(),
            ));
        }

        let model = body
            .get("model")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let is_auto = model.is_none() || matches!(model.as_deref(), Some("") | Some("auto"));

        if c == "simple" {
            if is_auto {
                body.insert("model".into(), json!("deepseek-chat"));
            }
        } else {
            if is_auto {
                body.insert("model".into(), json!("deepseek-reasoner"));
            }
            if body.get("model").and_then(|v| v.as_str()) == Some("deepseek-reasoner")
                && !body.contains_key("reasoning_effort")
            {
                body.insert(
                    "reasoning_effort".into(),
                    json!(if c == "complex" { "low" } else { "high" }),
                );
            }
        }
    } else if !default_reasoning_effort.is_empty()
        && body.get("model").and_then(|v| v.as_str()) == Some("deepseek-reasoner")
    {
        body.entry("reasoning_effort".to_string())
            .or_insert_with(|| json!(default_reasoning_effort));
    }

    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let is_auto = model.is_none() || matches!(model.as_deref(), Some("") | Some("auto"));
    if is_auto {
        body.insert("model".into(), json!("deepseek-chat"));
    }

    if body.get("model").and_then(|v| v.as_str()) != Some("deepseek-reasoner") {
        body.remove("reasoning_effort");
    }

    Ok(())
}

fn apply_token_budget(
    body: &mut Map<String, Value>,
    budget_header: Option<&str>,
    state: &AppState,
) -> Result<(), AppError> {
    let mut budget = state.default_token_budget;
    if let Some(bh) = budget_header {
        budget = bh
            .parse::<i64>()
            .map_err(|_| AppError::BadRequest("X-Token-Budget must be an integer".into()))?;
    }

    if budget <= 0 {
        return Err(AppError::BadRequest(
            "Token budget must be positive".into(),
        ));
    }

    let mut input_est = estimate_tokens(body.get("messages").unwrap_or(&Value::Null));
    if let Some(tools) = body.get("tools") {
        if !tools.is_null() {
            input_est += estimate_tokens(tools);
        }
    }
    if let Some(rf) = body.get("response_format") {
        if !rf.is_null() {
            input_est += estimate_tokens(rf);
        }
    }

    if input_est >= budget {
        return Err(AppError::Unprocessable(format!(
            "Estimated input tokens ({}) exceed budget ({})",
            input_est, budget
        )));
    }

    let remaining = budget - input_est;
    let model = body.get("model").and_then(|v| v.as_str()).unwrap_or("");
    let max_output_limit = if model == "deepseek-reasoner" {
        state.max_output_reasoner
    } else {
        state.max_output_chat
    };
    let cap = remaining.min(max_output_limit);

    if let Some(v) = body.get("max_tokens") {
        if v.is_null() {
            body.insert("max_tokens".into(), json!(cap));
        } else {
            if !v.is_i64() && !v.is_u64() {
                return Err(AppError::BadRequest(
                    "max_tokens must be a positive integer".into(),
                ));
            }
            let req = v.as_i64().unwrap_or(i64::MAX);
            if req < 1 {
                return Err(AppError::BadRequest(
                    "max_tokens must be a positive integer".into(),
                ));
            }
            if req > cap {
                body.insert("max_tokens".into(), json!(cap));
            }
        }
    } else {
        body.insert("max_tokens".into(), json!(cap));
    }

    Ok(())
}

fn percentile(values: &VecDeque<f64>, p: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut data: Vec<f64> = values.iter().copied().collect();
    data.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let k = (data.len() - 1) as f64 * p;
    let f = k.floor() as usize;
    let c = (f + 1).min(data.len() - 1);
    if f == c {
        Some(data[f])
    } else {
        Some(data[f] + (data[c] - data[f]) * (k - f as f64))
    }
}

fn record_usage(
    state: &AppState,
    static_hash: Option<&str>,
    req_hash: &str,
    usage: &Value,
    latency_ms: f64,
) {
    let usage_obj = usage.as_object();

    let get_u64 = |key: &str| -> u64 {
        usage_obj
            .and_then(|m| m.get(key))
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
    };

    let prompt = get_u64("prompt_tokens");
    let completion = get_u64("completion_tokens");
    let hit = get_u64("prompt_cache_hit_tokens");
    let miss = usage_obj
        .and_then(|m| m.get("prompt_cache_miss_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or_else(|| prompt.saturating_sub(hit));

    let reasoning = usage_obj
        .and_then(|m| m.get("completion_tokens_details"))
        .and_then(|d| d.as_object())
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(|v| v.as_u64())
        .or_else(|| {
            usage_obj
                .and_then(|m| m.get("reasoning_tokens"))
                .and_then(|v| v.as_u64())
        })
        .unwrap_or(0);

    let cost = (hit as f64 / 1_000_000.0) * state.price_hit
        + (miss as f64 / 1_000_000.0) * state.price_miss
        + (completion as f64 / 1_000_000.0) * state.price_out;

    {
        let mut t = state.totals.lock().unwrap();
        t.requests += 1;
        t.prompt_tokens += prompt;
        t.cache_hit_tokens += hit;
        t.cache_miss_tokens += miss;
        t.reasoning_tokens += reasoning;
        t.completion_tokens += completion;
        t.estimated_cost_usd += cost;
    }

    {
        let mut lat = state.latencies_ms.lock().unwrap();
        lat.push_back(latency_ms);
        while lat.len() > 1000 {
            lat.pop_front();
        }
    }

    {
        let mut st = state.static_prefixes.lock().unwrap();
        st.update(static_hash, hit, miss);
    }

    {
        let mut rq = state.request_prefixes.lock().unwrap();
        rq.update(Some(req_hash), hit, miss);
    }

    eprintln!(
        "static={} request={} hit={} miss={} reasoning={} completion={} cost=${:.6} latency_ms={:.1}",
        static_hash.unwrap_or("none"),
        req_hash,
        hit,
        miss,
        reasoning,
        completion,
        cost,
        latency_ms
    );
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

async fn metrics(State(state): State<Arc<AppState>>) -> Json<Value> {
    let totals = state.totals.lock().unwrap().clone();
    let hit = totals.cache_hit_tokens;
    let miss = totals.cache_miss_tokens;
    let hit_ratio = if hit + miss > 0 {
        Some(hit as f64 / (hit + miss) as f64)
    } else {
        None
    };

    let (p50, p95) = {
        let lat = state.latencies_ms.lock().unwrap();
        (percentile(&lat, 0.50), percentile(&lat, 0.95))
    };

    let static_map = state.static_prefixes.lock().unwrap().map.clone();
    let req_map = state.request_prefixes.lock().unwrap().map.clone();

    Json(json!({
        "totals": totals,
        "cache_hit_ratio": hit_ratio,
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
        "static_prefixes": static_map,
        "request_prefixes": req_map,
    }))
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body_bytes: Bytes,
) -> Result<Response, AppError> {
    if state.api_key.is_empty() {
        return Err(AppError::Internal("DEEPSEEK_API_KEY is not set".into()));
    }

    let parsed: Value = serde_json::from_slice(&body_bytes)
        .map_err(|_| AppError::BadRequest("Invalid JSON body".into()))?;

    let mut body = parsed
        .as_object()
        .cloned()
        .ok_or_else(|| AppError::BadRequest("JSON body must be an object".into()))?;

    match body.get("messages").and_then(|v| v.as_array()) {
        Some(arr) if !arr.is_empty() => {}
        _ => {
            return Err(AppError::BadRequest(
                "messages must be a non-empty list".into(),
            ))
        }
    }

    if body.get("stream").and_then(|v| v.as_bool()) == Some(true) {
        return Err(AppError::BadRequest(
            "MVP prototype supports non-streaming requests only (for exact usage metrics)"
                .into(),
        ));
    }

    let complexity = headers.get("x-task-complexity").and_then(|v| v.to_str().ok());
    let budget_header = headers.get("x-token-budget").and_then(|v| v.to_str().ok());

    apply_router_policy(&mut body, complexity, &state.default_reasoning_effort)?;
    apply_token_budget(&mut body, budget_header, &state)?;

    let static_hash = static_prefix_hash(&body);
    if static_hash.is_some() {
        let static_parts: Vec<Value> = body
            .get("messages")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();

        let tools_present = body.get("tools").map(|v| !v.is_null()).unwrap_or(false);
        if estimate_tokens(&Value::Array(static_parts)) < 64 && !tools_present {
            eprintln!("Static prefix may be < 64 tokens; DeepSeek prefix cache may not hit");
        }
    }

    let req_hash = request_prefix_hash(&body);
    let payload = Value::Object(body);

    let start = Instant::now();
    let resp = state
        .client
        .post(state.api_url.as_str())
        .header("Authorization", format!("Bearer {}", state.api_key))
        .header("Content-Type", "application/json")
        .json(&payload)
        .send()
        .await
        .map_err(|e| {
            state.totals.lock().unwrap().errors += 1;
            eprintln!("Upstream request failed: {}", e);
            AppError::Upstream(
                StatusCode::BAD_GATEWAY,
                json!({"detail": format!("Upstream request failed: {}", e)}),
            )
        })?;

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    let status = resp.status();

    if !status.is_success() {
        state.totals.lock().unwrap().errors += 1;
        let text = resp.text().await.unwrap_or_default();
        eprintln!(
            "Upstream error {}: {}",
            status.as_u16(),
            truncate_chars(&text, 500)
        );

        let err_content = serde_json::from_str::<Value>(&text).unwrap_or_else(|_| {
            json!({
                "error": {
                    "message": truncate_chars(&text, 1000),
                    "type": "upstream_error",
                    "code": status.as_u16(),
                }
            })
        });

        let axum_status =
            StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
        return Err(AppError::Upstream(axum_status, err_content));
    }

    let data_bytes = resp.bytes().await.map_err(|e| {
        state.totals.lock().unwrap().errors += 1;
        AppError::Upstream(
            StatusCode::BAD_GATEWAY,
            json!({"detail": format!("Failed to read upstream response: {}", e)}),
        )
    })?;

    let data: Value = serde_json::from_slice(&data_bytes).map_err(|_| {
        state.totals.lock().unwrap().errors += 1;
        let text = String::from_utf8_lossy(&data_bytes);
        eprintln!(
            "Upstream returned non-JSON 200 response: {}",
            truncate_chars(&text, 500)
        );
        AppError::Upstream(
            StatusCode::BAD_GATEWAY,
            json!({"detail": "Upstream returned invalid JSON"}),
        )
    })?;

    let usage = data
        .get("usage")
        .cloned()
        .unwrap_or_else(|| json!({}));

    record_usage(
        &state,
        static_hash.as_deref(),
        &req_hash,
        &usage,
        latency_ms,
    );

    let mut response = Json(data).into_response();
    {
        let h = response.headers_mut();
        h.insert(
            HeaderName::from_static("x-static-prefix-id"),
            HeaderValue::from_str(static_hash.as_deref().unwrap_or("none"))
                .unwrap_or_else(|_| HeaderValue::from_static("invalid")),
        );
        h.insert(
            HeaderName::from_static("x-request-prefix-id"),
            HeaderValue::from_str(&req_hash)
                .unwrap_or_else(|_| HeaderValue::from_static("invalid")),
        );
        h.insert(
            HeaderName::from_static("x-gateway-latency-ms"),
            HeaderValue::from_str(&format!("{:.1}", latency_ms))
                .unwrap_or_else(|_| HeaderValue::from_static("invalid")),
        );
    }

    Ok(response)
}

#[tokio::main]
async fn main() {
    let api_key = env::var("DEEPSEEK_API_KEY").unwrap_or_default();
    let api_url = env::var("DEEPSEEK_API_URL")
        .unwrap_or_else(|_| "https://api.deepseek.com/chat/completions".to_string());

    let default_token_budget = env_i64("DEFAULT_TOKEN_BUDGET", 32000);
    let max_output_chat = env_i64("MAX_OUTPUT_TOKENS_CHAT", 8192);
    let max_output_reasoner = env_i64("MAX_OUTPUT_TOKENS_REASONER", 32768);
    let default_reasoning_effort = env::var("DEFAULT_REASONING_EFFORT").unwrap_or_default();

    let price_hit = env_f64("PRICE_CACHE_HIT_PER_M", 0.003);
    let price_miss = env_f64("PRICE_CACHE_MISS_PER_M", 0.15);
    let price_out = env_f64("PRICE_OUTPUT_PER_M", 0.30);

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(180))
        .build()
        .expect("failed to build HTTP client");

    let state = Arc::new(AppState {
        api_key,
        api_url,
        default_token_budget,
        max_output_chat,
        max_output_reasoner,
        default_reasoning_effort,
        price_hit,
        price_miss,
        price_out,
        client,
        totals: Mutex::new(Totals::default()),
        static_prefixes: Mutex::new(PrefixStore::new(1000)),
        request_prefixes: Mutex::new(PrefixStore::new(1000)),
        latencies_ms: Mutex::new(VecDeque::new()),
    });

    let app = Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/chat/completions", post(chat_completions))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind("0.0.0.0:8000")
        .await
        .expect("failed to bind");

    eprintln!("Token-Aware Gateway (Rust) listening on http://0.0.0.0:8000");

    axum::serve(listener, app).await.expect("server error");
}
