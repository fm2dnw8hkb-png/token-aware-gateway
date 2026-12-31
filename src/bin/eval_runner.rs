use reqwest::{
    header::{HeaderMap, HeaderValue, CONTENT_TYPE},
    Client,
};
use serde_json::{json, Value};
use std::{
    env,
    str::FromStr,
    time::{Duration, Instant},
};

async fn get_metrics(client: &Client, url: &str) -> Value {
    match client
        .get(url)
        .timeout(Duration::from_secs(10))
        .send()
        .await
    {
        Ok(r) if r.status().is_success() => r.json::<Value>().await.unwrap_or_else(|_| json!({})),
        _ => json!({}),
    }
}

#[tokio::main]
async fn main() {
    let gateway_url = env::var("GATEWAY_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:8000/v1/chat/completions".to_string());
    let metrics_url = env::var("GATEWAY_METRICS_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:8000/metrics".to_string());

    let client = Client::builder()
        .timeout(Duration::from_secs(180))
        .build()
        .expect("client build failed");

    let tasks = vec![
        json!({
            "name": "short_greeting",
            "complexity": "simple",
            "budget": 2000,
            "messages": [
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": "Say hello in one sentence."}
            ],
            "expected_substring": "hello"
        }),
        json!({
            "name": "json_extract",
            "complexity": "simple",
            "budget": 2000,
            "messages": [
                {"role": "system", "content": "Return valid JSON only."},
                {"role": "user", "content": "Extract name from: \"Alice is 30\". Return {\"name\": \"...\"}."}
            ],
            "expected_substring": "Alice"
        }),
    ];

    let before = get_metrics(&client, &metrics_url).await;
    let mut latencies_ms: Vec<f64> = Vec::new();
    let mut successes = 0usize;

    for task in &tasks {
        let name = task["name"].as_str().unwrap_or("task");
        let complexity = task["complexity"].as_str().unwrap_or("simple");
        let budget = task["budget"].as_i64().unwrap_or(2000).to_string();
        let messages = task["messages"].clone();

        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        headers.insert(
            "x-task-complexity",
            HeaderValue::from_str(complexity)
                .unwrap_or_else(|_| HeaderValue::from_static("simple")),
        );
        headers.insert(
            "x-token-budget",
            HeaderValue::from_str(budget.as_str())
                .unwrap_or_else(|_| HeaderValue::from_static("2000")),
        );

        let payload = json!({
            "model": "auto",
            "messages": messages,
            "stream": false
        });

        let start = Instant::now();
        let resp = match client
            .post(gateway_url.as_str())
            .headers(headers)
            .json(&payload)
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                println!("[FAIL] {}: request error: {}", name, e);
                continue;
            }
        };

        let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
        latencies_ms.push(latency_ms);

        let status = resp.status();
        let mut ok = status.as_u16() == 200;
        let mut content = String::new();

        if ok {
            match resp.json::<Value>().await {
                Ok(data) => {
                    content = data["choices"][0]["message"]["content"]
                        .as_str()
                        .unwrap_or("")
                        .to_string();
                }
                Err(_) => ok = false,
            }
        }

        let expected = task["expected_substring"]
            .as_str()
            .unwrap_or("")
            .to_lowercase();

        if ok && !expected.is_empty() && !content.to_lowercase().contains(&expected) {
            ok = false;
        }

        if ok {
            successes += 1;
            println!("[OK]   {} ({:.1} ms)", name, latency_ms);
        } else {
            println!(
                "[FAIL] {} status={} ({:.1} ms)",
                name,
                status.as_u16(),
                latency_ms
            );
        }
    }

    let after = get_metrics(&client, &metrics_url).await;

    let p95 = if latencies_ms.is_empty() {
        None
    } else {
        latencies_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((0.95 * latencies_ms.len() as f64) as usize).min(latencies_ms.len() - 1);
        Some(latencies_ms[idx])
    };

    let cost_before = before["totals"]["estimated_cost_usd"]
        .as_f64()
        .unwrap_or(0.0);
    let cost_after = after["totals"]["estimated_cost_usd"]
        .as_f64()
        .unwrap_or(0.0);
    let cost_delta = (cost_after - cost_before).max(0.0);

    let total = tasks.len();
    let success_rate = if total > 0 {
        successes as f64 / total as f64
    } else {
        0.0
    };
    let cost_per_success = if successes > 0 {
        Some(cost_delta / successes as f64)
    } else {
        None
    };

    println!("\n--- Eval summary ---");
    println!("tasks: {}", total);
    println!("success_rate: {:.2}%", success_rate * 100.0);
    println!("cost_delta_usd: ${:.6}", cost_delta);
    println!("cost_per_successful_task_usd: {:?}", cost_per_success);
    println!("p95_latency_ms: {:?}", p95);
    println!("cache_hit_ratio_after: {}", after["cache_hit_ratio"]);
}
