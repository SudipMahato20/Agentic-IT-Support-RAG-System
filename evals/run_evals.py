import json, requests

API = "http://127.0.0.1:8000/ask"

def main():
    rows = [json.loads(line) for line in open("evals/golden_set.jsonl", encoding="utf-8")]
    for row in rows:
        response = requests.post(API, json={"question": row["question"], "user_groups": row["user_groups"]}, timeout=30)
        print(row["question"], response.status_code, response.json().get("status"))

if __name__ == "__main__":
    main()
