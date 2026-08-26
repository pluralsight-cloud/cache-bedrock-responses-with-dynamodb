import json
import os
import time

import boto3

bedrock = boto3.client("bedrock-runtime")
ddb = boto3.client("dynamodb")

MODEL_ID = os.environ.get("MODEL_ID", "")
EMBED_MODEL_ID = os.environ.get("EMBED_MODEL_ID", "")
TABLE = os.environ.get("CACHE_TABLE_NAME", "")
INDEX = os.environ.get("CACHE_INDEX_NAME", "")
THRESHOLD = float(os.environ.get("SIMILARITY_THRESHOLD", "0.35"))


def lambda_handler(event, context):
    prompt = (event.get("prompt") or "").strip()
    if not prompt:
        return {"error": 'Send a JSON payload like {"prompt": "your question"}'}
    start = time.time()

    emb_resp = bedrock.invoke_model(
        modelId=EMBED_MODEL_ID,
        body=json.dumps({"inputText": prompt, "dimensions": 1024, "normalize": True}),
    )
    embedding = json.loads(emb_resp["body"].read())["embedding"]
    vector = [{"N": str(v)} for v in embedding]

    results = ddb.search_vectors(
        TableName=TABLE,
        IndexName=INDEX,
        SearchVector=vector,
        TopK=1,
    ).get("SearchResults", [])
    if results and results[0]["Score"] <= THRESHOLD:
        item = results[0]["Item"]
        ddb.update_item(
            TableName=TABLE,
            Key={"prompt": {"S": item["prompt"]["S"]}},
            UpdateExpression="ADD hits :one",
            ExpressionAttributeValues={":one": {"N": "1"}},
        )
        return {
            "source": "cache",
            "matched_prompt": item["prompt"]["S"],
            "similarity_score": results[0]["Score"],
            "latency_ms": int((time.time() - start) * 1000),
            "prompt": prompt,
            "response": item["response"]["S"],
        }

    answer = ask_model(prompt)

    ddb.put_item(
        TableName=TABLE,
        Item={
            "prompt": {"S": prompt},
            "embedding": {"L": vector},
            "response": {"S": answer},
            "hits": {"N": "0"},
        },
    )

    return {
        "source": "model",
        "latency_ms": int((time.time() - start) * 1000),
        "prompt": prompt,
        "response": answer,
    }


def ask_model(prompt):
    resp = bedrock.converse(
        modelId=MODEL_ID,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": 200, "temperature": 0},
    )
    return resp["output"]["message"]["content"][0]["text"]