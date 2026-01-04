from ollama import Client
import pandas as pd
from tqdm import tqdm
import random
import sys

client = Client(host="localhost:11434")


def jugde_in_LLM(sentence) -> bool | None:
    prompt = "你是一个文本分类器,给定一段对话,判断是否为诈骗对话.如果是诈骗对话,输出单个1,否则输出单个0"

    try:
        response = client.chat(
            model="qwen3:4b",
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": sentence}
            ],
        )

        result = response.message.content.strip()  # type: ignore
        # print(f"prompt = {prompt}, LLM Response: {result}")

        if "1" in result:
            return True
        return False

    except Exception as e:
        print(f"Error during LLM processing: {e}")
        return None


input_file: str = "测试集结果.csv"
if len(sys.argv) > 1 and sys.argv[1].endswith(".csv"):
    input_file = sys.argv[1]

df = pd.read_csv(input_file, encoding='utf-8-sig')

# columns_name: list[str] = df.columns.tolist()
text_col: str = "specific_dialogue_content"
label_col: str = "is_fraud"

# [真实答案][LLM预测] = 次数
results = dict[bool, dict[bool, int]]()
for real in [True, False]:
    results[real] = dict()
    for pred in [True, False]:
        results[real][pred] = 0

for index, row in tqdm(df.iterrows()):
    def check_if_empty():
        if pd.isna(row[text_col]) or pd.isna(row[label_col]):
            return True
        return False

    if check_if_empty():
        continue

    text: str = row[text_col]
    fraud: bool = row[label_col]

    # rr = random.randint(1, 100)
    # if rr > 1:
    #     continue

    result = jugde_in_LLM(text)
    if result is None:
        continue

    is_scam: bool = result
    # print(f"Index: {index}, LLM Scam Prediction: {is_scam}, Actual Fraud: {fraud}")
    results[fraud][is_scam] += 1

print("results:")
print(results)

with open("judge_result.txt", "w", encoding="utf-8") as f:
    f.write(f"input:{input_file}\n")
    f.write(f"{results}\n")
