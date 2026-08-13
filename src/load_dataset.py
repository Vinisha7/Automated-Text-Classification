from datasets import load_dataset

dataset = load_dataset("ag_news")

print(dataset)

print("\nFirst article:\n")
print(dataset["train"][0])

print("\nSecond article:\n")
print(dataset["train"][1])