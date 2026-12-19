import pandas as pd

true = pd.read_csv("True.csv")
fake = pd.read_csv("Fake.csv")

true['label'] = 0
fake['label'] = 1

df = pd.concat([true, fake])
df = df[['title', 'text', 'label']]
df.to_csv("fake_or_real_news.csv", index=False)

