import pandas as pd
df = pd.read_csv('eval_v2_20251220_111629.csv')
print(df[['model', 'q_id', 'question', 'bleu1_word']].head(20).to_string())
