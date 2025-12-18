"""Create final evaluation report with 3 working models"""
import pandas as pd
from datetime import datetime
import json

# Load existing detailed results
df = pd.read_csv("evaluation_detailed_20251217_130339.csv")

# Remove ChatGLM3 and any errors
df_clean = df[~df['Model_Answer'].str.contains('ERROR', na=False)]
df_clean = df_clean[df_clean['Model'] != 'ChatGLM3-6B']

print("="*70)
print("  FINAL MONGOLIAN MODEL EVALUATION REPORT")
print("="*70)
print(f"\nModels evaluated: {df_clean['Model'].nunique()}")
print(f"Total Q&A pairs: {len(df_clean)}")
print(f"Questions per model: 100\n")

# Summary by model
summary = df_clean.groupby('Model').agg({
    'BLEU1_Char': 'mean',
    'BLEU1_Word': 'mean',
    'BLEU4_Char': 'mean',
    'BLEU4_Word': 'mean',
    'Response_Time_Sec': 'mean',
    'Question_ID': 'count'
}).round(4)

summary.columns = ['BLEU1_Char', 'BLEU1_Word', 'BLEU4_Char', 'BLEU4_Word', 'Avg_Time_Sec', 'Questions']
summary = summary.sort_values('BLEU1_Word', ascending=False)

print("MODEL COMPARISON:")
print("-"*70)
print(f"{'Model':<15} {'BLEU1(C)':<12} {'BLEU1(W)':<12} {'BLEU4(W)':<12} {'Avg Time':<12}")
print("-"*70)
for model in summary.index:
    row = summary.loc[model]
    print(f"{model:<15} {row['BLEU1_Char']:<12.4f} {row['BLEU1_Word']:<12.4f} {row['BLEU4_Word']:<12.4f} {row['Avg_Time_Sec']:<12.2f}s")
print("-"*70)

# Best model
best_model = summary.index[0]
best_score = summary.loc[best_model, 'BLEU1_Word']

print(f"\n🏆 BEST MODEL: {best_model}")
print(f"   BLEU-1 (Word): {best_score:.4f}")
print(f"   BLEU-1 (Char): {summary.loc[best_model, 'BLEU1_Char']:.4f}")
print(f"   Avg Response Time: {summary.loc[best_model, 'Avg_Time_Sec']:.2f}s")

# Sample comparisons
print("\n" + "="*70)
print("  SAMPLE Q&A COMPARISON")
print("="*70)

questions_to_show = [1, 2, 3, 10, 50]
for q_id in questions_to_show:
    q_data = df_clean[df_clean['Question_ID'] == q_id]
    if len(q_data) > 0:
        print(f"\nQ{q_id}: {q_data.iloc[0]['Question']}")
        print(f"Expected: {q_data.iloc[0]['Expected_Answer']}")
        for _, row in q_data.iterrows():
            ans = str(row['Model_Answer'])[:80]
            print(f"  [{row['Model']}]: {ans}... (BLEU: {row['BLEU1_Word']:.4f})")

# Save files
ts = datetime.now().strftime("%Y%m%d_%H%M%S")

# Detailed CSV
df_clean.to_csv(f"FINAL_detailed_{ts}.csv", index=False, encoding='utf-8-sig')
print(f"\n✓ Saved: FINAL_detailed_{ts}.csv")

# Summary CSV
summary.to_csv(f"FINAL_summary_{ts}.csv", encoding='utf-8-sig')
print(f"✓ Saved: FINAL_summary_{ts}.csv")

# JSON report
report = {
    "timestamp": ts,
    "models": list(summary.index),
    "best_model": best_model,
    "best_bleu1_word": float(best_score),
    "summary": summary.to_dict(),
    "note": "ChatGLM3 excluded due to transformers version incompatibility"
}
with open(f"FINAL_report_{ts}.json", 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print(f"✓ Saved: FINAL_report_{ts}.json")

print("\n" + "="*70)
print("  EVALUATION COMPLETE")
print("="*70)
