#!/bin/bash
# Train Mistral and Gemma sequentially

source /home/ubuntu/mongolian-chatbot/venv/bin/activate
cd /home/ubuntu/mongolian-chatbot

echo "=============================================="
echo "  TRAINING MISTRAL-7B"
echo "=============================================="
python finetune_mistral.py

echo ""
echo "=============================================="
echo "  TRAINING GEMMA-2-9B"
echo "=============================================="
python finetune_gemma.py

echo ""
echo "=============================================="
echo "  ALL TRAINING COMPLETE!"
echo "=============================================="
echo "Models saved:"
echo "  - ./mongolian-mistral-finetuned"
echo "  - ./mongolian-gemma2-finetuned"
