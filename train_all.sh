#!/bin/bash
# Train all models: Batch 1 (parallel), then Batch 2

# Activate virtual environment
source /home/ubuntu/mongolian-chatbot/venv/bin/activate

echo "=============================================="
echo "  BATCH 1: ChatGLM3 + Mistral (Parallel)"
echo "=============================================="

# Start ChatGLM3 in background
echo "Starting ChatGLM3..."
CUDA_VISIBLE_DEVICES=0 python finetune_chatglm.py &
PID1=$!

# Wait 60 seconds for model to load
sleep 60

# Start Mistral in background
echo "Starting Mistral..."
CUDA_VISIBLE_DEVICES=0 python finetune_mistral.py &
PID2=$!

# Wait for both to finish
echo "Waiting for Batch 1 to complete..."
wait $PID1
echo "ChatGLM3 finished!"
wait $PID2
echo "Mistral finished!"

echo "=============================================="
echo "  BATCH 2: Gemma-2-9B"
echo "=============================================="

# Clear GPU memory
sleep 30

# Start Gemma
echo "Starting Gemma-2..."
python finetune_gemma.py

echo "=============================================="
echo "  ALL TRAINING COMPLETE!"
echo "=============================================="
echo "Models saved to:"
echo "  - ./mongolian-chatglm3-finetuned"
echo "  - ./mongolian-mistral-finetuned"
echo "  - ./mongolian-gemma2-finetuned"
