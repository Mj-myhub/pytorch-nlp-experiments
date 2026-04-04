"""
GPT-2 Wh-Question Answering Experiment
=======================================
Replication of wh-question answering experiments from:
Jafari, M. (2021). How Children Accurately Predict the Integration of
Incoming Words into Phrase Structure. MSc thesis, University of Siena.

Tests GPT-2 (117M, 345M, 774M) on subject/object wh-questions
using child-directed speech patterns from CHILDES.
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import json
from datetime import datetime


# Model configurations matching thesis experiments
MODEL_CONFIGS = {
    "117M": "gpt2",
    "345M": "gpt2-medium",
    "774M": "gpt2-large",
}

# Wh-question test sets based on CHILDES data (Bliss corpus - Willie, age 6;1)
WH_QUESTIONS = {
    "subject_questions": [
        {"question": "Who ate the cookie?", "expected": "the boy", "type": "subject"},
        {"question": "Who opened the door?", "expected": "the girl", "type": "subject"},
        {"question": "Who broke the vase?", "expected": "the cat", "type": "subject"},
        {"question": "What fell on the floor?", "expected": "the cup", "type": "subject"},
        {"question": "Who is sleeping?", "expected": "the baby", "type": "subject"},
    ],
    "object_questions": [
        {"question": "What did mommy buy?", "expected": "a toy", "type": "object"},
        {"question": "What did daddy fix?", "expected": "the car", "type": "object"},
