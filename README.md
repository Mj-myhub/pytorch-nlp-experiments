# PyTorch NLP Experiments

This repository contains some of my PyTorch and Hugging Face experiments in NLP, with a focus on transformer-based language modelling, language acquisition, and linguistically motivated evaluation.

It is closely connected to my broader thesis work, but this repo is more practical in scope. Instead of presenting the full project, it focuses on smaller experiments, script-based testing, and hands-on implementations related to GPT-2, question answering, text completion, and morphological generalisation.

## What this repository includes

### [`gpt2_qa_pytorch.py`](./gpt2_qa_pytorch.py)
A PyTorch-based experiment for testing GPT-2 on wh-question answering tasks.

### [`morphology_test.py`](./morphology_test.py)
A small evaluation script inspired by Berkoâs wug test, focused on morphological generalisation.

### [`text_completion_eval.py`](./text_completion_eval.py)
A text completion evaluation script using prompts related to child-directed speech and language modelling.

### [`requirements.txt`](./requirements.txt)
The Python dependencies needed to run the experiments in this repository.

## Why this repository matters

This repo is a more technical companion to my thesis-based work. The goal is to explore how transformer models behave on linguistically motivated tasks while also building a clearer experimental workflow in PyTorch and Hugging Face.

It reflects my interest in combining computational linguistics with practical deep learning experiments, especially in areas where model behaviour can be examined through structured language tasks rather than only standard benchmark results.

## Research Interests

More broadly, Iâm interested in the intersection of:

- computational linguistics
- transformer-based NLP
- language acquisition modelling
- psycholinguistics-inspired evaluation
- practical experimentation with LLMs

## Quick Start

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run one of the scripts, for example the wh-question answering experiment:

```bash
python gpt2_qa_pytorch.py
```

You can run the other scripts similarly.

## Notebook

- [Open the notebook in Colab](https://colab.research.google.com/drive/1rbOlW9w0IQV4G3DPZvOnkFJtJjdtxBH_)

## Full thesis

- [Read the full thesis on ResearchGate](https://www.researchgate.net/publication/387508907_How_children_accurately_predict_the_integration_of_incoming_words_into_phrase_structure?channel=doi&linkId=6771e4fbfb9aff6eaaf7f566&showFulltext=true)

## Citation

If you would like to reference this work:

**Jafari, Majid**  
*How children accurately predict the integration of incoming words into phrase structure.*  
University of Siena, 2021.

## Contact

- [LinkedIn](https://www.linkedin.com/in/majid-jafari-39010413b/)
- Email: [m.jeffrey2023@gmail.com](mailto:m.jeffrey2023@gmail.com)
