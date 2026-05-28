# Counseling Dialogue Examples

This repository contains example files for simulating conversations between a counseling agent and a student agent, along with evaluation artifacts used to review response quality.

The materials here are intended as examples and experiment outputs rather than a complete standalone application. The main focus is:

- counseling chat simulations
- student support dialogue examples
- evaluation scripts and result files
- sample notebooks for interactive exploration

## Repository Structure

### `counseling_agents/`

Core files related to counseling-agent and student-agent simulations.

Examples include:

- `simple_chat.py`: basic script for running a counseling chat
- `Simple Chat.ipynb`: notebook version of the chat workflow
- `MentalHealth_n8n.py` and `n8n_webhook.py`: integrations for webhook-based agent flows
- `Peer_Pressure_*.csv`: sample conversation outputs for specific scenarios
- `counsel_chat_*.csv`: exported counseling chat logs

### `counseling_agents/eval/`

Files for evaluating generated counseling responses.

Examples include:

- `eval.py`: main evaluation script
- `system_judge.py`: judging and scoring logic
- `empathy_dataset.py`: dataset utilities for evaluation
- `predict*.jsonl`: model prediction outputs
- `scores*.json`, `summary*.json`, `reward_func*.csv`: evaluation results and summaries

### `counseling_agents/counsel_dataset/`

Supporting notebook material for dataset preparation and experimentation.

### `agents/`

This folder contains agent definition files used in the simulation examples, including counselor and student personas.

## What This Repository Shows

This example collection is useful for:

- testing counseling-style conversational agents
- simulating student support or peer-pressure scenarios
- comparing outputs from different models or pipelines
- reviewing evaluation results for empathy, agreeability, or response quality

## Suggested Starting Points

If you are opening this repository for the first time, start with:

1. `counseling_agents/Simple Chat.ipynb`
2. `counseling_agents/simple_chat.py`
3. `counseling_agents/eval/eval.py`
4. `agents/`

## Notes

- Some files are generated outputs from experiments.
- Environment-specific files such as `.env`, logs, and `__pycache__` folders may exist locally and usually should not be committed in a polished public release.
- File names and outputs reflect ongoing experimentation, so some artifacts may represent intermediate runs.

## Purpose

The goal of this repository is to provide a practical example set for counseling-agent and student-agent dialogue simulation and evaluation in an easy-to-browse format.
