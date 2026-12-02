# AI-Based Prediction Market Analysis under Uncertainty

## Project Overview

This project investigates probability estimation and
decision-making under uncertainty in prediction markets.

It combines statistical modelling, machine learning,
epistemic uncertainty and decision theory.

## Research Question

How should AI systems make decisions when different
reasonable probability models provide conflicting estimates?

## Project Modules

- Data Collection
- Probability Estimation
- Uncertainty Modelling
- Decision Theory
- Offline Evaluation
- Interactive Dashboard

## Current Progress

Phase 1: Project initialization

- Python development environment
- Gaussian probability baseline
- Automated unit tests
- Streamlit dashboard

## Setup

Create and activate a Python virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install dependencies:

    python -m pip install -r requirements-lock.txt

Run tests:

    python -m pytest -v

Launch the dashboard:

    python -m streamlit run app.py --server.address 127.0.0.1

## Research Scope

This project is for academic research and education.

It uses public read-only data and offline simulations.
It does not execute real-money trades or connect wallets.

## Limitations

The initial Gaussian model is a simplified statistical
baseline and has not been validated on real market data.
