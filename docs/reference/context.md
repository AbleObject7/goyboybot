# Project Context

## Overview

We are exploring the development of a machine learning–assisted quantitative stock trading system. The goal is to identify promising market opportunities, evaluate their potential outcomes using historical data, and generate entry and exit alerts when favorable conditions emerge.

The project is not intended to be a conventional stock price predictor. Instead of predicting whether a stock will rise or fall on the next trading day, we want to understand how stocks behave under specific market conditions and estimate the likelihood and potential value of different trading outcomes.

## Core Idea

The system begins by monitoring a universe of stocks and identifying statistically interesting situations based on volatility, volume, and proximity to support and resistance zones. Selected stocks enter a dynamic watchlist, where a machine learning model evaluates their developing setups. The system continues monitoring these opportunities until an entry, exit, or invalidation signal occurs.

We want to separate opportunity detection, outcome prediction, and trade execution so that each component has a clear purpose and can be evaluated independently.

## Trading Philosophy

We have agreed on a hybrid, multi-timeframe approach. Higher timeframes provide broader market structure and context, while lower timeframes help identify entry and exit opportunities. Trades may develop intraday or extend across multiple trading sessions.

The system will also take a direction-agnostic approach. Approaching a support or resistance zone does not automatically imply a reversal or breakout. Instead, the system identifies the interaction and uses historical evidence to evaluate possible outcomes, including reversals, breakouts, breakdowns, and inconclusive movements.

Machine learning should help determine which opportunities are worth pursuing, rather than replace all trading logic or risk controls. We are interested in probabilities, uncertainty, and expected value rather than directional accuracy alone.

## Research Objective

The central question is whether machine learning can identify which technical trading setups offer positive expected value under different market conditions, and whether it can improve upon a conventional rule-based trading strategy after accounting for trading costs and risk.

The project should emphasize statistical rigor, interpretability, realistic backtesting, and avoidance of look-ahead bias, data leakage, and overfitting. Assumptions about technical indicators and market behavior should be treated as hypotheses to test rather than established guarantees of profitability.

## Background Materials

The initial concept draws on two reference documents:

- `Support_and_Resistance_Trading_Guide.pdf` — market structure, support and resistance zones, price interactions, and trading concepts.
- `day_to_day_ml_trading_project_spec.pdf` — the original concept for applying machine learning to historical stock market data.

The ongoing discussion is evolving beyond the original daily-bar prediction concept toward an event-driven trading research system.

## Current Status

The project is in the conceptual design and brainstorming phase. Nothing has been implemented, trained, or backtested. We are iteratively refining the idea before committing to a technical specification or beginning development.

The next area of discussion is how to identify and evaluate support and resistance zones algorithmically. Previous suggestions about models, indicators, scoring methods, and numerical thresholds remain provisional and should not be treated as finalized requirements.

During this phase, challenge assumptions, propose alternatives, explain trade-offs, and prioritize evidence over complexity. Do not begin implementation until explicitly requested.
