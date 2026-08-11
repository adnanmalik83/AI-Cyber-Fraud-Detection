# 🛡️ AI-Cyber-Fraud-Detection

> An end-to-end AI-powered cyber fraud detection and behavioral analytics platform built with Python, XGBoost, Random Forest, and Streamlit.

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-ML-orange.svg)](https://xgboost.readthedocs.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-ML-F7931E.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🚨 Overview

**AI-Cyber-Fraud-Detection** is an end-to-end machine-learning platform designed to detect fraudulent and suspicious cyber activity using behavioral, transactional, and security-related signals.

The project combines:

- 🔍 Behavioral feature engineering
- 🤖 XGBoost fraud classification
- 🌲 Random Forest classification
- 📊 Model evaluation
- 🧠 Feature importance analysis
- ⚠️ Attack risk analysis
- 🔐 Cyber attack profiling
- 📈 ROC and Precision-Recall analysis
- 🖥️ Interactive Streamlit dashboard

The goal is to move beyond a simple **"fraud / legitimate"** classifier and build an analytical environment where security teams can investigate **what happened, why it is suspicious, and how effectively the system detected it**.

---

# 🎯 Project Objectives

The system was designed to answer several practical fraud-detection questions:

- Can machine learning distinguish fraudulent events from legitimate activity?
- Which behavioral features contribute most to fraud detection?
- Which cyber attack categories are most prevalent?
- How does risk vary between attack types?
- How well do XGBoost and Random Forest perform?
- What behavioral characteristics are associated with different attacks?
- Can model results be presented through an operational security dashboard?

---

# 🧠 Detection Architecture

```text
                    ┌─────────────────────┐
                    │   Cyber Fraud Data  │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Data Preparation    │
                    │ & Cleaning          │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Feature Engineering │
                    └──────────┬──────────┘
                               │
                 ┌─────────────┴─────────────┐
                 │                           │
                 ▼                           ▼
        ┌────────────────┐          ┌────────────────┐
        │ Random Forest  │          │    XGBoost     │
        └───────┬────────┘          └────────┬───────┘
                │                            │
                └─────────────┬──────────────┘
                              │
                              ▼
                    ┌─────────────────────┐
                    │ Fraud Classification│
                    └──────────┬──────────┘
                               │
              ┌────────────────┼────────────────┐
              │                │                │
              ▼                ▼                ▼
       Risk Analysis    Feature Importance   Attack Profiling
              │                │                │
              └────────────────┼────────────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Streamlit Dashboard │
                    └─────────────────────┘
