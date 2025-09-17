# Agent-as-Coder Challenge

This project implements an **Agent-as-Coder** that generates custom parsers for bank statement PDFs.  
It follows the loop: **plan → generate → test → self-correct (≤3 attempts).**

---

## 🚀 How to Run

1. **Clone the repo & install dependencies**
   ```bash
   git clone https://github.com/copycode69/ai-agent-challenge.git
   cd ai-agent-challenge
   pip install -r requirements.txt


 ┌──────────────┐
 │     Plan     │  (decide next step)
 └──────┬───────┘
        ↓
 ┌──────────────┐
 │   Generate   │  (write parser file)
 └──────┬───────┘
        ↓
 ┌──────────────┐
 │     Test     │  (pytest vs CSV)
 └──────┬───────┘
        ↓
 ┌──────────────┐
 │   Refine     │  (retry ≤3 times)
 └──────┬───────┘
        ↓
      Success ✅
