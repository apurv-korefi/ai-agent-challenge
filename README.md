# 🤖 AI Agent for Bank Statement Parsing

This repository hosts a **fully autonomous AI agent** that writes, tests, and debugs custom Python parsers for bank statement PDFs.  
Built using **LangGraph** and powered by the **Groq API**, this agent autonomously generates, evaluates, and refines parser code — with minimal human intervention.

---

## 🧭 Overview

The agent operates in a **two-stage process**:

1. **Parser Generation (`agent.py`)**  
   The AI analyzes sample PDFs and their corresponding CSVs to build a custom Python parser for each bank format.  

2. **Data Extraction (`run_parser.py`)**  
   The generated parser is then used to process new bank statement PDFs and export clean, structured CSV data.  

---

## 🧩 Architecture Diagram

The following diagram illustrates the agent’s autonomous **plan → code → test → refine** loop:

![Agent Workflow](images/agent_flowchart.png)

**Workflow Summary**
1. **Analyze:** Extracts layout and data schema from a sample PDF and CSV.  
2. **Generate:** Uses the Groq-powered LLM to write parsing code.  
3. **Test:** Executes generated code and validates its output.  
4. **Refine:** Automatically fixes detected errors and regenerates until success or max retries.  

---

## 🏗️ Core Features

- 🧠 **Autonomous Code Generation** – Learns from examples and builds parsers automatically.  
- 🔁 **Self-Correction Loop** – Detects and fixes its own code up to three times per run.  
- 🏦 **Extensible Bank Support** – Add new bank formats by supplying a sample PDF and CSV.  
- 🔒 **Encrypted PDF Handling** – Securely detects and handles password-protected PDFs.  
- ⚙️ **Clean Modularity** – Distinct scripts for parser creation (`agent.py`) and extraction (`run_parser.py`).  

---

## 🚀 Quick Start (Automated Setup)

The included **`run.sh`** script automates setup, dependency installation, and execution.

### Step 1: Clone the Repository

```bash
git clone https://github.com/ThePunisher-17/ai-agent-challenge.git
cd ai-agent-challenge
```

### Step 2: Configure Your API Key

Create a `.env` file in the project root:

```env
GROQ_API_KEY="your_api_key_here"
```

### Step 3: Make the Script Executable

```bash
chmod +x run.sh
```

### Step 4: Run the Full Workflow

```bash
./run.sh icici
```

This will:
- Set up a virtual environment  
- Install dependencies  
- Generate a parser for the target bank  
- Produce the final `result.csv`

---

## 🧩 Manual Workflow

If you prefer manual control, follow these steps:

### Stage 1: Generate the Parser

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python agent.py --target bob
```

➡️ Output: `custom_parsers/bob_parser.py`

### Stage 2: Generate CSV from the Parser

```bash
python run_parser.py --bank bob --input "data/bob/bob.pdf"
```

➡️ Output: `result.csv`

---

## 🧠 Adding Support for a New Bank

1. Create a new folder under `data/`, e.g.:

    ```
    data/sbi/
    ```

2. Inside it, place:
   - A **sample PDF statement**, e.g. `sbi_statement.pdf`
   - A **ground-truth CSV**, e.g. `sbi_sample.csv`

3. Run the agent to build and test a parser:

    ```bash
    ./run.sh sbi
    ```

The agent will automatically train itself to parse that new format.

---

## 🛠️ Technical Stack

| Component | Technology |
|------------|-------------|
| **Agent Framework** | LangGraph |
| **LLM Provider** | Groq API (Llama 3 8B) |
| **PDF Handling** | PyMuPDF (Fitz) and `pdfplumber` |
| **Data Manipulation** | pandas |
| **Automation & CLI** | argparse, bash scripting |
| **Testing** | pytest |

---

## 📁 Final Project Structure

```
D:.
│   .env
│   .gitignore
│   agent.py
│   prompts.py
│   README.md
│   requirements.txt
│   result.csv
│   run.sh
│   run_parser.py
│
├───custom_parsers
│       bob_parser.py
│       icici_parser.py
│
├───data
│   ├───bob
│   │       bob.pdf
│   │       bob_sample.csv
│   │
│   └───icici
│           icici.pdf
│           icici_sample.csv
│
├───images
│       agent_flowchart.png
│
└───tests
        test_runner.py
```

---

## 🧪 Testing

Run the built-in tests using:

```bash
pytest -v
```

---

## 🤝 Contributing

Contributions are welcome!  

To contribute:
1. Fork this repository  
2. Create a new branch (`feature/your-feature-name`)  
3. Commit and push your changes  
4. Open a Pull Request  

---

## 📜 License

This project is distributed under the **MIT License**.  
See the [LICENSE](LICENSE) file for details.

---

## 🌐 Repository

🔗 **GitHub:** [ThePunisher-17 / ai-agent-challenge](https://github.com/ThePunisher-17/ai-agent-challenge)

