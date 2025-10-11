# 🧠 AI Agent for Bank Statement Parsing

This project features a fully autonomous AI agent built with **LangGraph** that automatically generates, tests, and debugs Python code to parse bank statement PDFs.  
The agent leverages the **high-speed Groq API** to power its code generation and refinement loop.

---

## 🏗️ Agent Architecture

The agent operates on a cyclical, stateful graph that follows a **“plan → code → test → self-correct”** loop.  
This design allows it to autonomously recover from errors and refine its approach until it produces a working parser.

**Workflow:**
1. **Analyze** – The agent examines the sample PDF to understand its structure and the target CSV to determine the required output schema.  
2. **Generate** – Using the analysis, it prompts a large language model (via the Groq API) to write a Python parser script.  
3. **Test** – The agent executes the generated code in a secure subprocess and validates its output against the target CSV file.  
4. **Refine** – If the test fails, the agent captures the error, adds it to its memory as feedback, and loops back to the Generate step.  
   The feedback helps the model correct its previous mistakes. This cycle repeats for a maximum of three attempts.

![Agent Workflow](images/agent_flowchart.png)

---

## 🚀 5-Step Quick Start

Follow these steps to run the agent on your own machine.

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd ai-agent-challenge
```

### 2. Install Dependencies

It’s recommended to use a virtual environment.

```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Set Up Your API Key

The agent requires a **Groq API key** to function.

1. Create a file named `.env` in the root of the project.  
2. Add your Groq API key to the file like this:

    ```env
    GROQ_API_KEY="your_api_key_here"
    ```

### 4. Add Bank Statement Data

Place your sample bank statement PDF and the corresponding ground-truth CSV in a folder under `data/`.  
For a new bank like **SBI**, the structure would be:

```
data/
 └── sbi/
      ├── sbi_sample.pdf
      └── sbi_sample.csv
```

### 5. Run the Agent

Execute the agent from your terminal, specifying the target bank’s folder name:

```bash
python agent.py --target icici
```

The agent will begin its run, and upon success, the final parser will be located at:

```
custom_parsers/icici_parser.py
```

---

## 🛠️ Technical Stack

- **Agent Framework**: LangGraph  
- **LLM Provider**: Groq API (using Llama 3 8B)  
- **PDF Parsing**: `pdfplumber`  
- **Data Handling**: `pandas`  
- **Testing**: `pytest`  
- **CLI**: `argparse`

---

## 🧪 Testing

To run the included tests for the project, use:

```bash
pytest -v
```