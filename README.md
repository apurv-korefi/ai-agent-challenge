## Agent Architecture

The agent operates as a cyclical graph designed using LangGraph, following a "plan, act, observe" loop. The process begins at the **Plan** node, which prepares the state for a new attempt. It then proceeds to the **Code Generation** node, where it calls the Gemini LLM with a detailed prompt, including the task requirements and any error feedback from previous cycles, to write a PDF parser. The newly generated parser is then passed to the **Test** node, which executes it and validates the output DataFrame against a ground-truth CSV file. Finally, a conditional **Decide** node evaluates the test result: if successful, the process terminates; if it fails and the attempt limit has not been reached, the cycle repeats, feeding the captured error back into the next planning phase for self-correction.

---

## 5-Step Run Instructions

1.  **Clone the Repository**
    Clone the project to your local machine and navigate into the directory.
    ```bash
    git clone [https://github.com/apurv-korefi/ai-agent-challenge.git](https://github.com/apurv-korefi/ai-agent-challenge.git)
    cd ai-agent-challenge
    ```

2.  **Create and Activate the Environment**
    Create and activate a Python virtual environment.
    ```bash
    # Create the virtual environment
    python -m venv venv

    # Activate the environment (Windows)
    venv\Scripts\activate
    ```

3.  **Install Dependencies**
    Install the required Python libraries using pip and the `requirements.txt` file.
    ```bash
    pip install -r requirements.txt
    ```

4.  **Configure the API Key**
    Create a `.env` file in the project's root directory. Add your Google Gemini API key to this file.
    ```
    GEMINI_API_KEY="YOUR_API_KEY_HERE"
    ```

5.  **Run the Agent**
    Execute the agent from your terminal, providing the `--target` bank folder. The agent will generate a new parser in the `custom_parsers/` directory.
    ```bash
    python agent.py --target icici
    ```
    Upon completion, the agent will report that the parser was validated successfully.